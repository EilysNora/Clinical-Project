"""
Evaluation of diagnosis predictions (tasks T21 / T24). CPU only, no API calls.

Inputs
  --pred       one or more predictions.jsonl; one line per (config, case):
               {case_id, config, top5, explanation, raw_output, n_retries, seconds}
               top5 = list of label strings, best first (dicts with a label / diagnosis / disease /
               name key, or a JSON string of that list, are accepted too). A line without
               "config" takes the file name (stem) as its config.
  --gold       test file, one line per case {case_id, label, ...}
               (default, until the real test set exists: data/processed/dev_only/fake_test_cases.jsonl)
  --labels     the label set: top_groups.csv (status == selected, in rank order; the default) or a
               text file with one label per line
  --retrieval  optional retrieval_results.jsonl: {case_id, hits: [{label, ...}, ...]} (the output
               format of scripts/rag/retrieve.py; "query_case_id" or "labels": [...] also accepted;
               an optional "config" key limits the line to that config)
  --compare    A:B pairs for the paired comparison (repeatable; default every pair, in input order).
               "fixed" = A wrong and B right, "broken" = A right and B wrong.

Scoring
  A predicted label counts only if it is one of the labels, after normalising case, spaces,
  leading numbering ("1. ", "2)") and trailing punctuation; there are no synonyms.
  top-1 correct  : the first entry equals the gold label.
  top-5 correct  : the gold label is among the first 5 distinct entries.
  invalid        : no prediction line for a gold case (missing), no usable list (unparsable), or a
                   first entry that is not one of the labels (out_of_set). Invalid cases stay in
                   the denominator and count as wrong for top-1. Lines whose case is not in the gold
                   file are ignored (reported).
  95% CI         : Wilson score interval.
  macro          : mean of the per-label accuracies over the labels that have test cases.
  McNemar        : exact two-sided binomial test on the discordant pairs (b, c), plus the
                   chi-square version with continuity correction.

Outputs in data/processed/eval/<run_name>/
  results.md (tables for the report), results.csv (one row per config), per_case.csv,
  per_label.csv, paired.csv, confusion_<config>.png, per_label_<config>.png

  python scripts/eval/evaluate.py --run_name dev_try --pred data/processed/predictions/no_rag.jsonl \
      data/processed/predictions/rag.jsonl --retrieval data/processed/predictions/retrieval_results.jsonl
"""

import argparse
import csv
import datetime as dt
import itertools
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

EVAL_ROOT = Path("data/processed/eval")
DEFAULT_GOLD = Path("data/processed/dev_only/fake_test_cases.jsonl")
DEFAULT_LABELS = Path("data/processed/step2/selection/top_groups.csv")
INVALID = "invalid"
Z95 = 1.959963984540054
LABEL_KEYS = ("label", "diagnosis", "disease", "name")

# chart colours (validated default palette: categorical slots 1-2, blue sequential ramp)
TOP1_COLOR, TOP5_COLOR = "#257de0", "#f47230"
SEQ_RAMP = ["#ffffff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"


# --------------------------------------------------------------------------- statistics
def wilson(k: int, n: int, z: float = Z95) -> tuple:
    """Wilson score interval for k successes out of n; (nan, nan) when n = 0."""
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, centre - half), min(1.0, centre + half))


def mcnemar(b: int, c: int) -> dict:
    """b = A right / B wrong, c = A wrong / B right. Exact two-sided p and chi-square (cc) p."""
    n = b + c
    if n == 0:
        return {"b": b, "c": c, "p_exact": 1.0, "chi2": 0.0, "p_chi2": 1.0}
    tail = sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n
    chi2 = (abs(b - c) - 1) ** 2 / n if abs(b - c) > 1 else 0.0
    return {"b": b, "c": c, "p_exact": min(1.0, 2 * tail), "chi2": chi2,
            "p_chi2": math.erfc(math.sqrt(chi2 / 2))}


# --------------------------------------------------------------------------- inputs
def read_jsonl(path) -> list:
    rows = []
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError as e:
                    sys.exit(f"{path}:{i}: not valid JSON ({e})")
    return rows


def load_labels(path: Path) -> list:
    if not path.exists():
        sys.exit(f"{path} missing (label set); pass --labels")
    if path.suffix == ".csv":
        df = pd.read_csv(path)
        if "status" in df.columns:
            df = df[df["status"] == "selected"]
        if "rank" in df.columns:
            df = df.sort_values("rank")
        labels = df["group"].astype(str).tolist()
    else:
        labels = [x.strip() for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
    if len(set(labels)) != len(labels):
        sys.exit(f"{path}: duplicate labels")
    return labels


def norm(s: str) -> str:
    s = re.sub(r"^\s*(\d+\s*[.)]|[-*])\s*", "", str(s))           # "1. X", "2) X", "- X"
    s = re.sub(r"\s+", " ", s).strip().strip(".,;:").strip()
    return s.casefold()


def parse_top5(value):
    """List of raw label strings, or None when unusable."""
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            return None
    if not isinstance(value, list):
        return None
    out = []
    for x in value:
        if isinstance(x, dict):
            x = next((x[k] for k in LABEL_KEYS if isinstance(x.get(k), str)), None)
        if isinstance(x, str) and x.strip():
            out.append(x)
    return out or None


def score_case(row, gold: str, canon: dict) -> dict:
    """One prediction line (or None = missing) against the gold label."""
    if row is None:
        return {"status": "missing", "top1": INVALID, "top5": [], "top1_raw": "", "n_valid_in_top5": 0,
                "top1_correct": False, "top5_correct": False, "n_retries": None, "seconds": None}
    raw = parse_top5(row.get("top5"))
    mapped = [canon.get(norm(x)) for x in raw] if raw else []
    distinct = []
    for m in mapped:
        if m and m not in distinct:
            distinct.append(m)
    top5 = distinct[:5]
    if not raw:
        status, top1 = "unparsable", INVALID
    elif mapped[0] is None:
        status, top1 = "out_of_set", INVALID
    else:
        status, top1 = "ok", mapped[0]
    return {"status": status, "top1": top1, "top5": top5, "top1_raw": raw[0] if raw else "",
            "n_valid_in_top5": len(top5), "top1_correct": top1 == gold, "top5_correct": gold in top5,
            "n_retries": row.get("n_retries"), "seconds": row.get("seconds")}


def load_predictions(paths) -> tuple:
    """{config: {case_id: row}}, configs in input order."""
    preds, order = {}, []
    for p in paths:
        p = Path(p)
        if not p.exists():
            sys.exit(f"{p} missing")
        for r in read_jsonl(p):
            cfg = str(r.get("config") or p.stem)
            cid = r.get("case_id")
            if not cid:
                sys.exit(f"{p}: a line without case_id")
            if cfg not in preds:
                preds[cfg] = {}
                order.append(cfg)
            if cid in preds[cfg]:
                sys.exit(f"{p}: case {cid} appears twice for config {cfg}")
            preds[cfg][cid] = r
    return preds, order


def load_retrieval(path) -> dict:
    """{(config or None, case_id): [labels of the retrieved cases, best first]}."""
    out = {}
    for r in read_jsonl(path):
        cid = r.get("case_id") or r.get("query_case_id")
        if "labels" in r:
            labels = [str(x) for x in r["labels"]]
        else:
            labels = [str(h.get("label")) for h in r.get("hits", [])]
        out[(r.get("config"), cid)] = labels[:5]
    return out


# --------------------------------------------------------------------------- metrics
def config_metrics(cfg: str, cases: pd.DataFrame, labels: list, extra_preds: int) -> dict:
    n = len(cases)
    k1, k5 = int(cases.top1_correct.sum()), int(cases.top5_correct.sum())
    per = cases.groupby("gold").agg(n=("case_id", "size"), top1=("top1_correct", "mean"),
                                    top5=("top5_correct", "mean"))
    st = Counter(cases.status)
    pred = cases[cases.status != "missing"]
    retr = pd.to_numeric(pred.n_retries, errors="coerce")
    secs = pd.to_numeric(pred.seconds, errors="coerce")
    lo1, hi1 = wilson(k1, n)
    lo5, hi5 = wilson(k5, n)
    return {"config": cfg, "n": n, "n_predictions": len(pred), "top1_correct": k1, "top1": k1 / n if n else float("nan"),
            "top1_lo": lo1, "top1_hi": hi1, "top5_correct": k5, "top5": k5 / n if n else float("nan"),
            "top5_lo": lo5, "top5_hi": hi5, "macro_top1": per.top1.mean(), "macro_top5": per.top5.mean(),
            "n_labels_tested": len(per), "n_invalid": n - st["ok"], "invalid_share": (n - st["ok"]) / n if n else float("nan"),
            "n_missing": st["missing"], "n_unparsable": st["unparsable"], "n_out_of_set": st["out_of_set"],
            "n_top5_fewer_than_5_valid": int((pred.n_valid_in_top5 < 5).sum()),
            "mean_retries": retr.mean(), "mean_seconds": secs.mean(), "total_seconds": secs.sum(),
            "ignored_predictions_not_in_gold": extra_preds}


def confusion(cases: pd.DataFrame, rows: list, labels: list) -> pd.DataFrame:
    cm = pd.DataFrame(0, index=rows, columns=labels + [INVALID])
    for g, p in zip(cases.gold, cases.top1):
        cm.loc[g, p] += 1
    return cm


def top_confusions(cm: pd.DataFrame, n=10) -> list:
    pairs = [(int(cm.loc[t, p]), t, p) for t in cm.index for p in cm.columns if t != p and cm.loc[t, p] > 0]
    pairs.sort(key=lambda x: (-x[0], x[1], x[2]))
    return pairs[:n]


# --------------------------------------------------------------------------- charts
def safe(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", name)


def plot_confusion(cm: pd.DataFrame, cfg: str, path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("seq_blue", SEQ_RAMP)
    counts = cm.to_numpy()
    rowsum = counts.sum(axis=1, keepdims=True)
    share = counts / rowsum.clip(min=1)
    nr, nc = counts.shape
    fig, ax = plt.subplots(figsize=(0.48 * nc + 4.2, 0.42 * nr + 2.6), dpi=150)
    ax.imshow(share, cmap=cmap, vmin=0, vmax=1, aspect="auto")
    for i in range(nr):
        for j in range(nc):
            if counts[i, j]:
                ax.text(j, i, str(counts[i, j]), ha="center", va="center", fontsize=7.5,
                        color="#ffffff" if share[i, j] > 0.55 else INK)
    ax.set_xticks(range(nc), cm.columns, rotation=60, ha="right", fontsize=7.5, color=INK2)
    ax.set_yticks(range(nr), [f"{t} (n={int(s)})" for t, s in zip(cm.index, rowsum[:, 0])], fontsize=7.5, color=INK2)
    ax.set_xticks([x - 0.5 for x in range(1, nc)], minor=True)
    ax.set_yticks([y - 0.5 for y in range(1, nr)], minor=True)
    ax.grid(which="minor", color=GRID, linewidth=0.6)
    ax.tick_params(which="both", length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xlabel("Predicted top-1 label", color=INK2, fontsize=9)
    ax.set_ylabel("True label", color=INK2, fontsize=9)
    ax.set_title(f"Confusion matrix, top-1 prediction - {cfg}\n(cell = number of cases; shade = share of the true label's cases)",
                 fontsize=10, color=INK, loc="left")
    fig.tight_layout()
    fig.savefig(path, facecolor="#ffffff")
    plt.close(fig)


def plot_per_label(per: pd.DataFrame, cfg: str, path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    labels = list(per.index)
    y = range(len(labels))
    h = 0.36
    fig, ax = plt.subplots(figsize=(8.5, 0.34 * len(labels) + 1.8), dpi=150)
    for i, lab in enumerate(labels):
        r = per.loc[lab]
        if r.n == 0:
            ax.text(0.005, i, "no test cases", va="center", fontsize=7, color=INK2)
            continue
        for dy, v, col in ((-h / 2 - 0.02, r.top1, TOP1_COLOR), (h / 2 + 0.02, r.top5, TOP5_COLOR)):
            ax.barh(i + dy, v, height=h, color=col)
            if v == 0:                                     # a 0% bar is invisible: say it
                ax.text(0.005, i + dy, "0%", va="center", fontsize=6.5, color=INK2)
    ax.set_yticks(list(y), [f"{lab} (n={int(per.loc[lab].n)})" for lab in labels], fontsize=7.5, color=INK2)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax.tick_params(axis="x", colors=INK2, labelsize=7.5)
    ax.tick_params(length=0)
    ax.grid(axis="x", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for s in ax.spines.values():
        s.set_visible(False)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=TOP1_COLOR, label="top-1 accuracy"), Patch(color=TOP5_COLOR, label="top-5 accuracy")],
              loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False, fontsize=8, labelcolor=INK2)
    ax.set_title(f"Per-label accuracy - {cfg}", fontsize=10, color=INK, loc="left", pad=22)
    fig.tight_layout()
    fig.savefig(path, facecolor="#ffffff")
    plt.close(fig)


# --------------------------------------------------------------------------- report helpers
def pct(x) -> str:
    return "-" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{100 * x:.1f}%"


def ci(p, lo, hi) -> str:
    return "-" if math.isnan(p) else f"{100 * p:.1f}% ({100 * lo:.1f}-{100 * hi:.1f})"


def num(x, d=2) -> str:
    return "-" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{d}f}"


def pval(p) -> str:
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def md_table(header, rows) -> list:
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return out + [""]


# --------------------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pred", nargs="+", required=True, help="predictions.jsonl file(s)")
    ap.add_argument("--gold", default=str(DEFAULT_GOLD))
    ap.add_argument("--labels", default=str(DEFAULT_LABELS))
    ap.add_argument("--retrieval", default=None, help="retrieval_results.jsonl (optional)")
    ap.add_argument("--compare", action="append", default=None, help="A:B (repeatable); default every pair")
    ap.add_argument("--run_name", required=True, help="output folder data/processed/eval/<run_name>/")
    ap.add_argument("--out_root", default=str(EVAL_ROOT))
    ap.add_argument("--no_plots", action="store_true")
    args = ap.parse_args(argv)

    labels = load_labels(Path(args.labels))
    canon = {norm(x): x for x in labels}
    gold_rows = read_jsonl(args.gold)
    gold = {}
    for r in gold_rows:
        if r["case_id"] in gold:
            sys.exit(f"{args.gold}: case {r['case_id']} appears twice")
        gold[r["case_id"]] = canon.get(norm(r["label"]), r["label"])
    unknown_gold = sorted({g for g in gold.values() if g not in labels})
    if unknown_gold:
        print(f"WARNING: gold labels not in the label set (kept as extra confusion rows): {unknown_gold}")
    preds, configs = load_predictions(args.pred)
    retrieval = load_retrieval(args.retrieval) if args.retrieval else None

    out = Path(args.out_root) / args.run_name
    out.mkdir(parents=True, exist_ok=True)
    case_ids = list(gold)
    cm_rows = labels + unknown_gold

    per_case, summary, per_label_rows, cms = [], [], [], {}
    for cfg in configs:
        rows = []
        for cid in case_ids:
            s = score_case(preds[cfg].get(cid), gold[cid], canon)
            rec = {"config": cfg, "case_id": cid, "gold": gold[cid], **s}
            if retrieval is not None:
                rl = retrieval.get((cfg, cid), retrieval.get((None, cid)))
                rec["rag_labels"] = rl
                rec["rag_has_gold"] = None if rl is None else gold[cid] in rl
                rec["rag_top1"] = rl[0] if rl else None
            rows.append(rec)
        cases = pd.DataFrame(rows)
        extra = len(set(preds[cfg]) - set(gold))
        summary.append(config_metrics(cfg, cases, labels, extra))
        per = cases.groupby("gold").agg(n=("case_id", "size"), top1=("top1_correct", "mean"),
                                        top5=("top5_correct", "mean")).reindex(cm_rows)
        per["n"] = per["n"].fillna(0).astype(int)
        for lab, r in per.iterrows():
            per_label_rows.append({"config": cfg, "label": lab, "n": int(r.n), "top1": r.top1, "top5": r.top5})
        cms[cfg] = confusion(cases, cm_rows, labels)
        if not args.no_plots:
            plot_confusion(cms[cfg], cfg, out / f"confusion_{safe(cfg)}.png")
            plot_per_label(per, cfg, out / f"per_label_{safe(cfg)}.png")
        per_case.append(cases)
    pc = pd.concat(per_case, ignore_index=True)

    # paired comparisons
    if args.compare:
        pairs = []
        for c in args.compare:
            a, _, b = c.partition(":")
            if a not in preds or b not in preds:
                sys.exit(f"--compare {c}: unknown config (have {configs})")
            pairs.append((a, b))
    else:
        pairs = list(itertools.combinations(configs, 2))
    paired, paired_cases = [], []
    for a, b in pairs:
        common = [c for c in case_ids if c in preds[a] and c in preds[b]]
        A = pc[pc.config == a].set_index("case_id").loc[common]
        B = pc[pc.config == b].set_index("case_id").loc[common]
        for metric in ("top1_correct", "top5_correct"):
            ra, rb = A[metric].astype(bool), B[metric].astype(bool)
            both, a_only, b_only = int((ra & rb).sum()), int((ra & ~rb).sum()), int((~ra & rb).sum())
            m = mcnemar(a_only, b_only)
            paired.append({"config_a": a, "config_b": b, "metric": metric.replace("_correct", ""), "n_common": len(common),
                           "both_right": both, "fixed_by_b": b_only, "broken_by_b": a_only,
                           "both_wrong": len(common) - both - a_only - b_only,
                           "acc_a": ra.mean() if common else float("nan"), "acc_b": rb.mean() if common else float("nan"),
                           "p_mcnemar_exact": m["p_exact"], "chi2_cc": m["chi2"], "p_mcnemar_chi2": m["p_chi2"]})
            for cid in common:
                if ra[cid] != rb[cid]:
                    paired_cases.append({"config_a": a, "config_b": b, "metric": metric.replace("_correct", ""),
                                         "case_id": cid, "gold": gold[cid], "change": "fixed" if rb[cid] else "broken",
                                         "pred_a": A.loc[cid, "top1"], "pred_b": B.loc[cid, "top1"]})

    # retrieval split
    rag_rows = []
    if retrieval is not None:
        for cfg in configs:
            sub = pc[(pc.config == cfg) & pc.rag_has_gold.notna()]
            for split, part in (("RAG right", sub[sub.rag_has_gold == True]),   # noqa: E712
                                ("RAG wrong", sub[sub.rag_has_gold == False])):  # noqa: E712
                n = len(part)
                k1, k5 = int(part.top1_correct.sum()), int(part.top5_correct.sum())
                follows = [t == r for t, r in zip(part.top1, part.rag_top1)]
                in_rag = [t in (rl or []) for t, rl in zip(part.top1, part.rag_labels)]
                misled = [(not ok) and t in (rl or []) for ok, t, rl in zip(part.top1_correct, part.top1, part.rag_labels)]
                lo, hi = wilson(k1, n)
                rag_rows.append({"config": cfg, "split": split, "n": n, "top1": k1 / n if n else float("nan"),
                                 "top1_lo": lo, "top1_hi": hi, "top5": k5 / n if n else float("nan"),
                                 "top1_equals_rag_top1": sum(follows) / n if n else float("nan"),
                                 "top1_in_rag_labels": sum(in_rag) / n if n else float("nan"),
                                 "wrong_and_in_rag_labels": sum(misled) / n if n else float("nan")})

    # ------------------------------------------------------------------ write files
    res = pd.DataFrame(summary)
    res.to_csv(out / "results.csv", index=False)
    pl = pd.DataFrame(per_label_rows)
    pl.to_csv(out / "per_label.csv", index=False)
    pcw = pc.copy()
    pcw["top5"] = pcw["top5"].map(lambda x: " | ".join(x))
    if "rag_labels" in pcw:
        pcw["rag_labels"] = pcw["rag_labels"].map(lambda x: "" if x is None else " | ".join(x))
    pcw.to_csv(out / "per_case.csv", index=False, quoting=csv.QUOTE_MINIMAL)
    pd.DataFrame(paired).to_csv(out / "paired.csv", index=False)
    pd.DataFrame(paired_cases, columns=["config_a", "config_b", "metric", "case_id", "gold", "change", "pred_a",
                                        "pred_b"]).to_csv(out / "paired_cases.csv", index=False)
    if rag_rows:
        pd.DataFrame(rag_rows).to_csv(out / "rag_split.csv", index=False)
    for cfg, cm in cms.items():
        cm.to_csv(out / f"confusion_{safe(cfg)}.csv")

    # ------------------------------------------------------------------ results.md
    L = [f"# Evaluation: {args.run_name}", "",
         f"- created {dt.datetime.now().isoformat(timespec='seconds')}",
         f"- gold: `{args.gold}` ({len(gold)} cases, {len(set(gold.values()))} labels present)",
         f"- label set: `{args.labels}` ({len(labels)} labels)",
         f"- predictions: " + ", ".join(f"`{p}`" for p in args.pred),
         f"- retrieval results: `{args.retrieval}`" if args.retrieval else "- retrieval results: not given", ""]
    if "dev_only" in str(args.gold):
        L += ["> **DEV ONLY**: the gold file is the development set, not the test set. Do not report these numbers.", ""]
    L += ["Invalid cases (missing, unparsable, top-1 outside the label set) stay in the denominator and count as wrong. "
          "95% CI = Wilson. Macro = mean over the labels that have test cases.", "", "## 1. Accuracy", ""]
    L += md_table(["config", "n", "top-1 (95% CI)", "top-5 (95% CI)", "macro top-1", "macro top-5", "labels tested"],
                  [[r.config, r.n, ci(r.top1, r.top1_lo, r.top1_hi), ci(r.top5, r.top5_lo, r.top5_hi),
                    pct(r.macro_top1), pct(r.macro_top5), r.n_labels_tested] for r in res.itertuples()])
    L += ["## 2. Output quality", ""]
    L += md_table(["config", "n", "invalid", "missing", "unparsable", "top-1 out of set", "top-5 with < 5 valid labels",
                   "mean retries", "mean s / case", "ignored (not in gold)"],
                  [[r.config, r.n, f"{r.n_invalid} ({pct(r.invalid_share)})", r.n_missing, r.n_unparsable,
                    r.n_out_of_set, r.n_top5_fewer_than_5_valid, num(r.mean_retries), num(r.mean_seconds, 1),
                    r.ignored_predictions_not_in_gold] for r in res.itertuples()])
    L += ["## 3. Per-label accuracy (top-1 / top-5)", ""]
    tested = [lab for lab in cm_rows if pl[(pl.label == lab)].n.max() > 0]
    rows = []
    for lab in cm_rows:
        sub = pl[pl.label == lab].set_index("config")
        n = int(sub.n.iloc[0])
        rows.append([lab, n] + [("-" if n == 0 else f"{pct(sub.loc[c, 'top1'])} / {pct(sub.loc[c, 'top5'])}") for c in configs])
    L += md_table(["label", "n"] + configs, rows)
    L += [f"{len(tested)} of {len(cm_rows)} labels have test cases.", "", "## 4. Most frequent confusions (top-1, true -> predicted)", ""]
    for cfg in configs:
        tc = top_confusions(cms[cfg])
        L += [f"**{cfg}** ([confusion matrix](confusion_{safe(cfg)}.png), [per label](per_label_{safe(cfg)}.png))", ""]
        L += md_table(["#", "true", "predicted", "cases"], [[i + 1, t, p, k] for i, (k, t, p) in enumerate(tc)]) if tc \
            else ["no confusions", ""]
    if paired:
        L += ["## 5. Paired comparison (same cases)", "",
              "fixed = A wrong, B right; broken = A right, B wrong. McNemar exact = two-sided binomial test on "
              "fixed vs broken; chi2 with continuity correction for reference.", ""]
        L += md_table(["A", "B", "metric", "n", "acc A", "acc B", "both right", "fixed", "broken", "both wrong",
                       "McNemar p (exact)", "p (chi2)"],
                      [[p["config_a"], p["config_b"], p["metric"], p["n_common"], pct(p["acc_a"]), pct(p["acc_b"]),
                        p["both_right"], p["fixed_by_b"], p["broken_by_b"], p["both_wrong"], pval(p["p_mcnemar_exact"]),
                        pval(p["p_mcnemar_chi2"])] for p in paired])
        for a, b in pairs:
            sub = [x for x in paired_cases if x["config_a"] == a and x["config_b"] == b and x["metric"] == "top1"]
            if sub:
                L += [f"Top-1 changes {a} -> {b} (first 30; all in `paired_cases.csv`):", ""]
                L += md_table(["case", "gold", "change", f"{a}", f"{b}"],
                              [[x["case_id"], x["gold"], x["change"], x["pred_a"], x["pred_b"]] for x in sub[:30]])
    if rag_rows:
        L += ["## 6. Accuracy split by retrieval (gold label among the 5 retrieved cases?)", ""]
        sub = pc[pc.config == configs[0]]
        have = sub.rag_has_gold.notna()
        rh1 = (sub[have].rag_top1 == sub[have].gold).mean() if have.any() else float("nan")
        L += [f"Retrieval itself: hit@1 {pct(rh1)}, hit@5 {pct(sub[have].rag_has_gold.astype(float).mean())} "
              f"({int(have.sum())} of {len(sub)} cases have retrieval results).", "",
              "*follows RAG* = model top-1 equals the label of the first retrieved case; *misled* = model top-1 wrong "
              "and equal to one of the retrieved labels (read it in the RAG-wrong rows).", ""]
        L += md_table(["config", "split", "n", "top-1 (95% CI)", "top-5", "follows RAG top-1", "top-1 among RAG labels",
                       "misled"],
                      [[r["config"], r["split"], r["n"], ci(r["top1"], r["top1_lo"], r["top1_hi"]), pct(r["top5"]),
                        pct(r["top1_equals_rag_top1"]), pct(r["top1_in_rag_labels"]), pct(r["wrong_and_in_rag_labels"])]
                       for r in rag_rows])
    (out / "results.md").write_text("\n".join(L), encoding="utf-8")

    for r in res.itertuples():
        print(f"[{r.config}] n={r.n} top-1 {ci(r.top1, r.top1_lo, r.top1_hi)} | top-5 {ci(r.top5, r.top5_lo, r.top5_hi)} | "
              f"macro {pct(r.macro_top1)} / {pct(r.macro_top5)} | invalid {r.n_invalid}")
    print(f"-> {out}")
    return out


if __name__ == "__main__":
    main()
