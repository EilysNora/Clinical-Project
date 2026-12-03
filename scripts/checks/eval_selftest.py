"""
Self-test of scripts/eval/evaluate.py (offline, CPU only).

  1. unit: Wilson interval, McNemar exact / chi-square, label normalisation, top5 parsing;
  2. end to end on the 25 dev cases with scripts/eval/make_fake_predictions.py:
     - the perfect file gives 100% top-1 / top-5 / macro, 0 invalid, a diagonal confusion matrix;
     - the random file: 4 invalid (1 missing, 2 unparsable, 1 out of set), counts consistent;
     - paired random -> perfect: broken = 0, fixed = cases random gets wrong, McNemar p = 2 * 0.5^fixed;
     - the retrieval split covers every case once.
Output: data/processed/eval/selftest_fake/

  python scripts/checks/eval_selftest.py
"""

import math
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "eval"))
import evaluate as E  # noqa: E402
import make_fake_predictions as F  # noqa: E402

PASS = FAIL = 0


def check(name, ok):
    global PASS, FAIL
    PASS, FAIL = PASS + bool(ok), FAIL + (not ok)
    print(("PASS " if ok else "FAIL ") + name)


def close(a, b, tol=1e-4):
    return abs(a - b) <= tol


def main():
    import os
    os.chdir(ROOT)
    # ---- unit
    lo, hi = E.wilson(5, 10)
    check("wilson 5/10 = 0.2366-0.7634", close(lo, 0.23659, 1e-4) and close(hi, 0.76341, 1e-4))
    lo, hi = E.wilson(25, 25)
    check("wilson 25/25 lower = 0.8668, upper = 1", close(lo, 0.86681, 1e-4) and close(hi, 1.0, 1e-9))
    check("wilson 0/0 = nan", all(math.isnan(x) for x in E.wilson(0, 0)))
    m = E.mcnemar(3, 10)
    check("mcnemar exact b=3 c=10 p = 0.0923", close(m["p_exact"], 2 * 378 / 8192))
    check("mcnemar chi2 b=3 c=10 = 2.769", close(m["chi2"], 36 / 13))
    check("mcnemar b=c=0 p = 1", E.mcnemar(0, 0)["p_exact"] == 1.0)
    check("mcnemar symmetric", E.mcnemar(10, 3)["p_exact"] == m["p_exact"])
    canon = {E.norm(x): x for x in ["COVID-19", "Tuberculosis", "HIV infection"]}
    check("norm: '2) covid-19.' -> COVID-19", canon.get(E.norm("2) covid-19.")) == "COVID-19")
    check("norm: ' HIV   Infection ' -> HIV infection", canon.get(E.norm(" HIV   Infection ")) == "HIV infection")
    check("parse_top5: dicts and JSON strings", E.parse_top5('[{"diagnosis": "TB"}, "x"]') == ["TB", "x"])
    check("parse_top5: garbage -> None", E.parse_top5("not json") is None and E.parse_top5([]) is None)
    s = E.score_case({"top5": ["Tuberculosis", "tuberculosis", "COVID-19"]}, "COVID-19", canon)
    check("score: duplicates removed, top-5 hit", s["top5"] == ["Tuberculosis", "COVID-19"] and s["top5_correct"]
          and not s["top1_correct"])

    # ---- end to end
    fp = F.main([])
    out = E.main(["--run_name", "selftest_fake", "--pred", str(fp / "predictions_random.jsonl"),
                  str(fp / "predictions_perfect.jsonl"), "--retrieval", str(fp / "retrieval_results_fake.jsonl")])
    res = pd.read_csv(out / "results.csv").set_index("config")
    p, r = res.loc["fake_perfect"], res.loc["fake_random"]
    check("perfect: top-1 = top-5 = 100%", p.top1 == 1.0 and p.top5 == 1.0 and p.top1_correct == 25)
    check("perfect: macro top-1 = top-5 = 100%", p.macro_top1 == 1.0 and p.macro_top5 == 1.0)
    check("perfect: 0 invalid", p.n_invalid == 0)
    check("random: 4 invalid = 1 missing + 2 unparsable + 1 out of set",
          (r.n_invalid, r.n_missing, r.n_unparsable, r.n_out_of_set) == (4, 1, 2, 1))
    check("random: n = 25, 24 predictions", r.n == 25 and r.n_predictions == 24)
    cm = pd.read_csv(out / "confusion_fake_perfect.csv", index_col=0)
    check("perfect confusion matrix: diagonal only", sum(cm.loc[x, x] for x in cm.index) == 25 and cm.to_numpy().sum() == 25)
    cmr = pd.read_csv(out / "confusion_fake_random.csv", index_col=0)
    check("random confusion: invalid column = 4, diagonal = top-1 correct",
          cmr["invalid"].sum() == 4 and sum(cmr.loc[x, x] for x in cmr.index) == r.top1_correct)
    pr = pd.read_csv(out / "paired.csv")
    t1 = pr[(pr.config_a == "fake_random") & (pr.metric == "top1")].iloc[0]
    wrong = 24 - int(pd.read_csv(out / "per_case.csv").query("config == 'fake_random' and status != 'missing'").top1_correct.sum())
    check("paired top-1: broken 0, fixed = random's wrong cases (common 24)",
          t1.broken_by_b == 0 and t1.fixed_by_b == wrong and t1.n_common == 24)
    check("paired top-1: McNemar exact p = 2 * 0.5^fixed", close(t1.p_mcnemar_exact, min(1, 2 * 0.5 ** wrong), 1e-9))
    rs = pd.read_csv(out / "rag_split.csv")
    check("rag split: each config covers 25 cases, 13 RAG right",
          all(rs[rs.config == c].n.sum() == 25 for c in rs.config.unique())
          and int(rs[(rs.config == "fake_perfect") & (rs.split == "RAG right")].n.iloc[0]) == 13)
    check("rag split: perfect is 100% in both splits", (rs[rs.config == "fake_perfect"].top1 == 1.0).all())
    check("outputs exist", all((out / f).exists() for f in ["results.md", "results.csv", "per_case.csv",
                                                             "confusion_fake_perfect.png", "per_label_fake_random.png"]))
    print(f"\n{PASS} passed, {FAIL} failed")
    sys.exit(1 if FAIL else 0)


if __name__ == "__main__":
    main()
