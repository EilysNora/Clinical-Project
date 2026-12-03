"""
Fake prediction files for self-testing scripts/eval/evaluate.py (no model, no API calls).

From the gold file (default: the 25 dev cases, data/processed/dev_only/fake_test_cases.jsonl) it writes
to data/processed/eval/fake_predictions/:
  predictions_perfect.jsonl   config "fake_perfect": top-1 = gold label, 4 other labels after it.
                              Some entries use other spellings that must still match
                              ("tuberculosis", "1. Dengue", "COVID-19.") -> must score 100%.
  predictions_random.jsonl    config "fake_random": 5 random labels (seed 42), plus 2 unparsable
                              outputs, 1 top-1 outside the label set and 1 missing case.
  retrieval_results_fake.jsonl  5 random retrieved labels per case; about half contain the gold label.

  python scripts/eval/make_fake_predictions.py
"""

import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluate as E  # noqa: E402

OUT = E.EVAL_ROOT / "fake_predictions"
VARIANTS = [str.lower, lambda s: f"1. {s}", lambda s: f"{s}.", lambda s: f"  {s.upper()} "]


def write(path: Path, rows: list):
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    print(f"{path}: {len(rows)} lines")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gold", default=str(E.DEFAULT_GOLD))
    ap.add_argument("--labels", default=str(E.DEFAULT_LABELS))
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)
    labels = E.load_labels(Path(args.labels))
    gold = [(r["case_id"], r["label"]) for r in E.read_jsonl(args.gold)]
    rng = random.Random(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    perfect, rand, retr = [], [], []
    for i, (cid, g) in enumerate(gold):
        others = rng.sample([x for x in labels if x != g], 4)
        top1 = VARIANTS[i % len(VARIANTS)](g) if i % 3 == 0 else g
        top5 = [top1] + others
        perfect.append({"case_id": cid, "config": "fake_perfect", "top5": top5,
                        "explanation": f"fake: gold label {g} first", "raw_output": json.dumps({"top5": top5}),
                        "n_retries": 0, "seconds": round(rng.uniform(1, 4), 2)})

        if i == 0:                                       # missing case: no line
            pass
        elif i in (1, 2):                                # unparsable output
            rand.append({"case_id": cid, "config": "fake_random", "top5": None if i == 1 else "not json [",
                         "explanation": "", "raw_output": "Sorry, I cannot ...", "n_retries": 2,
                         "seconds": round(rng.uniform(5, 9), 2)})
        else:
            top5 = rng.sample(labels, 5)
            if i == 3:
                top5[0] = "Malaria"                      # outside the 20 labels
            rand.append({"case_id": cid, "config": "fake_random", "top5": top5, "explanation": "fake: random",
                         "raw_output": json.dumps({"top5": top5}), "n_retries": rng.choice([0, 0, 1]),
                         "seconds": round(rng.uniform(1, 4), 2)})

        rl = rng.sample([x for x in labels if x != g], 5)
        if i % 2 == 0:
            rl[rng.randrange(5)] = g
        retr.append({"case_id": cid, "hits": [{"rank": k + 1, "case_id": f"FAKE{i}_{k}", "label": lab}
                                              for k, lab in enumerate(rl)]})

    write(out / "predictions_perfect.jsonl", perfect)
    write(out / "predictions_random.jsonl", rand)
    write(out / "retrieval_results_fake.jsonl", retr)
    return out


if __name__ == "__main__":
    main()
