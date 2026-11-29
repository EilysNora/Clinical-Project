"""
Token estimate for step 3 on Mistral (no API call). For the 30 pilot cases the exact
structure_v2 request is built (frozen system prompt + user prompt + response_format JSON;
the schema is counted as input because it may be injected into the prompt). Output size
is approximated by the structure_v1 first-pass outputs of the same cases (Gemini; v2 has
the same content split into one more list). Tokens are counted with a local stand-in
tokenizer (Qwen2.5, already in the HF cache; Mistral's Tekken tokenizer is not installed)
and with 3.5 / 4.5 characters per token as a range. Extrapolation to 3,000 / 6,000 cases
uses the eligible-case text lengths of the whole set (shortened like the prompt) scaled by
the pilot's tokens per character, and two rerun rates: 17/30 (v1 pilot) and 20 %.

Output: data/processed/step3/checks/token_estimate.md

  python scripts/checks/step3_token_estimate.py
"""

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import step2b_llm_labels as s2b  # noqa: E402
import step3_mistral as mis  # noqa: E402
import step3_structure_cases as s3  # noqa: E402

OUT = Path("data/processed/step3/checks/token_estimate.md")
V1_FIRST = Path("data/processed/step3/pilot/structured_v1.jsonl")
TOKENIZER = "Qwen/Qwen2.5-7B-Instruct"
RERUN_RATES = {"v1 pilot 17/30": 17 / 30, "20 %": 0.20}
N_CASES = [3000, 6000]
TPM = mis.TPM


def main():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(TOKENIZER, local_files_only=True)
    ntok = lambda s: len(tok.encode(s, add_special_tokens=False))  # noqa: E731

    version = s3.DEFAULT_PROMPT_VERSION
    cfg = s3.PROMPTS[version]
    system, sha = s3.load_frozen_prompt(version)
    rf = json.dumps(mis.response_format(cfg["schema"]), ensure_ascii=False)
    sample = pd.read_csv(Path(cfg["sample"]))
    texts = pd.read_parquet("data/processed/step2/keyword_filtered.parquet",
                            columns=["case_id", "case_text"]).set_index("case_id")["case_text"]
    v1 = {r["case_id"]: r for r in s2b.read_jsonl(V1_FIRST)}

    rows = []
    fixed_tok, fixed_chars = ntok(system) + ntok(rf), len(system) + len(rf)
    for cid in sample["case_id"]:
        user = s3.build_prompt(cid, texts[cid], None, cfg["rerun"])
        out = json.dumps({k: v1[cid][k] for k in ("case_id", "structured_fields", "diagnostic_confirmation")
                          if k in v1[cid]}, ensure_ascii=False, indent=1)
        rows.append({"case_id": cid, "text_chars": len(s2b.excerpt(texts[cid])), "user_chars": len(user),
                     "user_tok": ntok(user), "out_chars": len(out), "out_tok": ntok(out)})
    d = pd.DataFrame(rows)
    d["in_tok"] = fixed_tok + d["user_tok"]
    d["in_chars"] = fixed_chars + d["user_chars"]
    d["total_tok"] = d["in_tok"] + d["out_tok"]
    rerun_extra = ntok(cfg["rerun"]) + 30                  # rerun instruction + leaked terms

    # whole eligible set: shortened text lengths, scaled by the pilot's tokens / char of user text
    groups = pd.read_parquet("data/processed/step2/v2/preview_3303_v6/case_groups.parquet")
    el = groups[groups["eligible"]]["case_id"]
    pop_chars = texts.reindex(el).dropna().map(lambda t: len(s2b.excerpt(t)))
    tpc_user = d["user_tok"].sum() / d["user_chars"].sum()
    pop_in = fixed_tok + (pop_chars + (d["user_chars"] - d["text_chars"]).mean()) * tpc_user
    mean_out = d["out_tok"].mean()
    per_case_pop = pop_in.mean() + mean_out

    L = [f"# Step 3 on Mistral: token estimate (no API call)", "",
         f"- Prompt `{version}` sha256 `{sha[:16]}`, model `{mis.DEFAULT_MODEL}`; stand-in tokenizer "
         f"`{TOKENIZER}` (Mistral Tekken not installed; expect a few % difference)",
         f"- Fixed input per request: system prompt {ntok(system):,} + response_format schema {ntok(rf):,} "
         f"= {fixed_tok:,} tokens ({fixed_chars / fixed_tok:.2f} chars/token)",
         f"- Rerun request: + {rerun_extra} tokens (rerun instruction + leaked terms)", "",
         "## Pilot (30 cases)", "",
         "| per request | mean | median | max | sum 30 |", "|---|---|---|---|---|"]
    for k, lab in [("in_tok", "input tokens"), ("out_tok", "output tokens (v1 outputs as proxy)"),
                   ("total_tok", "input + output")]:
        L.append(f"| {lab} | {d[k].mean():,.0f} | {d[k].median():,.0f} | {d[k].max():,} | {d[k].sum():,} |")
    chars_total = d["in_chars"].sum() + d["out_chars"].sum()
    L += ["", f"- Character-based range for the 30 first-pass requests: {chars_total / 4.5:,.0f} "
              f"(4.5 chars/token) to {chars_total / 3.5:,.0f} (3.5 chars/token); stand-in tokenizer "
              f"{d['total_tok'].sum():,}",
          f"- Pilot run incl. reruns: {d['total_tok'].sum() * (1 + 17 / 30):,.0f} tokens at the v1 rerun rate "
          f"(17/30), i.e. far below one minute of the {TPM:,} tokens/min limit in total",
          f"- Throughput: at the mean of {d['total_tok'].mean():,.0f} tokens/request, 1 request/s (~52/min with "
          f"the {mis.MIN_INTERVAL:.2f} s spacing) uses ~{d['total_tok'].mean() * 60 / mis.MIN_INTERVAL / 1000:,.0f}k "
          f"tokens/min of the {TPM * mis.SAFETY / 1000:,.0f}k usable, so the request rate, not the token "
          "limit, is binding; only runs of very long cases make the token window wait", "",
          "## Extrapolation", "",
          f"- Eligible cases in the current set: {len(pop_chars):,}; mean shortened text {pop_chars.mean():,.0f} chars "
          f"(pilot {d['text_chars'].mean():,.0f}); estimated tokens per first-pass request on the whole set: "
          f"{pop_in.mean():,.0f} in + {mean_out:,.0f} out = {per_case_pop:,.0f}", "",
          "| cases | rerun rate | input tokens | output tokens | total tokens | time at ~250k tok/min |",
          "|---|---|---|---|---|---|"]
    for n in N_CASES:
        for lab, rr in RERUN_RATES.items():
            tin = n * (pop_in.mean() + rr * (pop_in.mean() + rerun_extra))
            tout = n * mean_out * (1 + rr)
            reqs = n * (1 + rr)
            minutes = max((tin + tout) / (TPM * mis.SAFETY), reqs * mis.MIN_INTERVAL / 60)
            L.append(f"| {n:,} | {lab} | {tin / 1e6:,.1f} M | {tout / 1e6:,.1f} M | **{(tin + tout) / 1e6:,.1f} M** "
                     f"| ~{minutes:,.0f} min ({reqs:,.0f} requests) |")
    L += ["", "Actual usage is logged per request (prompt_tokens / completion_tokens in "
              "mistral_requests_log.jsonl); replace this estimate with the pilot's real numbers after the run."]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
