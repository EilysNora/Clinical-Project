"""
Offline self-test of scripts/step3_mistral.py (no API call, no key needed): the HTTP
layer is replaced by httpx.MockTransport. Checks the strict schema conversion, the
request body, 429 back-off with Retry-After, 5xx retries, clean stops on monthly /
credit / auth errors, the attempt budget, the 1 request/s spacing and the token window.

  python scripts/checks/step3_mistral_selftest.py
"""

import json
import sys
import time
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import step3_mistral as mis  # noqa: E402
import step3_structure_cases as s3  # noqa: E402

OK_BODY = {"model": mis.DEFAULT_MODEL, "choices": [{"message": {"content": json.dumps(
    {"case_id": "x", "structured_fields": {}, "diagnostic_confirmation": [], "course_after_diagnosis": []})},
    "finish_reason": "stop"}], "usage": {"prompt_tokens": 2000, "completion_tokens": 500, "total_tokens": 2500}}


def client_with(responses, seen):
    it = iter(responses)

    def handler(req):
        seen.append(json.loads(req.content))
        status, body, headers = next(it)
        return httpx.Response(status, json=body, headers=headers)

    c = mis.MistralClient(key="test-key-not-real")
    c._http = httpx.Client(transport=httpx.MockTransport(handler))
    return c


def check(name, cond):
    print(("PASS " if cond else "FAIL ") + name)
    return bool(cond)


def main():
    mis.SERVER_BACKOFF = [0, 0, 0]
    ok = True
    # schema
    sch = mis.mistral_schema(s3.StructuredCaseV2.model_json_schema())
    txt = json.dumps(sch)
    ok &= check("schema: no $ref / $defs", "$ref" not in txt and "$defs" not in txt)
    sf = sch["properties"]["structured_fields"]
    ok &= check("schema: strict objects (additionalProperties false, all required)",
                sch["additionalProperties"] is False and sf["additionalProperties"] is False
                and set(sf["required"]) == set(s3.FIELDS)
                and set(sch["required"]) == {"case_id", "structured_fields", "diagnostic_confirmation",
                                             "course_after_diagnosis"})
    # success + body
    seen = []
    lim = mis.MistralLimiter(min_interval=0)
    c = client_with([(200, OK_BODY, {"x-ratelimit-remaining-tokens-minute": "240000"})], seen)
    text, info = c.structured(lim, "SYS", "USER", s3.StructuredCaseV2)
    b = seen[0]
    ok &= check("body: model, temperature 0, json_schema strict, system+user",
                b["model"] == mis.DEFAULT_MODEL and b["temperature"] == 0
                and b["response_format"]["type"] == "json_schema" and b["response_format"]["json_schema"]["strict"]
                and [m["role"] for m in b["messages"]] == ["system", "user"])
    ok &= check("usage + rate-limit headers returned", info["usage"]["total_tokens"] == 2500
                and "x-ratelimit-remaining-tokens-minute" in info["ratelimit_headers"] and info["attempts"] == 1)
    ok &= check("token window settled to actual usage", lim.tokens_last_minute() == 2500)
    # 429 with Retry-After, then 503, then ok
    seen = []
    c = client_with([(429, {"message": "Requests rate limit exceeded"}, {"retry-after": "0"}),
                     (503, {"message": "unavailable"}, {}), (200, OK_BODY, {})], seen)
    t0 = time.time()
    _, info = c.structured(mis.MistralLimiter(min_interval=0), "S", "U", s3.StructuredCaseV2)
    ok &= check("429 Retry-After + 503 retried, 3 attempts", info["attempts"] == 3 and time.time() - t0 < 5)
    # hard limits stop cleanly
    for status, msg in [(402, "Payment required"), (429, "Monthly usage limit exceeded"),
                        (429, "You have exhausted your credits"), (401, "Unauthorized")]:
        c = client_with([(status, {"message": msg}, {})], [])
        try:
            c.structured(mis.MistralLimiter(min_interval=0), "S", "U", s3.StructuredCaseV2)
            ok &= check(f"{status} {msg!r} -> MistralHardLimit", False)
        except mis.MistralHardLimit as e:
            ok &= check(f"{status} {msg!r} -> MistralHardLimit (attempts {e.attempts})", e.attempts == 1)
    # other 4xx: case error, not a stop
    c = client_with([(400, {"message": "Invalid schema"}, {})], [])
    try:
        c.structured(mis.MistralLimiter(min_interval=0), "S", "U", s3.StructuredCaseV2)
    except mis.MistralAPIError as e:
        ok &= check("400 -> MistralAPIError (case fails, run continues)", e.status == 400)
    # budget
    try:
        mis.MistralLimiter(budget=3, used=3).acquire(100)
        ok &= check("budget", False)
    except mis.BudgetReached:
        ok &= check("attempt budget -> BudgetReached", True)
    # spacing and token window
    lim = mis.MistralLimiter(min_interval=0.3)
    t0 = time.time()
    for _ in range(3):
        lim.acquire(10)
    ok &= check("min interval between request starts", time.time() - t0 >= 0.6)
    lim = mis.MistralLimiter(tpm=1000, min_interval=0)
    lim.window.append([time.time() - 59.0, 800])       # 800 of cap 900 used, frees in ~1 s
    t0 = time.time()
    lim.acquire(300)
    ok &= check("token window waits until the minute frees up", 0.8 <= time.time() - t0 < 3)
    # monthly header stop
    try:
        mis.MistralLimiter().apply_headers({"x-ratelimit-remaining-tokens-month": "100"}, 5000)
        ok &= check("monthly header", False)
    except mis.MistralHardLimit:
        ok &= check("remaining-tokens-month header < estimate -> MistralHardLimit", True)
    print("ALL PASS" if ok else "SOME FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
