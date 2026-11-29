"""
Mistral chat-completions client for step 3 (case structuring), used by
step3_structure_cases.py --provider mistral. Labelling (step 2b) stays on Gemini.

- Endpoint POST https://api.mistral.ai/v1/chat/completions (raw HTTP via httpx, no SDK),
  key from .env MISTRAL_API_KEY (never printed, logged or written to any file).
- Structured output (docs checked 2026-11-29, "Custom structured outputs"):
    "response_format": {"type": "json_schema",
                        "json_schema": {"name": ..., "schema": {...}, "strict": true}}
  The pydantic schema is converted by mistral_schema(): $refs inlined, every object
  gets additionalProperties=false and all its properties required (strict mode).
- temperature 0 (TEMPERATURE), max_tokens MAX_OUTPUT_TOKENS.
- Limiter (free tier of this key: 250,000 tokens/min, 1 request/s): at most 1 request
  start per MIN_INTERVAL s, and input+output tokens over a sliding 60 s window
  <= TPM * SAFETY. Before a request its tokens are reserved with a conservative
  estimate (prompt chars / 3 + max_tokens); after the response the reservation is
  replaced by usage.total_tokens.
- Rate-limit headers: the docs list none, so every response header whose name contains
  "ratelimit" (or Retry-After) is kept and logged per request (values only). A
  "remaining ... tokens" header lower than the next request's estimate makes the
  limiter wait; a "remaining ... month" header lower than the estimate stops the run.
- 429: back off (Retry-After header, else 5, 10, 20, 40, 80 s; at most RATE_RETRIES),
  5xx: 30 s, 60 s, 120 s. 402, or a 429 / 403 whose body mentions a monthly / credit /
  spending / billing limit -> MistralHardLimit (the caller stops cleanly and can resume);
  401 / 403 otherwise -> MistralHardLimit as well (bad key: every further call would fail).
- Requests are logged by the caller to <out_dir>/mistral_requests_log.jsonl. That file
  name does not match step 2b's PROJECT_LOG_GLOBS (".../requests_log.jsonl"), so
  Mistral calls never count against the Gemini 480/day ceiling.
"""

import json
import logging
import os
import random
import re
import time
from collections import deque

import httpx

log = logging.getLogger(__name__)

API_URL = "https://api.mistral.ai/v1/chat/completions"
DEFAULT_MODEL = "mistral-medium-2604"    # Mistral Medium 3.5 (dated id). mistral-large-2512 -> HTTP 403
                                         # tier_not_allowed on this key (2026-11-29); no Large model in its list
TEMPERATURE = 0.0
MAX_OUTPUT_TOKENS = 6000                 # structured case JSON; pilot outputs are far below this
TPM = 250_000                            # tokens / minute (input + output), this key's free tier
RPS = 1.0                                # requests / second
SAFETY = 0.9                             # use at most 90 % of the token window
MIN_INTERVAL = 1.0 / RPS + 0.15          # seconds between request starts
CHARS_PER_TOKEN_EST = 3.0                # conservative (real clinical English ~3.5-4.5)
RATE_RETRIES = 5
SERVER_BACKOFF = [30, 60, 120]
TIMEOUT_S = 180
HARD_LIMIT_RE = re.compile(r"month|credit|spending|billing|payment|insufficient|exhaust|budget|subscription",
                           re.IGNORECASE)


class MistralHardLimit(Exception):
    """Monthly / credit / spending limit or auth failure: stop the run cleanly."""


class MistralAPIError(Exception):
    def __init__(self, status, message):
        super().__init__(f"HTTP {status}: {message}")
        self.status = status


def api_key() -> str:
    key = os.environ.get("MISTRAL_API_KEY")
    if not key:
        raise SystemExit("MISTRAL_API_KEY not found in environment / .env")
    return key


# -----------------------------------------------------------------------------
def mistral_schema(pyd_schema: dict) -> dict:
    """Pydantic JSON schema -> self-contained strict schema: $ref inlined, $defs removed,
    additionalProperties=false and required=all properties on every object."""
    defs = pyd_schema.get("$defs", {})

    def walk(node):
        if isinstance(node, dict):
            if "$ref" in node:
                return walk(defs[node["$ref"].split("/")[-1]])
            out = {k: walk(v) for k, v in node.items() if k != "$defs"}
            if out.get("type") == "object" and "properties" in out:
                out["additionalProperties"] = False
                out["required"] = list(out["properties"])
            return out
        if isinstance(node, list):
            return [walk(x) for x in node]
        return node

    return walk(pyd_schema)


def response_format(pyd_model) -> dict:
    return {"type": "json_schema",
            "json_schema": {"name": pyd_model.__name__, "schema": mistral_schema(pyd_model.model_json_schema()),
                            "strict": True}}


def estimate_tokens(text: str) -> int:
    return int(len(text) / CHARS_PER_TOKEN_EST) + 1


# -----------------------------------------------------------------------------
class MistralLimiter:
    """1 request/s and a sliding 60 s token window (input + output). Also enforces the
    caller's hard attempt budget (all days), like the Gemini pilot budget."""

    def __init__(self, tpm=TPM, min_interval=MIN_INTERVAL, budget=None, used=0):
        self.cap = int(tpm * SAFETY)
        self.min_interval = min_interval
        self.window = deque()            # [time, tokens] of the last 60 s
        self.last_start = 0.0
        self.budget, self.used = budget, used
        self.header_wait_until = 0.0

    def _prune(self, now):
        while self.window and now - self.window[0][0] > 60:
            self.window.popleft()

    def tokens_last_minute(self):
        self._prune(time.time())
        return sum(t for _, t in self.window)

    def acquire(self, est_tokens: int) -> list:
        """Waits until the request may start; returns its reservation (to settle later)."""
        if self.budget is not None and self.used >= self.budget:
            raise BudgetReached(f"step-3 attempt budget reached: {self.used}/{self.budget}")
        est = min(est_tokens, self.cap)
        while True:
            now = time.time()
            self._prune(now)
            waits = [self.last_start + self.min_interval - now, self.header_wait_until - now]
            if self.window and sum(t for _, t in self.window) + est > self.cap:
                waits.append(60 - (now - self.window[0][0]) + 0.2)
            w = max(waits)
            if w <= 0:
                break
            time.sleep(w)
        res = [time.time(), est]
        self.window.append(res)
        self.last_start = res[0]
        self.used += 1
        return res

    @staticmethod
    def settle(reservation: list, actual_tokens):
        if actual_tokens:
            reservation[1] = int(actual_tokens)

    def apply_headers(self, rl: dict, next_est: int):
        """Use rate-limit headers if the API sends any (names are not documented)."""
        for k, v in rl.items():
            try:
                val = float(v)
            except ValueError:
                continue
            kl = k.lower()
            if "remaining" in kl and "month" in kl and val < next_est:
                raise MistralHardLimit(f"monthly limit nearly used: header {k}={v}")
            if "remaining" in kl and "token" in kl and "month" not in kl and val < next_est:
                reset = next((float(x) for h, x in rl.items() if "reset" in h.lower()
                              and re.fullmatch(r"\d+(\.\d+)?", str(x))), 60.0)
                self.header_wait_until = time.time() + min(reset, 60.0) + 0.5
                log.info("Mistral: header %s=%s < next estimate %d, waiting %.0fs", k, v, next_est, min(reset, 60))


class BudgetReached(Exception):
    pass


def _ratelimit_headers(h: httpx.Headers) -> dict:
    return {k: v for k, v in h.items() if "ratelimit" in k.lower() or k.lower() == "retry-after"}


def _retry_after(h: httpx.Headers):
    v = h.get("retry-after")
    try:
        return float(v) + 0.5 if v is not None else None
    except ValueError:
        return None


# -----------------------------------------------------------------------------
class MistralClient:
    def __init__(self, model=DEFAULT_MODEL, key=None):
        self.model = model
        self._http = httpx.Client(timeout=TIMEOUT_S, headers={
            "Authorization": f"Bearer {key or api_key()}", "Content-Type": "application/json",
            "Accept": "application/json"})

    def close(self):
        self._http.close()

    def structured(self, limiter: MistralLimiter, system_prompt: str, user_prompt: str, pyd_model) -> tuple:
        """Returns (content_text, info). info: attempts, usage, ratelimit_headers, finish_reason.
        Raises MistralHardLimit / BudgetReached (stop) or MistralAPIError (this case failed);
        both carry .attempts."""
        body = {"model": self.model, "temperature": TEMPERATURE, "max_tokens": MAX_OUTPUT_TOKENS,
                "messages": [{"role": "system", "content": system_prompt},
                             {"role": "user", "content": user_prompt}],
                "response_format": response_format(pyd_model)}
        est = estimate_tokens(system_prompt + user_prompt + json.dumps(body["response_format"])) + MAX_OUTPUT_TOKENS
        attempts = n_429 = n_5xx = 0
        rl = {}
        while True:
            try:
                res = limiter.acquire(est)
            except BudgetReached as e:
                e.attempts = attempts
                raise
            attempts += 1
            try:
                r = self._http.post(API_URL, json=body)
            except httpx.HTTPError as e:            # network / timeout: count as a server error
                limiter.settle(res, None)
                if n_5xx < len(SERVER_BACKOFF):
                    time.sleep(SERVER_BACKOFF[n_5xx])
                    n_5xx += 1
                    continue
                err = MistralAPIError("network", type(e).__name__)
                err.attempts = attempts
                raise err
            rl = _ratelimit_headers(r.headers)
            if r.status_code == 200:
                data = r.json()
                usage = data.get("usage") or {}
                limiter.settle(res, usage.get("total_tokens"))
                limiter.apply_headers(rl, est)
                choice = data["choices"][0]
                return choice["message"]["content"], {
                    "attempts": attempts, "usage": usage, "ratelimit_headers": rl,
                    "finish_reason": choice.get("finish_reason"), "model_returned": data.get("model")}
            limiter.settle(res, 0)                  # rejected requests: no tokens processed
            msg = r.text[:300]
            if r.status_code == 402 or (r.status_code in (403, 429) and HARD_LIMIT_RE.search(msg)):
                e = MistralHardLimit(f"HTTP {r.status_code}: {msg}")
                e.attempts = attempts
                raise e
            if r.status_code in (401, 403):
                e = MistralHardLimit(f"HTTP {r.status_code} (authentication / permission): {msg}")
                e.attempts = attempts
                raise e
            if r.status_code == 429 and n_429 < RATE_RETRIES:
                delay = _retry_after(r.headers) or (5 * 2 ** n_429 + random.uniform(0, 1))
                n_429 += 1
                log.info("Mistral 429 (attempt %d), backing off %.0fs; headers %s", attempts, delay, rl)
                time.sleep(delay)
                continue
            if r.status_code >= 500 and n_5xx < len(SERVER_BACKOFF):
                time.sleep(SERVER_BACKOFF[n_5xx])
                n_5xx += 1
                continue
            e = MistralAPIError(r.status_code, msg)
            e.attempts = attempts
            raise e
