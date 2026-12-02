"""Model adapters: Groq (text) and TypeSafe Jev (typed decisions). All calls are cached on disk by request hash
so the benchmark and demo replay offline. Keys come from .env (never committed)."""
from __future__ import annotations

import hashlib
import json
import os
import re
import time
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env", override=False)
CACHE = ROOT / "results" / "model_cache"
CACHE.mkdir(parents=True, exist_ok=True)
JEV_MODEL = os.environ.get("JEV_MODEL", "jev-1.13.0")
GROQ_MODEL = os.environ.get("GROQ_MODEL", "openai/gpt-oss-120b")
STATS = {"jev_calls": 0, "jev_in": 0, "jev_out": 0, "jev_ms": [], "groq_calls": 0, "groq_in": 0, "groq_out": 0, "groq_ms": [],
         "cache_hits": 0}


def _key(kind, payload):
    return hashlib.sha256((kind + json.dumps(payload, sort_keys=True)).encode()).hexdigest()[:24]


def _get(kind, payload):
    f = CACHE / f"{kind}_{_key(kind, payload)}.json"
    if f.exists():
        STATS["cache_hits"] += 1
        return json.loads(f.read_text(encoding="utf-8")), f
    return None, f


def groq_keys():
    """GROQ_API_KEY may hold several keys joined by separators; try them in order and skip rejected ones."""
    raw = os.environ.get("GROQ_API_KEY", "")
    return [k for k in re.split(r"[^A-Za-z0-9_]+", raw) if k.startswith("gsk_")]


_bad_keys: set = set()


def groq_chat(prompt, system="", max_tokens=400, temperature=0.7, tag=""):
    payload = {"m": GROQ_MODEL, "p": prompt, "s": system, "t": temperature, "tag": tag}
    hit, f = _get("groq", payload)
    if hit is not None:
        return hit["text"]
    from groq import AuthenticationError, Groq, RateLimitError
    last = None
    for k in groq_keys():
        if k in _bad_keys:
            continue
        try:
            t = time.time()
            r = Groq(api_key=k).chat.completions.create(
                model=GROQ_MODEL, temperature=temperature, max_completion_tokens=max_tokens, reasoning_effort="low",
                messages=([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}])
            text = (r.choices[0].message.content or "").strip()
            STATS["groq_calls"] += 1; STATS["groq_in"] += r.usage.prompt_tokens; STATS["groq_out"] += r.usage.completion_tokens
            STATS["groq_ms"].append((time.time() - t) * 1000)
            f.write_text(json.dumps({"text": text, "usage": [r.usage.prompt_tokens, r.usage.completion_tokens]}), encoding="utf-8")
            return text
        except AuthenticationError as e:
            _bad_keys.add(k); last = e
        except RateLimitError as e:
            last = e
    raise RuntimeError(f"no working Groq key ({type(last).__name__ if last else 'none configured'})")


def jev_client():
    from typesafe_sdk import TypeSafeClient
    return TypeSafeClient(api_key=os.environ.get("TYPESAFE_API_KEY") or os.environ.get("JEV_API_KEY"))


def jev_ask(state, questions_spec, tag=""):
    """questions_spec: {id: {"type": "noul"|"choice", "instructions": str, "criteria": {...}}}. Returns {id: answer dict}."""
    payload = {"m": JEV_MODEL, "state": state, "q": questions_spec}
    hit, f = _get("jev", payload)
    if hit is not None:
        return hit["answers"]
    from typesafe_sdk import Choice, Noul
    qs = {}
    for qid, q in questions_spec.items():
        qs[qid] = Noul(instructions=q["instructions"]) if q["type"] == "noul" else Choice(
            instructions=q["instructions"], criteria=q["criteria"])
    t = time.time()
    with jev_client() as c:
        r = c.system_one(state=state, questions=qs, model=JEV_MODEL)
    STATS["jev_calls"] += 1; STATS["jev_in"] += r.usage.input_tokens; STATS["jev_out"] += r.usage.output_tokens
    STATS["jev_ms"].append((time.time() - t) * 1000)
    ans = {}
    for qid, a in r.answers.items():
        d = a.model_dump() if hasattr(a, "model_dump") else dict(a.__dict__)
        ans[qid] = d
    f.write_text(json.dumps({"answers": ans, "usage": [r.usage.input_tokens, r.usage.output_tokens]}, default=str), encoding="utf-8")
    return ans
