#!/usr/bin/env python3
"""
collect.py -- run each prompt N times against each model and log raw answers.

Design notes that matter for the study:

* DEFAULT SAMPLING SETTINGS. We do not set temperature=0. The point is to
  measure the variance a real user (and a real GEO tool) actually sees, so we
  use each provider's default sampling. There is an optional --control arm that
  pins temperature=0 where the provider supports it, to show that even
  "deterministic" settings drift.

* NO SYSTEM PROMPT. Anything we add changes the distribution we are trying to
  measure.

* RESUMABLE. Every answer is appended to a JSONL file as soon as it arrives.
  Re-running skips (prompt_id, model, run, arm) triples already on disk, so a
  crash or a rate limit costs you nothing.

Usage:
    python src/collect.py --runs 30
    python src/collect.py --runs 30 --models openai perplexity gemini
    python src/collect.py --runs 5 --dry-run          # no API calls, fake data
    python src/collect.py --runs 30 --control         # add a temperature=0 arm
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from pathlib import Path

import yaml
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
CONFIG = ROOT / "config" / "prompts.yaml"

load_dotenv(ROOT / ".env")

_print_lock = threading.Lock()


def log(msg: str) -> None:
    with _print_lock:
        print(msg, flush=True)


# --------------------------------------------------------------------------- #
# Record
# --------------------------------------------------------------------------- #
@dataclass
class Answer:
    prompt_id: str
    lang: str
    model: str
    provider: str
    arm: str            # "default" | "control"
    run: int
    prompt: str
    text: str
    citations: list
    ts: str
    error: str | None = None

    def key(self) -> tuple:
        return (self.prompt_id, self.provider, self.arm, self.run)


# --------------------------------------------------------------------------- #
# Providers
# --------------------------------------------------------------------------- #
class Provider:
    name = "base"
    model = "unset"

    def available(self) -> bool:
        raise NotImplementedError

    def ask(self, prompt: str, temperature: float | None) -> tuple[str, list]:
        raise NotImplementedError


class OpenAIProvider(Provider):
    name = "openai"

    def __init__(self, model: str = "gpt-4o-mini"):
        self.model = model
        self._client = None

    def available(self) -> bool:
        return bool(os.getenv("OPENAI_API_KEY"))

    def _c(self):
        if self._client is None:
            from openai import OpenAI
            self._client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        return self._client

    def ask(self, prompt, temperature):
        kwargs = {"model": self.model,
                  "messages": [{"role": "user", "content": prompt}]}
        if temperature is not None:
            kwargs["temperature"] = temperature
        r = self._c().chat.completions.create(**kwargs)
        return r.choices[0].message.content or "", []


class PerplexityProvider(Provider):
    """Perplexity exposes an OpenAI-compatible endpoint and returns citations."""
    name = "perplexity"

    def __init__(self, model: str = "sonar"):
        self.model = model
        self._client = None

    def available(self) -> bool:
        return bool(os.getenv("PERPLEXITY_API_KEY"))

    def _c(self):
        if self._client is None:
            from openai import OpenAI
            self._client = OpenAI(api_key=os.getenv("PERPLEXITY_API_KEY"),
                                  base_url="https://api.perplexity.ai")
        return self._client

    def ask(self, prompt, temperature):
        kwargs = {"model": self.model,
                  "messages": [{"role": "user", "content": prompt}]}
        if temperature is not None:
            kwargs["temperature"] = temperature
        r = self._c().chat.completions.create(**kwargs)
        text = r.choices[0].message.content or ""
        cites = []
        for attr in ("citations", "search_results"):
            v = getattr(r, attr, None)
            if v:
                cites = [str(x) for x in v]
                break
        return text, cites


class GeminiProvider(Provider):
    name = "gemini"

    def __init__(self, model: str = "gemini-2.0-flash"):
        self.model = model
        self._client = None

    def available(self) -> bool:
        return bool(os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"))

    def _c(self):
        if self._client is None:
            from google import genai
            key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
            self._client = genai.Client(api_key=key)
        return self._client

    def ask(self, prompt, temperature):
        cfg = {"temperature": temperature} if temperature is not None else None
        r = self._c().models.generate_content(
            model=self.model, contents=prompt, config=cfg)
        return (r.text or ""), []


class DryRunProvider(Provider):
    """Fake provider so you can test the whole pipeline without spending money.

    Deliberately noisy: it shuffles a brand list with a skewed distribution so
    the analysis has realistic variance to chew on.
    """
    name = "dryrun"
    model = "dryrun-v1"

    def __init__(self, brand_lookup):
        self.brand_lookup = brand_lookup

    def available(self):
        return True

    def ask(self, prompt, temperature):
        brands = self.brand_lookup.get(prompt, ["Alpha", "Beta", "Gamma"])
        weights = [1.0 / (i + 1) ** 0.7 for i in range(len(brands))]
        picked, pool, w = [], list(brands), list(weights)
        for _ in range(min(5, len(pool))):
            choice = random.choices(pool, weights=w, k=1)[0]
            i = pool.index(choice)
            pool.pop(i); w.pop(i)
            picked.append(choice)
        time.sleep(0.01)
        body = " ".join(f"{i+1}. {b} is a strong option."
                        for i, b in enumerate(picked))
        return f"Here are some good choices. {body}", []


# --------------------------------------------------------------------------- #
# Collection
# --------------------------------------------------------------------------- #
def load_existing(path: Path) -> set:
    seen = set()
    if not path.exists():
        return seen
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                d = json.loads(line)
            except json.JSONDecodeError:
                continue
            if d.get("error"):
                continue        # retry failed calls on the next run
            seen.add((d["prompt_id"], d["provider"], d.get("arm", "default"),
                      d["run"]))
    return seen


def call_with_retry(provider: Provider, prompt: str, temperature,
                    attempts: int = 5):
    delay = 2.0
    last = None
    for i in range(attempts):
        try:
            return provider.ask(prompt, temperature), None
        except Exception as e:                       # noqa: BLE001
            last = e
            msg = str(e).lower()
            transient = any(s in msg for s in
                            ("rate", "429", "timeout", "503", "502",
                             "overload", "connection", "temporarily"))
            if i == attempts - 1 or not transient:
                break
            sleep = delay * (2 ** i) * (0.5 + random.random())
            log(f"    retry {i+1}/{attempts-1} in {sleep:.1f}s -- {e}")
            time.sleep(sleep)
    return (None, None), last


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=30,
                    help="samples per prompt per model (default 30)")
    ap.add_argument("--models", nargs="*",
                    default=["openai", "perplexity", "gemini"])
    ap.add_argument("--workers", type=int, default=4,
                    help="parallel requests (keep low to avoid rate limits)")
    ap.add_argument("--dry-run", action="store_true",
                    help="no API calls; generate synthetic data to test the pipeline")
    ap.add_argument("--control", action="store_true",
                    help="also run a temperature=0 arm")
    ap.add_argument("--only", nargs="*", default=None,
                    help="restrict to these prompt ids")
    ap.add_argument("--lang", default=None, choices=["en", "de"],
                    help="restrict to one language")
    ap.add_argument("--out", default=None, help="output JSONL path")
    args = ap.parse_args()

    cfg = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    prompts = cfg["prompts"]
    if args.only:
        prompts = [p for p in prompts if p["id"] in args.only]
    if args.lang:
        prompts = [p for p in prompts if p["lang"] == args.lang]
    if not prompts:
        log("No prompts selected."); return 1

    RAW.mkdir(parents=True, exist_ok=True)
    out_path = Path(args.out) if args.out else RAW / (
        "answers_dryrun.jsonl" if args.dry_run else "answers.jsonl")

    # --- providers
    if args.dry_run:
        lookup = {p["text"]: p["brands"] for p in prompts}
        providers = [DryRunProvider(lookup)]
    else:
        candidates = {"openai": OpenAIProvider,
                      "perplexity": PerplexityProvider,
                      "gemini": GeminiProvider}
        providers = []
        for name in args.models:
            if name not in candidates:
                log(f"Unknown model '{name}', skipping."); continue
            p = candidates[name]()
            if not p.available():
                log(f"  ! {name}: no API key found, skipping "
                    f"(set {name.upper()}_API_KEY in .env)")
                continue
            providers.append(p)
        if not providers:
            log("\nNo providers available. Copy .env.example to .env and add "
                "at least one key.\nOr try:  python src/collect.py --dry-run --runs 5")
            return 1

    arms = [("default", None)]
    if args.control:
        arms.append(("control", 0.0))

    seen = load_existing(out_path)

    tasks = []
    for p in prompts:
        for prov in providers:
            for arm_name, temp in arms:
                for run in range(args.runs):
                    if (p["id"], prov.name, arm_name, run) in seen:
                        continue
                    tasks.append((p, prov, arm_name, temp, run))

    total_possible = len(prompts) * len(providers) * len(arms) * args.runs
    log(f"\nPrompts: {len(prompts)} | Providers: "
        f"{', '.join(p.name for p in providers)} | Arms: {len(arms)} | "
        f"Runs: {args.runs}")
    log(f"Total cells: {total_possible} | Already done: "
        f"{total_possible - len(tasks)} | To fetch: {len(tasks)}")
    if not tasks:
        log("\nNothing to do -- collection already complete.")
        log(f"Next:  python src/analyze.py --input {out_path}")
        return 0
    log("")

    write_lock = threading.Lock()
    done = {"n": 0, "err": 0}

    def worker(task):
        p, prov, arm_name, temp, run = task
        (text, cites), err = call_with_retry(prov, p["text"], temp)
        rec = Answer(
            prompt_id=p["id"], lang=p["lang"], model=prov.model,
            provider=prov.name, arm=arm_name, run=run, prompt=p["text"],
            text=text or "", citations=cites or [],
            ts=datetime.now(timezone.utc).isoformat(),
            error=None if err is None else f"{type(err).__name__}: {err}",
        )
        with write_lock:
            with out_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(asdict(rec), ensure_ascii=False) + "\n")
            done["n"] += 1
            if err:
                done["err"] += 1
            if done["n"] % 25 == 0 or done["n"] == len(tasks):
                log(f"  {done['n']}/{len(tasks)} done "
                    f"({done['err']} errors)")
        return rec

    t0 = time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(worker, t) for t in tasks]
        for _ in as_completed(futs):
            pass

    dt = time.time() - t0
    log(f"\nCollected {done['n']} answers in {dt/60:.1f} min "
        f"({done['err']} errors -- re-run this command to retry them)")
    log(f"Raw data: {out_path}")
    log(f"\nNext:  python src/analyze.py --input {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
