#!/usr/bin/env python3
"""
analyze.py -- turn raw answers into the numbers that go in the email.

Produces:
  out/summary.md          headline findings, written for a human
  out/per_prompt.csv      per prompt/provider instability metrics
  out/brand_rates.csv     mention rate + Wilson CI + required-n per brand
  out/fig_convergence.png how the score settles as samples accumulate
  out/fig_instability.png top-1 volatility by prompt
  out/fig_lang.png        EN vs DE brand-set divergence (if German data exists)

Method notes:

* Brand detection is deterministic case-insensitive matching with custom
  boundaries (so "Monday.com", "Copy.ai" and "Fly.io" match correctly). No LLM
  extraction -- using a stochastic extractor in a study about stochasticity
  would contaminate the result.

* "Position" = order of first mention in the answer text. That is the same
  proxy the commercial tools use.

* Wilson score interval, not normal approximation -- at n=30 with rates near
  0 or 1 the normal approximation is badly wrong.

Usage:
    python src/analyze.py --input data/raw/answers.jsonl
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "out"
CONFIG = ROOT / "config" / "prompts.yaml"

Z = 1.96          # 95%
MARGIN = 0.05     # +/-5 percentage points


# --------------------------------------------------------------------------- #
# Stats
# --------------------------------------------------------------------------- #
def wilson(k: int, n: int, z: float = Z) -> tuple[float, float, float]:
    """Return (point estimate, low, high)."""
    if n == 0:
        return 0.0, 0.0, 0.0
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return p, max(0.0, centre - half), min(1.0, centre + half)


def required_n(p: float, margin: float = MARGIN, z: float = Z) -> int:
    """Samples needed to estimate a proportion to +/-margin at 95% confidence."""
    p = min(max(p, 0.0), 1.0)
    if p in (0.0, 1.0):
        p = 0.5           # worst case; a rate of exactly 0/1 at small n is unproven
    return math.ceil(z * z * p * (1 - p) / (margin * margin))


def jaccard(a: set, b: set) -> float:
    if not a and not b:
        return 1.0
    u = a | b
    return len(a & b) / len(u) if u else 1.0


# --------------------------------------------------------------------------- #
# Brand extraction
# --------------------------------------------------------------------------- #
def build_matchers(prompt_cfg: dict) -> dict:
    """canonical brand -> compiled regex matching it or any alias."""
    aliases = prompt_cfg.get("aliases") or {}
    out = {}
    for brand in prompt_cfg["brands"]:
        variants = [brand] + list(aliases.get(brand, []))
        # longest first so "HubSpot Service Hub" wins over "HubSpot"
        variants.sort(key=len, reverse=True)
        pat = "|".join(re.escape(v) for v in variants)
        out[brand] = re.compile(rf"(?<![A-Za-z0-9]){pat}(?![A-Za-z0-9])",
                                re.IGNORECASE)
    return out


def extract(text: str, matchers: dict) -> list[str]:
    """Brands present, ordered by first mention.

    Longest-match wins across brands: if "Looker Studio" matches at a span,
    the shorter "Looker" match inside it is suppressed, so the two products
    are not both credited for one mention. Same for "Piwik" / "Piwik PRO".
    """
    spans = []          # (start, end, brand)
    for brand, rx in matchers.items():
        for m in rx.finditer(text):
            spans.append((m.start(), m.end(), brand))

    keep = []
    for s, e, b in spans:
        contained = any(
            (s2 <= s and e2 >= e) and (e2 - s2) > (e - s)
            for s2, e2, b2 in spans if b2 != b
        )
        if not contained:
            keep.append((s, e, b))

    first: dict[str, int] = {}
    for s, _, b in keep:
        if b not in first or s < first[b]:
            first[b] = s
    return [b for b, _ in sorted(first.items(), key=lambda kv: kv[1])]


AMBIGUOUS = {
    # brand names that are also ordinary words -- expect false positives
    "writer", "close", "front", "motion", "counter", "plain", "loops",
    "height", "shortcut", "wave", "harvest", "notion", "craft", "mem",
    "hive", "bear", "reflect", "count", "mode", "board", "lex", "pop",
    "around", "butter", "gather", "porter", "sketch", "principle", "marvel",
}


def validate_config(pcfg: dict) -> list[str]:
    """Catch candidate-list problems that would silently skew the results.

    Two failure modes matter:
      1. One brand's pattern also matches another brand's name (e.g. an alias
         "Piwik" matching inside "Piwik PRO"). Both would be counted.
      2. A brand name that is an ordinary English/German word, which will
         match in normal prose.
    """
    warnings = []
    for pid, cfgp in pcfg.items():
        matchers = build_matchers(cfgp)
        aliases = cfgp.get("aliases") or {}
        # 1. cross-brand collisions
        for brand, rx in matchers.items():
            for other in cfgp["brands"]:
                if other == brand:
                    continue
                names = [other] + list(aliases.get(other, []))
                for name in names:
                    m = rx.search(name)
                    if m and m.group(0).lower() != name.lower():
                        warnings.append(
                            f"[{pid}] '{brand}' is a substring of '{name}' "
                            f"(brand '{other}') -- auto-resolved by "
                            f"longest-match suppression; verify it's correct")
                        break
        # 2. ambiguous common words
        for brand in cfgp["brands"]:
            if brand.lower() in AMBIGUOUS:
                warnings.append(
                    f"[{pid}] '{brand}' is also a common word -- its mention "
                    f"rate is an upper bound")
    return sorted(set(warnings))


# --------------------------------------------------------------------------- #
# Load
# --------------------------------------------------------------------------- #
def load(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                d = json.loads(line)
            except json.JSONDecodeError:
                continue
            if d.get("error") or not d.get("text"):
                continue
            rows.append(d)
    return rows


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=str(ROOT / "data/raw/answers.jsonl"))
    ap.add_argument("--arm", default="default",
                    help="which arm to analyse (default|control)")
    ap.add_argument("--no-charts", action="store_true")
    args = ap.parse_args()

    path = Path(args.input)
    if not path.exists():
        print(f"No data at {path}\nRun collect.py first "
              f"(or: python src/collect.py --dry-run --runs 30)")
        return 1

    cfg = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    pcfg = {p["id"]: p for p in cfg["prompts"]}
    lang_pairs = cfg.get("language_pairs") or {}

    rows = [r for r in load(path) if r.get("arm", "default") == args.arm]
    if not rows:
        print(f"No usable rows for arm '{args.arm}'.")
        return 1

    OUT.mkdir(parents=True, exist_ok=True)

    # --- config sanity check (warn, never fail)
    warns = validate_config(pcfg)
    if warns:
        print(f"\nConfig warnings ({len(warns)}) -- see config/prompts.yaml:")
        for w in warns[:15]:
            print(f"  ! {w}")
        if len(warns) > 15:
            print(f"  ... and {len(warns)-15} more")
        print()

    # --- language-pair symmetry check
    for en_id, de_id in lang_pairs.items():
        if en_id in pcfg and de_id in pcfg:
            a, b = set(pcfg[en_id]["brands"]), set(pcfg[de_id]["brands"])
            if a != b:
                print(f"  ! ASYMMETRIC PAIR {en_id}/{de_id}: candidate lists "
                      f"differ ({len(a^b)} brands). The EN/DE divergence "
                      f"result will be partly an artifact of the config.\n")

    # ---------------------------------------------------- group + extract
    # (prompt_id, provider) -> list of brand-orders, one per run
    groups: dict[tuple, list[list[str]]] = defaultdict(list)
    for r in rows:
        cfgp = pcfg.get(r["prompt_id"])
        if not cfgp:
            continue
        brands = extract(r["text"], build_matchers(cfgp))
        groups[(r["prompt_id"], r["provider"])].append(brands)

    per_prompt = []
    brand_rows = []
    convergence_data = {}

    for (pid, prov), runs in sorted(groups.items()):
        n = len(runs)
        if n < 2:
            continue

        # --- top-1 instability
        tops = [r[0] for r in runs if r]
        top_counter = Counter(tops)
        modal, modal_ct = (top_counter.most_common(1)[0]
                           if top_counter else (None, 0))
        instability = 1 - (modal_ct / len(tops)) if tops else float("nan")
        distinct_tops = len(top_counter)

        # --- set stability (mean pairwise Jaccard)
        sets = [set(r) for r in runs]
        pairs = list(combinations(range(n), 2))
        if len(pairs) > 4000:                       # cap cost on big n
            step = len(pairs) // 4000 + 1
            pairs = pairs[::step]
        mean_j = (sum(jaccard(sets[i], sets[j]) for i, j in pairs) / len(pairs)
                  if pairs else 1.0)

        # --- per-brand mention rates
        all_brands = sorted({b for s in sets for b in s})
        worst_required = 0
        widest_ci = 0.0
        for b in all_brands:
            k = sum(1 for s in sets if b in s)
            p, lo, hi = wilson(k, n)
            need = required_n(p)
            worst_required = max(worst_required, need)
            widest_ci = max(widest_ci, hi - lo)
            brand_rows.append({
                "prompt_id": pid, "provider": prov, "brand": b,
                "hits": k, "n": n, "rate": round(p, 4),
                "ci_low": round(lo, 4), "ci_high": round(hi, 4),
                "ci_width": round(hi - lo, 4),
                "n_needed_for_5pct": need,
            })

        per_prompt.append({
            "prompt_id": pid, "provider": prov, "lang": pcfg[pid]["lang"],
            "n": n,
            "top1_instability": round(instability, 4),
            "distinct_top1_brands": distinct_tops,
            "mean_jaccard": round(mean_j, 4),
            "brands_seen": len(all_brands),
            "widest_ci_width": round(widest_ci, 4),
            "max_n_needed_for_5pct": worst_required,
        })

        # --- convergence: running mention rate of the modal top brand
        if modal:
            running, hits = [], 0
            for i, s in enumerate(sets, start=1):
                hits += 1 if modal in s else 0
                running.append(hits / i)
            convergence_data[(pid, prov)] = (modal, running)

    if not per_prompt:
        print("Nothing to analyse -- no prompt/provider group had >= 2 runs.")
        return 1

    # ---------------------------------------------------- language divergence
    lang_rows = []
    for en_id, de_id in lang_pairs.items():
        for prov in {p["provider"] for p in per_prompt}:
            en = groups.get((en_id, prov))
            de = groups.get((de_id, prov))
            if not en or not de:
                continue
            en_set = {b for r in en for b in r}
            de_set = {b for r in de for b in r}
            # rank by mention rate within each language
            def rates(runs_):
                c = Counter(b for r in runs_ for b in set(r))
                return {b: c[b] / len(runs_) for b in c}
            en_rates, de_rates = rates(en), rates(de)
            en_top = sorted(en_rates, key=en_rates.get, reverse=True)[:5]
            de_top = sorted(de_rates, key=de_rates.get, reverse=True)[:5]
            lang_rows.append({
                "pair": f"{en_id} / {de_id}", "provider": prov,
                "jaccard_all": round(jaccard(en_set, de_set), 4),
                "jaccard_top5": round(jaccard(set(en_top), set(de_top)), 4),
                "en_only": sorted(en_set - de_set),
                "de_only": sorted(de_set - en_set),
                "en_top5": en_top, "de_top5": de_top,
            })

    # ---------------------------------------------------- headline numbers
    vals = [p["top1_instability"] for p in per_prompt
            if not math.isnan(p["top1_instability"])]
    mean_instab = sum(vals) / len(vals) if vals else 0.0
    pct_prompts_unstable = (sum(1 for v in vals if v > 0) / len(vals) * 100
                            if vals else 0.0)
    mean_jac = sum(p["mean_jaccard"] for p in per_prompt) / len(per_prompt)
    max_need = max(p["max_n_needed_for_5pct"] for p in per_prompt)
    med_ci = sorted(p["widest_ci_width"] for p in per_prompt)[len(per_prompt) // 2]
    n_used = per_prompt[0]["n"]

    # ---------------------------------------------------- write CSVs
    def write_csv(rows_, fname, cols):
        import csv
        with (OUT / fname).open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
            w.writeheader()
            w.writerows(rows_)

    write_csv(per_prompt, "per_prompt.csv", list(per_prompt[0].keys()))
    write_csv(brand_rows, "brand_rates.csv", list(brand_rows[0].keys()))

    # ---------------------------------------------------- charts
    if not args.no_charts:
        try:
            make_charts(per_prompt, convergence_data, lang_rows)
        except Exception as e:                       # noqa: BLE001
            print(f"(charts skipped: {e})")

    # ---------------------------------------------------- summary.md
    lines = []
    A = lines.append
    A("# GEO Variance Study — Results\n")
    A(f"Arm: `{args.arm}` · {len(per_prompt)} prompt×provider groups · "
      f"{n_used} runs each · {len(rows)} answers analysed\n")

    A("## Headline numbers\n")
    A(f"- **The #1 recommended brand was not stable in "
      f"{pct_prompts_unstable:.0f}% of prompt/model pairs.**")
    A(f"- Mean top-1 instability: **{mean_instab*100:.1f}%** of runs disagreed "
      f"with the modal winner.")
    A(f"- Mean brand-set overlap between two runs (Jaccard): "
      f"**{mean_jac:.2f}** — 1.00 would mean perfectly repeatable.")
    A(f"- Median widest 95% CI on a single brand's mention rate at n={n_used}: "
      f"**±{med_ci/2*100:.1f} pp**.")
    A(f"- To pin a mention rate to ±5 pp at 95% confidence you need up to "
      f"**{max_need} samples**. A daily-sampling tool collects "
      f"**{max_need/365:.1f} years'** worth to get there.\n")

    A("## Reading of this\n")
    A("A visibility score built on one sample per day is not measuring the "
      "model — it is measuring the sampling noise. The error bar is wider "
      "than most of the month-over-month movements such tools report.\n")

    A("## Least stable prompts\n")
    A("| Prompt | Provider | Top-1 instability | Distinct winners | Mean Jaccard |")
    A("|---|---|---|---|---|")
    for p in sorted(per_prompt, key=lambda x: -x["top1_instability"])[:10]:
        A(f"| {p['prompt_id']} | {p['provider']} | "
          f"{p['top1_instability']*100:.0f}% | {p['distinct_top1_brands']} | "
          f"{p['mean_jaccard']:.2f} |")
    A("")

    A("## Most stable prompts\n")
    A("| Prompt | Provider | Top-1 instability | Mean Jaccard |")
    A("|---|---|---|---|")
    for p in sorted(per_prompt, key=lambda x: x["top1_instability"])[:5]:
        A(f"| {p['prompt_id']} | {p['provider']} | "
          f"{p['top1_instability']*100:.0f}% | {p['mean_jaccard']:.2f} |")
    A("")

    if lang_rows:
        mean_top5 = sum(r["jaccard_top5"] for r in lang_rows) / len(lang_rows)
        A("## English vs German — the finding that matters commercially\n")
        A(f"- Mean top-5 brand-set overlap between the English and German "
          f"phrasing of the same question: **{mean_top5:.2f}**.")
        A(f"- In other words, roughly **{(1-mean_top5)*100:.0f}%** of the "
          f"top-5 competitive set changes with the language of the question.\n")
        A("| Prompt pair | Provider | Top-5 overlap | Only in EN | Only in DE |")
        A("|---|---|---|---|---|")
        for r in sorted(lang_rows, key=lambda x: x["jaccard_top5"]):
            A(f"| {r['pair']} | {r['provider']} | {r['jaccard_top5']:.2f} | "
              f"{', '.join(r['en_only'][:4]) or '—'} | "
              f"{', '.join(r['de_only'][:4]) or '—'} |")
        A("")
        A("> A visibility score computed on English prompts does not describe "
          "a brand's position in the German market. For a tool selling to "
          "European customers this is a product gap, not a rounding error.\n")

    A("## Method\n")
    A(f"- {len({p['prompt_id'] for p in per_prompt})} conversational prompts, "
      f"{n_used} independent runs each, per model.")
    A("- Provider default sampling settings; no system prompt. We are "
      "measuring what a user actually sees.")
    A("- Brand detection: deterministic case-insensitive matching against a "
      "fixed candidate list with alias handling. No LLM extraction — a "
      "stochastic extractor would contaminate a study about stochasticity.")
    A("- Position proxy: order of first mention in the answer.")
    A("- Wilson score intervals (not normal approximation, which misbehaves "
      "near 0 and 1 at small n).")
    A("- Raw answers are in `data/raw/` so every number here is reproducible.\n")

    A("## Limitations\n")
    A("- Model versions move underneath us; these numbers describe the "
      "snapshot in the raw data timestamps.")
    A("- Brand lists are hand-curated; a brand not on the list is invisible.")
    A("- API sampling may differ from the consumer web UI, which is what "
      "commercial GEO tools scrape.")
    A("- Single geography, no personalisation or account history.\n")

    (OUT / "summary.md").write_text("\n".join(lines), encoding="utf-8")

    # ---------------------------------------------------- console
    print("\n" + "=" * 62)
    print("  HEADLINE NUMBERS  (paste these into the email)")
    print("=" * 62)
    print(f"  Prompt/model pairs with an unstable #1 : {pct_prompts_unstable:.0f}%")
    print(f"  Mean top-1 instability                 : {mean_instab*100:.1f}%")
    print(f"  Mean run-to-run brand overlap (Jaccard): {mean_jac:.2f}")
    print(f"  Median widest CI at n={n_used:<3}             : +/-{med_ci/2*100:.1f} pp")
    print(f"  Samples needed for +/-5pp              : up to {max_need}")
    if lang_rows:
        mt5 = sum(r['jaccard_top5'] for r in lang_rows) / len(lang_rows)
        print(f"  EN/DE top-5 overlap                    : {mt5:.2f} "
              f"({(1-mt5)*100:.0f}% of the set changes)")
    print("=" * 62)
    print(f"\n  Full writeup : {OUT/'summary.md'}")
    print(f"  Tables       : {OUT/'per_prompt.csv'}, {OUT/'brand_rates.csv'}")
    print(f"  Charts       : {OUT}/fig_*.png\n")
    return 0


# --------------------------------------------------------------------------- #
def make_charts(per_prompt, convergence, lang_rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"figure.dpi": 130, "font.size": 9,
                         "axes.spines.top": False, "axes.spines.right": False})

    # --- convergence
    if convergence:
        fig, ax = plt.subplots(figsize=(7.5, 4.2))
        for (pid, prov), (brand, series) in list(convergence.items())[:12]:
            ax.plot(range(1, len(series) + 1), [v * 100 for v in series],
                    alpha=0.75, lw=1.3, label=f"{pid}·{prov}")
        ax.set_xlabel("samples collected")
        ax.set_ylabel("running mention rate of leading brand (%)")
        ax.set_title("A score only settles after many samples\n"
                     "(each line = one prompt on one model)", loc="left")
        ax.axvline(1, color="crimson", ls="--", lw=1)
        ax.text(1.4, 5, "what a daily-sampling\ntool sees", color="crimson",
                fontsize=8, va="bottom")
        ax.set_ylim(0, 105)
        ax.grid(alpha=0.25)
        if len(convergence) <= 8:
            ax.legend(fontsize=6.5, ncol=2, frameon=False)
        fig.tight_layout()
        fig.savefig(OUT / "fig_convergence.png", bbox_inches="tight")
        plt.close(fig)

    # --- instability
    top = sorted(per_prompt, key=lambda x: -x["top1_instability"])[:15]
    if top:
        fig, ax = plt.subplots(figsize=(7.5, max(3.2, 0.32 * len(top))))
        labels = [f"{p['prompt_id']}·{p['provider']}" for p in top][::-1]
        vals = [p["top1_instability"] * 100 for p in top][::-1]
        ax.barh(labels, vals, color="#1F3A5F")
        ax.set_xlabel("% of runs that disagreed with the modal #1 brand")
        ax.set_title("How often the top recommendation flips", loc="left")
        ax.grid(axis="x", alpha=0.25)
        fig.tight_layout()
        fig.savefig(OUT / "fig_instability.png", bbox_inches="tight")
        plt.close(fig)

    # --- language
    if lang_rows:
        fig, ax = plt.subplots(figsize=(7.5, max(3.0, 0.42 * len(lang_rows))))
        labels = [f"{r['pair'].split(' / ')[0]}·{r['provider']}"
                  for r in lang_rows][::-1]
        vals = [r["jaccard_top5"] * 100 for r in lang_rows][::-1]
        ax.barh(labels, vals, color="#B8860B")
        ax.axvline(100, color="grey", ls="--", lw=1)
        ax.set_xlim(0, 105)
        ax.set_xlabel("top-5 brand overlap between EN and DE phrasing (%)")
        ax.set_title("The same question in German returns a different\n"
                     "competitive set", loc="left")
        ax.grid(axis="x", alpha=0.25)
        fig.tight_layout()
        fig.savefig(OUT / "fig_lang.png", bbox_inches="tight")
        plt.close(fig)


if __name__ == "__main__":
    sys.exit(main())
