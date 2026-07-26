# How many samples does an AI visibility score need before it means anything?

A measurement-reliability study of brand recommendations in generative search.

AI-visibility tools (Peec AI, Profound, Semrush's AI toolkit, and others) sell a
number: how visible your brand is inside ChatGPT, Perplexity and Gemini answers.
Customers move budget based on that number.

But LLM answers are non-deterministic. Ask the same question twice and you can
get a different set of brands in a different order. Most tools sample **once per
day**.

**So how much of a visibility score is signal, and how much is sampling noise?**

Nobody has published error bars on this. This repo measures it.

---

## What it does

1. Runs 15 conversational commercial prompts (*"What's the best CRM for a
   marketing agency under 50 people?"*) **30 times each** against ChatGPT,
   Perplexity and Gemini.
2. Extracts which brands were mentioned and in what order.
3. Computes how unstable the result is, and how many samples you'd actually need
   for a stable score.
4. Repeats five prompts **in German** and measures how much the recommended
   brand set changes with the language of the question.

---

## Quick start

```bash
pip install -r requirements.txt

# 1. Try it with no API keys and no cost -- synthetic data, full pipeline
python src/collect.py --dry-run --runs 30
python src/analyze.py --input data/raw/answers_dryrun.jsonl

# 2. For real: add your keys
cp .env.example .env      # then edit it

python src/collect.py --runs 30
python src/analyze.py
```

You do **not** need all three API keys. Any provider without a key is skipped.

### Cost and time

1,350 calls (15 prompts × 30 runs × 3 models). On mid-tier models this is
roughly **$3–8** and **20–40 minutes** at the default concurrency.

Start smaller to sanity-check your setup:

```bash
python src/collect.py --runs 5 --only crm_agency pm_startup
```

---

## Outputs

| File | What's in it |
|---|---|
| `out/summary.md` | The writeup — headline numbers, tables, method, limitations |
| `out/per_prompt.csv` | Instability metrics per prompt × provider |
| `out/brand_rates.csv` | Mention rate, Wilson CI, required-n per brand |
| `out/fig_convergence.png` | How a score settles as samples accumulate |
| `out/fig_instability.png` | How often the #1 recommendation flips |
| `out/fig_lang.png` | EN vs DE brand-set divergence |

`analyze.py` also prints the headline numbers to the terminal.

---

## Metrics, and why these ones

**Top-1 instability** — the share of runs whose first-mentioned brand differs
from the modal winner. This is the number a brand manager cares about: *"am I
actually #1, or was I #1 on the day you looked?"*

**Mean pairwise Jaccard** — average overlap of the brand *set* between any two
runs. 1.00 means perfectly repeatable. This captures churn that top-1 misses.

**Wilson score interval** on each brand's mention rate. Not the normal
approximation — at n=30 with rates near 0 or 1 the normal approximation gives
intervals that run past 0% or above 100%.

**Required n** — samples needed to estimate a mention rate to ±5 pp at 95%
confidence, from the binomial. For a rate near 50% this is ~385. A tool
sampling once per day reaches that after **more than a year**.

**Convergence** — the running mention rate plotted against sample count, which
shows where the estimate actually stabilises.

---

## Method notes

These are deliberate choices, and they're the part a reviewer will poke at.

- **Default sampling settings, no `temperature=0`.** The goal is to measure the
  variance a real user and a real scraping tool actually see. An optional
  `--control` arm pins temperature to 0 where supported, to show that even
  "deterministic" settings drift.
- **No system prompt.** Anything added changes the distribution being measured.
- **Deterministic brand extraction.** Case-insensitive matching against a
  curated candidate list, with alias handling and custom word boundaries so
  `Monday.com`, `Copy.ai` and `Fly.io` match correctly. *Using an LLM to extract
  brands would inject the very non-determinism the study measures.*
- **Position = order of first mention**, the same proxy the commercial tools use.
- **Resumable collection.** Every answer is appended to JSONL immediately;
  re-running skips completed cells and retries only failures.
- **Raw answers are committed**, so every number is reproducible.

---

## Limitations

- Model versions change underneath the study. Results describe the snapshot in
  the raw-data timestamps, nothing more.
- Brand lists are hand-curated. A brand missing from `config/prompts.yaml` is
  invisible to the analysis.
- API sampling may differ from the consumer web UI, which is what commercial GEO
  tools scrape. This measures the API.
- Single geography, no personalisation, no account history.
- 15 prompts is a small sample of commercial intent space.

---

## Adding your own prompts

Edit `config/prompts.yaml`:

```yaml
- id: my_prompt
  lang: en
  text: "Which X should a Y use?"
  brands: [BrandA, BrandB, BrandC]
  aliases:
    BrandA: [Brand A, BrandA Inc]
```

Include every plausible answer in `brands` — anything not listed won't be
counted. To add a language pair for the EN/DE analysis, add both prompt ids to
`language_pairs` at the top of the file.

---

## Licence

MIT. Raw data included for reproducibility.
