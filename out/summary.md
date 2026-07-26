# GEO Variance Study — Results

Arm: `default` · 20 prompt×provider groups · 30 runs each · 600 answers analysed

## Headline numbers

- **The #1 recommended brand was not stable in 100% of prompt/model pairs.**
- Mean top-1 instability: **81.8%** of runs disagreed with the modal winner.
- Mean brand-set overlap between two runs (Jaccard): **0.15** — 1.00 would mean perfectly repeatable.
- Median widest 95% CI on a single brand's mention rate at n=30: **±16.8 pp**.
- To pin a mention rate to ±5 pp at 95% confidence you need up to **385 samples**. A daily-sampling tool collects **1.1 years'** worth to get there.

## Reading of this

A visibility score built on one sample per day is not measuring the model — it is measuring the sampling noise. The error bar is wider than most of the month-over-month movements such tools report.

## Least stable prompts

| Prompt | Provider | Top-1 instability | Distinct winners | Mean Jaccard |
|---|---|---|---|---|
| note_taking | dryrun | 90% | 19 | 0.13 |
| accounting_freelance | dryrun | 87% | 16 | 0.10 |
| crm_agency_de | dryrun | 87% | 21 | 0.11 |
| email_marketing | dryrun | 87% | 16 | 0.12 |
| hr_smb | dryrun | 87% | 18 | 0.14 |
| password_manager_team | dryrun | 87% | 14 | 0.19 |
| pm_startup | dryrun | 87% | 20 | 0.12 |
| bi_dashboard | dryrun | 83% | 16 | 0.18 |
| ecommerce_platform | dryrun | 83% | 18 | 0.17 |
| helpdesk_saas_de | dryrun | 83% | 18 | 0.14 |

## Most stable prompts

| Prompt | Provider | Top-1 instability | Mean Jaccard |
|---|---|---|---|
| crm_agency | dryrun | 73% | 0.11 |
| design_tool | dryrun | 73% | 0.20 |
| pm_startup_de | dryrun | 73% | 0.12 |
| email_marketing_de | dryrun | 77% | 0.14 |
| accounting_freelance_de | dryrun | 80% | 0.12 |

## English vs German — the finding that matters commercially

- Mean top-5 brand-set overlap between the English and German phrasing of the same question: **0.39**.
- In other words, roughly **61%** of the top-5 competitive set changes with the language of the question.

| Prompt pair | Provider | Top-5 overlap | Only in EN | Only in DE |
|---|---|---|---|---|
| accounting_freelance / accounting_freelance_de | dryrun | 0.25 | Agenda, Candis, MonKey Office | — |
| crm_agency / crm_agency_de | dryrun | 0.43 | 1CRM, Airtable, SugarCRM | Odoo, snapADDY |
| pm_startup / pm_startup_de | dryrun | 0.43 | Plane | Podio, Teamwork |
| helpdesk_saas / helpdesk_saas_de | dryrun | 0.43 | Gladly | Missive |
| email_marketing / email_marketing_de | dryrun | 0.43 | Maileon | Attentive, CleverElements, Sendlane |

> A visibility score computed on English prompts does not describe a brand's position in the German market. For a tool selling to European customers this is a product gap, not a rounding error.

## Method

- 20 conversational prompts, 30 independent runs each, per model.
- Provider default sampling settings; no system prompt. We are measuring what a user actually sees.
- Brand detection: deterministic case-insensitive matching against a fixed candidate list with alias handling. No LLM extraction — a stochastic extractor would contaminate a study about stochasticity.
- Position proxy: order of first mention in the answer.
- Wilson score intervals (not normal approximation, which misbehaves near 0 and 1 at small n).
- Raw answers are in `data/raw/` so every number here is reproducible.

## Limitations

- Model versions move underneath us; these numbers describe the snapshot in the raw data timestamps.
- Brand lists are hand-curated; a brand not on the list is invisible.
- API sampling may differ from the consumer web UI, which is what commercial GEO tools scrape.
- Single geography, no personalisation or account history.
