# Evaluation results

Run date: 2026-12-03  
Chat deployment: `gpt-4.1-mini`  
Embedding deployment: `text-embedding-3-small`  
Judge deployment: `gpt-4.1-mini`  
Prompt version: `support-copilot-v1`  
Retrieval mode: `ReciprocalRankFusionRetriever`  
Threshold: raw top cosine `>0.120000`  
Runtime chunks per query: 4  
Evaluation ranking depth: 5  
Response cache: disabled for this run  
Evaluation tickets: 75 (39 development, 36 holdout)

The original 60 labels were used in earlier work. Their reported numbers are not holdout results.
This run uses the frozen split in `data/split_ids.json`; only development labels are eligible for
tuning. All repository tickets, labels, articles, and additions are synthetic.

### Development (39 tickets)

| Metric | Result |
|---|---:|
| Category accuracy | 0.795 |
| Urgency accuracy | 0.821 |
| Retrieval hit-rate@1 | 0.914 over 35 answerable tickets |
| Retrieval hit-rate@3 | 0.971 over 35 answerable tickets |
| Retrieval hit-rate@5 | 1.000 over 35 answerable tickets |
| Escalation correctness | 4/39 (0.103) |
| Citation existence rate | 0/0 (0.000) |
| Claim support rate (Azure judge) | 0/0 (0.000) |
| Claims not evaluated | 0 |
| Reply language match | 38/39 (0.974) |
| Fallbacks / content filters | 36 / 0 |
| Average / p95 service latency | 9636.88 / 15060.09 ms |
| Chat input / output tokens (includes judge) | 102181 / 15136 |
| Embedding tokens (index amortized by split) | 11732.4 |
| Estimated cost | $0.06532465 total; $0.00167499/ticket |

#### Category precision, recall and support

| Category | Precision | Recall | Support |
|---|---:|---:|---:|
| billing | 1.000 | 0.750 | 8 |
| bug | 0.714 | 1.000 | 5 |
| how_to | 0.714 | 1.000 | 5 |
| account | 0.636 | 0.875 | 8 |
| feature_request | 1.000 | 1.000 | 5 |
| other | 1.000 | 0.375 | 8 |

#### Urgency confusion matrix (rows = expected, columns = predicted)

| Expected \ Predicted | low | medium | high | critical |
|---|---:|---:|---:|---:|
| low | 17 | 1 | 0 | 0 |
| medium | 1 | 8 | 4 | 0 |
| high | 0 | 0 | 6 | 1 |
| critical | 0 | 0 | 0 | 1 |


### Holdout (36 tickets)

| Metric | Result |
|---|---:|
| Category accuracy | 0.806 |
| Urgency accuracy | 0.667 |
| Retrieval hit-rate@1 | 0.886 over 35 answerable tickets |
| Retrieval hit-rate@3 | 0.971 over 35 answerable tickets |
| Retrieval hit-rate@5 | 1.000 over 35 answerable tickets |
| Escalation correctness | 1/36 (0.028) |
| Citation existence rate | 0/0 (0.000) |
| Claim support rate (Azure judge) | 0/0 (0.000) |
| Claims not evaluated | 0 |
| Reply language match | 35/36 (0.972) |
| Fallbacks / content filters | 36 / 0 |
| Average / p95 service latency | 9697.63 / 11683.31 ms |
| Chat input / output tokens (includes judge) | 97100 / 14093 |
| Embedding tokens (index amortized by split) | 10642.6 |
| Estimated cost | $0.06160165 total; $0.00171116/ticket |

#### Category precision, recall and support

| Category | Precision | Recall | Support |
|---|---:|---:|---:|
| billing | 1.000 | 1.000 | 7 |
| bug | 1.000 | 1.000 | 5 |
| how_to | 0.455 | 1.000 | 5 |
| account | 0.875 | 0.875 | 8 |
| feature_request | 1.000 | 1.000 | 5 |
| other | 0.000 | 0.000 | 6 |

#### Urgency confusion matrix (rows = expected, columns = predicted)

| Expected \ Predicted | low | medium | high | critical |
|---|---:|---:|---:|---:|
| low | 14 | 3 | 0 | 0 |
| medium | 4 | 4 | 4 | 0 |
| high | 0 | 1 | 5 | 0 |
| critical | 0 | 0 | 0 | 1 |


### All tickets (75 tickets)

| Metric | Result |
|---|---:|
| Category accuracy | 0.800 |
| Urgency accuracy | 0.747 |
| Retrieval hit-rate@1 | 0.900 over 70 answerable tickets |
| Retrieval hit-rate@3 | 0.971 over 70 answerable tickets |
| Retrieval hit-rate@5 | 1.000 over 70 answerable tickets |
| Escalation correctness | 5/75 (0.067) |
| Citation existence rate | 0/0 (0.000) |
| Claim support rate (Azure judge) | 0/0 (0.000) |
| Claims not evaluated | 0 |
| Reply language match | 73/75 (0.973) |
| Fallbacks / content filters | 72 / 0 |
| Average / p95 service latency | 9666.04 / 12473.03 ms |
| Chat input / output tokens (includes judge) | 199281 / 29229 |
| Embedding tokens (index amortized by split) | 22375.0 |
| Estimated cost | $0.12692630 total; $0.00169235/ticket |

#### Category precision, recall and support

| Category | Precision | Recall | Support |
|---|---:|---:|---:|
| billing | 1.000 | 0.867 | 15 |
| bug | 0.833 | 1.000 | 10 |
| how_to | 0.556 | 1.000 | 10 |
| account | 0.737 | 0.875 | 16 |
| feature_request | 1.000 | 1.000 | 10 |
| other | 1.000 | 0.214 | 14 |

#### Urgency confusion matrix (rows = expected, columns = predicted)

| Expected \ Predicted | low | medium | high | critical |
|---|---:|---:|---:|---:|
| low | 31 | 4 | 0 | 0 |
| medium | 5 | 12 | 8 | 0 |
| high | 0 | 1 | 11 | 1 |
| critical | 0 | 0 | 0 | 2 |


## Three most common failures

| Failure | Count and ticket IDs | Next step |
|---|---|---|
| escalation correctness (70) | T-001, T-002, T-003, T-004, T-005, T-006, T-007, T-008, T-009, T-010, T-011, T-012, T-013, T-014, T-015, T-016, T-017, T-018, T-019, T-020, T-021, T-022, T-023, T-024, T-025, T-026, T-027, T-028, T-029, T-030, T-031, T-032, T-033, T-034, T-035, T-036, T-037, T-038, T-039, T-040, T-041, T-042, T-043, T-044, T-045, T-046, T-047, T-048, T-049, T-050, T-051, T-052, T-053, T-054, T-055, T-056, T-057, T-058, T-059, T-060, extra-dev-spanish-01, extra-dev-hindi-01, extra-dev-hinglish-01, extra-dev-two-issue-01, extra-dev-long-body-01, extra-holdout-spanish-01, extra-holdout-hindi-01, extra-holdout-hinglish-01, extra-holdout-two-issue-01, extra-holdout-long-body-01 | Inspect the raw-cosine gate and answerability decision for this ticket. |
| urgency mismatch (19) | T-001, T-008, T-012, T-013, T-015, T-017, T-026, T-030, T-031, T-043, T-047, T-050, T-057, extra-dev-unanswerable-01, extra-dev-hindi-01, extra-dev-long-body-01, extra-holdout-unanswerable-01, extra-holdout-two-issue-01, extra-holdout-long-body-01 | Review the impact and workaround against the written urgency rubric. |
| category mismatch (15) | T-009, T-051, T-052, T-053, T-054, T-055, T-056, T-057, T-058, extra-dev-unanswerable-01, extra-dev-unanswerable-04, extra-dev-hinglish-01, extra-dev-long-body-01, extra-holdout-unanswerable-01, extra-holdout-hinglish-01 | Review the ticket meaning and improve category examples in the triage prompt. |

## Judge sample and limits

The Azure judge evaluated each factual reply claim against the cited article text. Judge errors or
invalid judge schemas count as **not evaluated**, never as supported (0 claims were
not evaluated in this run). The first 0 judged claims, cited IDs, evidence text,
and decisions are in [`eval_judged_claims.jsonl`](./eval_judged_claims.jsonl) for human review.
The judge can share model-family bias with the drafting model and does not replace a human audit.

Cost uses `COST_PER_MILLION_*_TOKENS_USD` or the configured reference defaults; it is an estimate,
not an Azure bill. Index embedding tokens are amortized across tickets and split sizes. Latency
covers triage and reply service work, not the additional offline evaluation judge calls. The corpus
and labels are synthetic and are not a production quality estimate.
