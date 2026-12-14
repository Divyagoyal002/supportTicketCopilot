# Evaluation results

Run date: 2026-12-14  
Chat deployment: `gpt-4.1-mini`  
Embedding deployment: `text-embedding-3-small`  
Judge deployment: `gpt-4.1-mini`  
Prompt version: `support-copilot-v3`  
Retrieval mode: `ReciprocalRankFusionRetriever`  
Threshold: raw top cosine `>0.388193`  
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
| Escalation correctness | 31/39 (0.795) |
| Citation existence rate | 75/75 (1.000) |
| Claim support rate (Azure judge) | 75/75 (1.000) |
| Claims not evaluated | 0 |
| Reply language match | 114/114 (1.000) |
| Fallbacks / content filters | 2 / 0 |
| Average / p95 service latency | 6483.20 / 9124.18 ms |
| Chat input / output tokens (includes judge) | 76882 / 10168 |
| Embedding tokens (index amortized by split) | 11901.4 |
| Estimated cost | $0.04725963 total; $0.00121179/ticket |

#### Category precision, recall and support

| Category | Precision | Recall | Support |
|---|---:|---:|---:|
| billing | 0.875 | 0.875 | 8 |
| bug | 0.833 | 1.000 | 5 |
| how_to | 0.625 | 1.000 | 5 |
| account | 0.700 | 0.875 | 8 |
| feature_request | 1.000 | 1.000 | 5 |
| other | 1.000 | 0.250 | 8 |

#### Urgency confusion matrix (rows = expected, columns = predicted)

| Expected \ Predicted | low | medium | high | critical |
|---|---:|---:|---:|---:|
| low | 18 | 0 | 0 | 0 |
| medium | 1 | 8 | 4 | 0 |
| high | 0 | 1 | 5 | 1 |
| critical | 0 | 0 | 0 | 1 |


### Holdout (36 tickets)

| Metric | Result |
|---|---:|
| Category accuracy | 0.806 |
| Urgency accuracy | 0.639 |
| Retrieval hit-rate@1 | 0.914 over 35 answerable tickets |
| Retrieval hit-rate@3 | 0.971 over 35 answerable tickets |
| Retrieval hit-rate@5 | 1.000 over 35 answerable tickets |
| Escalation correctness | 32/36 (0.889) |
| Citation existence rate | 74/74 (1.000) |
| Claim support rate (Azure judge) | 74/74 (1.000) |
| Claims not evaluated | 0 |
| Reply language match | 110/110 (1.000) |
| Fallbacks / content filters | 1 / 0 |
| Average / p95 service latency | 6822.38 / 9088.02 ms |
| Chat input / output tokens (includes judge) | 82118 / 10072 |
| Embedding tokens (index amortized by split) | 10579.6 |
| Estimated cost | $0.04917399 total; $0.00136594/ticket |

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
| medium | 5 | 4 | 3 | 0 |
| high | 0 | 2 | 4 | 0 |
| critical | 0 | 0 | 0 | 1 |


### All tickets (75 tickets)

| Metric | Result |
|---|---:|
| Category accuracy | 0.800 |
| Urgency accuracy | 0.733 |
| Retrieval hit-rate@1 | 0.914 over 70 answerable tickets |
| Retrieval hit-rate@3 | 0.971 over 70 answerable tickets |
| Retrieval hit-rate@5 | 1.000 over 70 answerable tickets |
| Escalation correctness | 63/75 (0.840) |
| Citation existence rate | 149/149 (1.000) |
| Claim support rate (Azure judge) | 149/149 (1.000) |
| Claims not evaluated | 0 |
| Reply language match | 224/224 (1.000) |
| Fallbacks / content filters | 3 / 0 |
| Average / p95 service latency | 6646.00 / 9088.02 ms |
| Chat input / output tokens (includes judge) | 159000 / 20240 |
| Embedding tokens (index amortized by split) | 22481.0 |
| Estimated cost | $0.09643362 total; $0.00128578/ticket |

#### Category precision, recall and support

| Category | Precision | Recall | Support |
|---|---:|---:|---:|
| billing | 0.933 | 0.933 | 15 |
| bug | 0.909 | 1.000 | 10 |
| how_to | 0.526 | 1.000 | 10 |
| account | 0.778 | 0.875 | 16 |
| feature_request | 1.000 | 1.000 | 10 |
| other | 1.000 | 0.143 | 14 |

#### Urgency confusion matrix (rows = expected, columns = predicted)

| Expected \ Predicted | low | medium | high | critical |
|---|---:|---:|---:|---:|
| low | 32 | 3 | 0 | 0 |
| medium | 6 | 12 | 7 | 0 |
| high | 0 | 3 | 9 | 1 |
| critical | 0 | 0 | 0 | 2 |


## Three most common failures

| Failure | Count and ticket IDs | Next step |
|---|---|---|
| urgency mismatch (20) | T-001, T-007, T-008, T-012, T-013, T-014, T-015, T-026, T-030, T-031, T-040, T-043, T-047, T-050, T-057, extra-dev-hindi-01, extra-dev-long-body-01, extra-holdout-unanswerable-01, extra-holdout-two-issue-01, extra-holdout-long-body-01 | Review the impact and workaround against the written urgency rubric. |
| category mismatch (15) | T-009, T-051, T-052, T-053, T-054, T-055, T-056, T-057, T-058, T-060, extra-dev-unanswerable-01, extra-dev-unanswerable-04, extra-dev-hinglish-01, extra-holdout-unanswerable-01, extra-holdout-hinglish-01 | Review the ticket meaning and improve category examples in the triage prompt. |
| escalation correctness (12) | T-004, T-012, T-018, T-041, T-047, T-049, T-052, extra-dev-unanswerable-01, extra-dev-spanish-01, extra-dev-long-body-01, extra-holdout-unanswerable-01, extra-holdout-spanish-01 | Inspect the raw-cosine gate and answerability decision for this ticket. |

## Judge sample and limits

The Azure judge evaluated each factual reply claim against the cited article text. Judge errors or
invalid judge schemas count as **not evaluated**, never as supported (0 claims were
not evaluated in this run). The first 15 judged claims, cited IDs, evidence text,
and decisions are in [`eval_judged_claims.jsonl`](./eval_judged_claims.jsonl) for human review.
The judge can share model-family bias with the drafting model and does not replace a human audit.

Cost uses `COST_PER_MILLION_*_TOKENS_USD` or the configured reference defaults; it is an estimate,
not an Azure bill. Index embedding tokens are amortized across tickets and split sizes. Latency
covers triage and reply service work, not the additional offline evaluation judge calls. The corpus
and labels are synthetic and are not a production quality estimate.
