# Development retrieval threshold calibration

Date: 2026-12-14  
Embedding deployment: `text-embedding-3-small`  
Chat deployment: `gpt-4.1-mini`  
Split: frozen development IDs from `data/split_ids.json` only (39 tickets)  
Threshold metric: maximum raw cosine across dense query variants for each issue; ticket score is
the minimum issue score because runtime requires every issue to clear the gate. The threshold is
selected as the largest unanswerable development score, and runtime escalates when score is less
than or equal to it.

Recommended threshold: **0.388193**  
False answers on development: **0**  
False escalations on answerable development tickets: **5**

| Raw cosine threshold | False answers | False escalations |
|---:|---:|---:|
| 0.000000 | 4 | 0 |
| 0.259161 | 3 | 0 |
| 0.307119 | 2 | 0 |
| 0.311036 | 1 | 0 |
| 0.388193 | 0 | 5 |

| Language | Answerable tickets | Mean score | Escalated at threshold |
|---|---:|---:|---:|
| en | 32 | 0.5048 | 5 |
| es | 1 | 0.5168 | 0 |
| hi | 1 | 0.4433 | 0 |
| hi-Latn | 1 | 0.6089 | 0 |

| Ticket | Has expected article | Language | Raw cosine score |
|---|---|---|---:|
| T-002 | yes | en | 0.5013 |
| T-003 | yes | en | 0.5126 |
| T-004 | yes | en | 0.4160 |
| T-006 | yes | en | 0.5543 |
| T-009 | yes | en | 0.4817 |
| T-010 | yes | en | 0.5545 |
| T-011 | yes | en | 0.5318 |
| T-012 | yes | en | 0.3829 |
| T-013 | yes | en | 0.4655 |
| T-018 | yes | en | 0.3366 |
| T-019 | yes | en | 0.5287 |
| T-021 | yes | en | 0.6909 |
| T-022 | yes | en | 0.6042 |
| T-025 | yes | en | 0.6250 |
| T-027 | yes | en | 0.6970 |
| T-029 | yes | en | 0.6301 |
| T-034 | yes | en | 0.6428 |
| T-037 | yes | en | 0.4621 |
| T-038 | yes | en | 0.4271 |
| T-039 | yes | en | 0.6705 |
| T-040 | yes | en | 0.5809 |
| T-041 | yes | en | 0.3748 |
| T-043 | yes | en | 0.5002 |
| T-044 | yes | en | 0.4455 |
| T-048 | yes | en | 0.5128 |
| T-049 | yes | en | 0.3771 |
| T-055 | yes | en | 0.4588 |
| T-057 | yes | en | 0.4901 |
| T-058 | yes | en | 0.4657 |
| T-060 | yes | en | 0.3948 |
| extra-dev-hindi-01 | yes | hi | 0.4433 |
| extra-dev-hinglish-01 | yes | hi-Latn | 0.6089 |
| extra-dev-long-body-01 | yes | en | 0.3803 |
| extra-dev-spanish-01 | yes | es | 0.5168 |
| extra-dev-two-issue-01 | yes | en | 0.4582 |
| extra-dev-unanswerable-01 | no | en | 0.3882 |
| extra-dev-unanswerable-02 | no | en | 0.3071 |
| extra-dev-unanswerable-03 | no | en | 0.2592 |
| extra-dev-unanswerable-04 | no | en | 0.3110 |

This calibration measures separation only on synthetic development examples. It is not an
independent estimate of production error. Holdout IDs were not loaded or scored.
