# Evaluation results

Run mode: `azure_openai`  
Retrieval mode: `ReciprocalRankFusionRetriever`  
Labeled tickets: 60  
Retrieval top-k: 4  
Confidence threshold: 0.12

| Metric | Result |
|---|---:|
| Category accuracy | 0.767 |
| Urgency accuracy | 0.717 |
| Retrieval hit-rate@4 | 0.950 |
| Grounded answer pass rate | 53/58 (0.914) |
| Grounded claim lines | 143/148 (0.966) |
| Average triage + reply latency | 6521.68 ms/ticket |
| Embedding tokens | 2384 |
| Estimated model + embedding cost | $0.00000000/ticket |

## Category precision and recall

| Category | Precision | Recall | Support |
|---|---:|---:|---:|
| billing | 1.000 | 0.727 | 11 |
| bug | 0.900 | 0.900 | 10 |
| how_to | 0.526 | 1.000 | 10 |
| account | 0.727 | 0.800 | 10 |
| feature_request | 1.000 | 1.000 | 10 |
| other | 0.500 | 0.111 | 9 |

## Error analysis

1. Category errors: 14; the most common was `other → how_to`.
   Review those examples with support agents and refine the routing rules or model instructions.
2. Urgency errors: 17; the most common was `low → medium`.
   Define impact-based urgency examples with agents and evaluate on tickets from each tier.
3. Retrieval missed 3 expected article sets. Review the misses and compare
   keyword, vector, and RRF rankings. The groundedness check only verifies article IDs and lexical
   overlap; it does not prove the cited text entails the claim.

The corpus and labels are synthetic, so these error counts are not production estimates. Replace
these samples with reviewed historical tickets before making production claims.

## Limits

The `local` model is a deterministic offline baseline, not a generative LLM, and reports zero
provider tokens and cost. For a provider run, set `MODEL_BACKEND`, credentials, `MODEL_NAME`, and
token-price settings, then rerun `make eval`. Azure quota/credits and provider latency and quality
vary by deployment and region.
