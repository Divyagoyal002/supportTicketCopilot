# Evaluation results

Run mode: `azure_openai`  
Retrieval mode: `ReciprocalRankFusionRetriever`  
Labeled tickets: 60  
Retrieval top-k: 4  
Confidence threshold: 0.12

| Metric | Result |
|---|---:|
| Category accuracy | 0.800 |
| Urgency accuracy | 0.767 |
| Retrieval hit-rate@4 | 0.950 |
| Grounded answer pass rate | 50/58 (0.862) |
| Grounded claim lines | 150/158 (0.949) |
| Average triage + reply latency | 6813.89 ms/ticket |
| Chat input tokens | 34515 |
| Chat output tokens | 13205 |
| Embedding tokens | 2384 |
| Estimated model + embedding cost | $0.03498168 total ($0.00058303/ticket) |

Cost estimate: Azure Global Standard reference rates: GPT-4.1 mini $0.40/M input and $1.60/M output; text-embedding-3-small $0.02/M input. Override the COST_PER_MILLION_* settings for your deployment SKU/region or a different model.

## Category precision and recall

| Category | Precision | Recall | Support |
|---|---:|---:|---:|
| billing | 1.000 | 0.909 | 11 |
| bug | 0.900 | 0.900 | 10 |
| how_to | 0.526 | 1.000 | 10 |
| account | 0.889 | 0.800 | 10 |
| feature_request | 1.000 | 1.000 | 10 |
| other | 0.500 | 0.111 | 9 |

## Error analysis

1. Category errors: 12; the most common was `other → how_to`.
   Review those examples with support agents and refine the routing rules or model instructions.
2. Urgency errors: 14; the most common was `low → medium`.
   Define impact-based urgency examples with agents and evaluate on tickets from each tier.
3. Retrieval missed 3 expected article sets. Review the misses and compare
   keyword, vector, and RRF rankings. The groundedness check only verifies article IDs and lexical
   overlap; it does not prove the cited text entails the claim.

The corpus and labels are synthetic, so these error counts are not production estimates. Replace
these samples with reviewed historical tickets before making production claims.

## Limits

The local model is a deterministic offline baseline, not a generative LLM. The results above are
from an Azure OpenAI run. Their cost uses Azure Global Standard reference rates for GPT-4.1 mini
and text-embedding-3-small; actual prices vary by deployment SKU and region. Set the matching
`COST_PER_MILLION_*_TOKENS_USD` values for your deployment before treating the estimate as a
budget figure. Azure quota/credits, provider latency, and model quality vary by deployment and
region.
