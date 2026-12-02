# Evaluation results

Run mode: `local`  
Labeled tickets: 60  
Retrieval top-k: 4  
Confidence threshold: 0.12

| Metric | Result |
|---|---:|
| Category accuracy | 0.883 |
| Urgency accuracy | 0.517 |
| Retrieval hit-rate@4 | 0.950 |
| Grounded answer pass rate | 60/60 (1.000) |
| Grounded claim lines | 120/120 (1.000) |
| Average triage + reply latency | 0.34 ms/ticket |
| Estimated model cost | $0.00000000/ticket |

## Category precision and recall

| Category | Precision | Recall | Support |
|---|---:|---:|---:|
| billing | 0.786 | 1.000 | 11 |
| bug | 1.000 | 1.000 | 10 |
| how_to | 0.889 | 0.800 | 10 |
| account | 0.833 | 1.000 | 10 |
| feature_request | 0.889 | 0.800 | 10 |
| other | 1.000 | 0.667 | 9 |

## Error analysis

1. Category errors: 7; the most common was `feature_request → billing`.
   Review those examples with support agents and refine the routing rules or model instructions.
2. Urgency errors: 29; the most common was `medium → low`.
   Define impact-based urgency examples with agents and evaluate on tickets from each tier.
3. Retrieval missed 3 expected article sets. Expand reviewed synonyms and compare a
   multilingual embedding retriever. The groundedness check only verifies article IDs and lexical
   overlap; it does not prove the cited text entails the claim.

The corpus and labels are synthetic, so these error counts are not production estimates. Replace
these samples with reviewed historical tickets before making production claims.

## Limits

The default local model is a deterministic offline baseline, not a generative LLM. It reports zero
provider tokens and cost. For Azure, set `MODEL_BACKEND=azure_openai`,
`AZURE_OPENAI_ENDPOINT`, `AZURE_OPENAI_API_KEY`, `MODEL_NAME`, and token-price settings, then rerun
`make eval`. OpenRouter and other compatible providers use `MODEL_API_KEY`. Provider latency and
quality vary by model and network. This committed report is the offline baseline, not an Azure
evaluation run.
