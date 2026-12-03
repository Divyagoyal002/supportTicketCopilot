# Evaluation results

**Status: blocked before evaluation requests.** Run attempted: 2026-12-03. `make eval` stopped with:

```text
Azure evaluation configuration is incomplete: AZURE_EMBEDDING_DEPLOYMENT
```

The evaluator checked configuration before making Azure chat, embedding, or judge calls. No metrics
below are inferred or copied from an earlier run.

## Run configuration

| Field | Value |
|---|---|
| Runtime backend | `azure_openai` |
| Chat / embedding / judge deployment | Not evaluated; setup stopped for missing embedding deployment configuration |
| Prompt version | Not recorded; no evaluation request was sent |
| Retrieval threshold | `0.12` default raw cosine; **uncalibrated** |
| Retrieval top-k | 4 |
| Response cache | Disabled by evaluator |
| Split | Frozen 30 original development / 30 original holdout IDs; plus 9 development and 6 holdout edge-case labels |
| Evaluated tickets | 0 of 75 |

## Metrics

`NOT RUN` means the evaluator did not produce a value. The original 60 labels are divided into
30/30; the extra labeled tickets bring the full development and holdout sets to 39 and 36.

| Metric | Development (39) | Holdout (36) | All (75) |
|---|---:|---:|---:|
| Category accuracy | NOT RUN | NOT RUN | NOT RUN |
| Per-category precision / recall / support | NOT RUN | NOT RUN | NOT RUN |
| Urgency accuracy | NOT RUN | NOT RUN | NOT RUN |
| Urgency confusion matrix | NOT RUN | NOT RUN | NOT RUN |
| Article-level hit-rate@1 | NOT RUN | NOT RUN | NOT RUN |
| Article-level hit-rate@3 | NOT RUN | NOT RUN | NOT RUN |
| Article-level hit-rate@5 | NOT RUN | NOT RUN | NOT RUN |
| Escalation correctness | NOT RUN | NOT RUN | NOT RUN |
| Citation existence rate | NOT RUN | NOT RUN | NOT RUN |
| Claim support rate (Azure judge) | NOT RUN | NOT RUN | NOT RUN |
| Reply language match | NOT RUN | NOT RUN | NOT RUN |
| Fallback / content-filter counts | NOT RUN | NOT RUN | NOT RUN |
| Average / p95 latency | NOT RUN | NOT RUN | NOT RUN |
| Chat / embedding tokens | NOT RUN | NOT RUN | NOT RUN |
| Estimated cost per ticket | NOT RUN | NOT RUN | NOT RUN |

## Failure analysis and review sample

The top three failures and ticket IDs are **unavailable** because no ticket was evaluated. The run
ended at configuration validation; naming failure modes or ticket IDs here would be fabricated.
The 15-claim human-review file was not generated. Run `make calibrate` on development data first,
then run `make eval` after configuring Azure. Keep holdout labels out of threshold and prompt
tuning. Judge failures must count as “not evaluated,” not as supported claims.

## Limitations

- Add the Azure embedding deployment name in the ignored `.env` or deployment environment. The
  preferred name is `AZURE_EMBEDDING_DEPLOYMENT`; the existing `EMBEDDING_DEPLOYMENT` alias also
  works. Keep the value private if it is sensitive.
- The default `0.12` cosine threshold has not been calibrated for the configured deployment.
- An earlier report included metrics from all 60 original labels without the frozen split. Those
  figures are superseded and are not valid holdout results.
- All included articles and tickets are synthetic. Even a successful evaluation is not a production
  quality estimate.
