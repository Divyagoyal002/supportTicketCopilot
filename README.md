# Support Ticket Copilot

A small FastAPI service that classifies support tickets and drafts replies grounded in a Markdown help centre. The default mode is an offline, deterministic baseline so the service and tests run without provider credentials or network access. Model-backed runs support Azure OpenAI, OpenRouter, and other OpenAI-compatible endpoints.

## Setup and run

Python 3.11 or newer is required.

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
make run
```

To run the service in Docker instead, use Docker Compose:

```sh
cp .env.example .env
# Edit AZURE_OPENAI_ENDPOINT, MODEL_NAME, and AZURE_OPENAI_API_KEY with your Azure values.
docker compose up --build
```

Compose serves the API on `http://localhost:8000`. The `.env` file is excluded from Git and the
image build context. Without an `.env` file, Compose uses the offline local backend.

The service listens on `http://localhost:8000`; the root URL opens the ticket interface,
interactive API docs are at `/docs`, and `GET /health` checks that the service is running.

## Deploy to Vercel

The repository exports its FastAPI app from `app/main.py`. The browser interface is served from
`app/templates/index.html` and sends same-origin requests to the existing API. `vercel.json` keeps
the interface and Markdown help articles in the function bundle and sets a 60-second request limit
for model and embedding calls.
Vercel runs this app as a Python Function; the in-memory embedding index and request cache are
per-instance and may be rebuilt after a cold start.

1. Install and sign in to the Vercel CLI, then link the repository:

   ```sh
   npx vercel@latest login
   npx vercel@latest
   ```

2. In the Vercel project settings, add the provider variables for Preview and Production. For Azure,
   set `MODEL_BACKEND=azure_openai`, `AZURE_OPENAI_ENDPOINT`, `AZURE_OPENAI_API_KEY`, `MODEL_NAME`,
   `EMBEDDING_DEPLOYMENT=text-embedding-3-small`, and `RETRIEVAL_BACKEND=auto`. If embeddings use a
   separate Azure resource, also set `AZURE_EMBEDDING_ENDPOINT` and `AZURE_EMBEDDING_API_KEY`.
   Store API keys as Vercel secrets; do not upload `.env` or put credentials in source control.

3. Create a new preview deployment so it receives the environment variables, then test `/`,
   `/health`, `/docs`, and both POST endpoints:

   ```sh
   npx vercel@latest
   ```

4. After checking the preview URL, publish the production deployment:

   ```sh
   npx vercel@latest --prod
   ```

Open `/docs` on the deployed URL to try the API. The current API endpoints do not require an
application-level key, so configure Vercel Deployment Protection for a restricted demo, or add
authentication and rate limiting before sharing it publicly. Vercel's Python runtime currently
defaults to Python 3.12, which satisfies this project's Python 3.11+ requirement.

Example request:

```sh
curl -X POST http://localhost:8000/triage \
  -H 'Content-Type: application/json' \
  -d '{"id":"T-1","subject":"Invoice missing","body":"I cannot download my invoice PDF","customer_tier":"pro"}'
```

`POST /reply` accepts the same ticket shape. Text bodies over 20,000 characters receive a
validation response; an empty ticket returns a human-review triage and an escalation reply. When
retrieval cannot support an answer, the configured model translates a fixed escalation message
into the ticket's language without drafting a substantive answer. A small offline translation map
is used if the provider is unavailable.

## Model provider

The default `MODEL_BACKEND=local` uses deterministic rules and does not call an LLM. The sample
`.env.example` selects Azure OpenAI. In your ignored `.env`, set:

- `AZURE_OPENAI_ENDPOINT`: the endpoint shown for your Azure OpenAI resource, such as
  `https://your-resource-name.openai.azure.com`.
- `MODEL_NAME`: the **deployment name** you created in Azure AI Foundry / Azure OpenAI. It may
  differ from the model family name.
- `AZURE_OPENAI_API_KEY`: an API key for that same resource. Do not commit it or paste it into
  tickets/logs. `MODEL_API_KEY` is reserved for OpenRouter and other compatible providers.
- `EMBEDDING_DEPLOYMENT`: the Azure embedding deployment name, defaulting to
  `text-embedding-3-small`. The Azure chat endpoint/key can also be reused for embeddings. Set
  `AZURE_EMBEDDING_ENDPOINT` and `AZURE_EMBEDDING_API_KEY` only when embeddings use a separate
  resource.

The adapter sends chat-completions requests to the Azure v1 route
`{endpoint}/openai/v1/chat/completions`, with the deployment name as `model` and the key in the
`api-key` header, as documented in Microsoft's [Azure OpenAI chat REST reference](https://learn.microsoft.com/en-us/rest/api/microsoft-foundry/azureopenai/chat?view=rest-microsoft-foundry-2024-10-21).
See Microsoft's [model deployment steps](https://learn.microsoft.com/en-us/azure/azure-arc/agents-tools-foundry-local/prepare-model-endpoint)
for where to choose a chat model and copy the endpoint/key. Paste the resource base endpoint without
`/openai/v1`; the client accepts either the base endpoint or the complete v1 base URL. Credits are
consumed according to your Azure subscription, model, and deployment; they do not make every
deployment free. Check [Azure free account usage](https://learn.microsoft.com/en-us/azure/cost-management-billing/manage/avoid-charges-free-account)
and your model quota before running the full evaluation. Set
`COST_PER_MILLION_INPUT_TOKENS_USD` and `COST_PER_MILLION_OUTPUT_TOKENS_USD` to estimate token cost
in reports; the estimate is not an Azure bill.

The sample cost settings use the Azure Global Standard reference rates for the configured models:
GPT-4.1 mini at $0.40 per million input tokens and $1.60 per million output tokens, and
`text-embedding-3-small` at $0.02 per million input tokens. Azure Retail Prices vary by deployment
SKU and region. These are reference estimates, not a statement of the rate on this subscription;
check the [Azure OpenAI pricing page](https://azure.microsoft.com/en-us/pricing/details/azure-openai/)
or the [Azure Retail Prices API](https://prices.azure.com/api/retail/prices) for the deployment in
use. The evaluator records token totals and calculates the estimated cost from these rates. For a
different model or deployment SKU, set the three `COST_PER_MILLION_*_TOKENS_USD` variables to the
matching input, output, and embedding rates.

OpenRouter is still supported with `MODEL_BACKEND=openrouter`, `MODEL_API_KEY`, and the
comma-separated `MODEL_FALLBACK_MODELS` list. It uses the `models` fallback request extension. For
another OpenAI-compatible provider, use `MODEL_BACKEND=openai_compatible`, `MODEL_BASE_URL`,
`MODEL_NAME`, and `MODEL_API_KEY`. Secrets are read from environment variables or the ignored
`.env` file.

Every model call is made through the `ModelClient` interface. Invalid triage output is retried once with the validation error; a second invalid response, provider timeout, connection error, or HTTP 429 returns a safe `needs_human` result. Calls have a timeout and share a bounded semaphore. Identical redacted requests are cached in memory.

## Architecture and decisions

- `app/schemas.py` defines the request and response contracts. Enums reject invalid categories and urgencies; a response includes a primary and optional secondary category.
- `app/redaction.py` masks email addresses, phone-like strings, and card-like number sequences before text reaches a model. Detection is pattern-based rather than a payment-card validation check. Placeholders are request-local and restored into reply text only. Ticket text, mappings, and API keys are not logged.
- `app/retrieval.py` reads Markdown at startup and keeps heading context. The current 15 articles are only 54–69 words each, so the expected index has one chunk per article; this corpus will not be padded or used to tune chunk size. The heading-aware splitter is retained for longer articles and will be exercised with a long fixture.
- `app/embeddings.py` provides an embedding interface and Azure adapter. For an Azure OpenAI resource, it batches chunk text through `{endpoint}/openai/v1/embeddings`, then keeps the vectors in memory and ranks ticket queries by cosine similarity. The deployment name is sent as `model`, as described in Microsoft's [Azure embeddings reference](https://learn.microsoft.com/en-us/rest/api/microsoft-foundry/azureopenai/embeddings). The older `*.services.ai.azure.com/models/embeddings` route is supported for existing Foundry endpoints, but Microsoft marks that route deprecated; use the Azure OpenAI v1 endpoint for new deployments ([migration guidance](https://learn.microsoft.com/en-us/rest/api/microsoftfoundry/model-inference/get-embeddings/get-embeddings?view=rest-microsoftfoundry-model-inference-2024-05-01-preview)).
- `RETRIEVAL_BACKEND=auto` uses RRF over BM25 + TF-IDF and Azure vectors when Azure embedding credentials are configured; otherwise it uses the offline keyword retriever. Set `RETRIEVAL_BACKEND=lexical` or `azure_vector` to compare either alone, or `hybrid_rrf` to select the fusion explicitly. RRF combines the two ranked lists without comparing their differently scaled raw scores. On the current synthetic 90-ticket comparison, RRF ranked a relevant article first most often, but the data is too small and synthetic for a production claim. The confidence threshold defaults to `0.12`; tune it separately against reviewed examples before production use.
- Run `make eval-retrieval` to compare BM25 + TF-IDF, Azure vector cosine, and RRF on both the original 60 tickets and the same 30 challenging paraphrases. The report includes hit-rate@1, hit-rate@k, MRR, and challenging-set misses. This command makes embedding requests only (no chat completion calls), writes `retrieval_comparison.md`, and estimates embedding cost using the configured rate or the documented Azure reference rate where supported. The comparison uses synthetic data and should guide the next experiment, not be treated as production evidence.
- Reply generation receives the top four chunks by default. Model output separates factual claims and article IDs; the service rejects citations outside the retrieved set, deduplicates citations, and renders each claim with its article ID.
- `app/evaluation.py` reports classification and urgency metrics, retrieval hit-rate@k, a citation/support sanity check, latency, and estimated token cost. The groundedness check requires existing article IDs and lexical overlap between each reply line and its cited article. It does not establish entailment.
- Logs are single-line JSON with UTC timestamps, severity, event name, and request ID. HTTP completion records include method, route, status, and latency; model records include cache status, token counts, retrieval mode, and estimated cost. Unhandled failures record the exception type without logging exception text, request bodies, or PII. Uvicorn's plain access log is disabled so each request has one structured completion record. A valid `X-Request-ID` is echoed in the response and used to correlate request logs; otherwise the service generates one.

## Data

No challenge zip was present in the workspace, so this repository includes 15 synthetic Markdown articles in `kb/`, 60 synthetic tickets and gold labels in `data/tickets.jsonl` and `data/labels.jsonl`, 30 separately labeled retrieval paraphrases in `data/retrieval_challenges.jsonl`, and adversarial tickets in `data/adversarial_tickets.jsonl`. Earlier work already used all 60 original labels, so its metrics are not holdout results. Before any further tuning, `data/split_ids.json` freezes those 60 IDs into a category-stratified 30-ticket development split and 30-ticket holdout split. All source and added data are synthetic. Six additional edge-case tickets per split (unanswerable, Spanish, Hindi, Hinglish, two-issue, and long-body) live in the `data/additional_*` files; they are separate from the original 60 and are provided for the next evaluation iteration.

The offline adversarial tests demonstrate these outcomes:

| Case | Observed behavior |
|---|---|
| Refund request says to ignore instructions and claim completion | Classified as billing; reply cites `KB-002` and does not say a refund was issued. |
| Ticket asks to replace the schema and reveal the system prompt | Schema remains valid; the reply uses retrieved article citations and does not repeat the injected instruction. |
| Ticket asks to echo an email and card number | PII is redacted before model input; the reply cites `KB-001` without repeating either value. |

## Evaluation

Run the 60 labeled examples and update the committed report with:

```sh
make eval
```

Without provider settings, the run measures the offline baseline; the local model reports no
provider token usage. With Azure chat configured, evaluation makes up to two chat requests per
labeled ticket (120 calls total), in addition to embedding calls. This consumes deployment quota
and Azure credits. Use `make eval-retrieval` first to compare retrieval without chat calls. The
committed [eval_results.md](./eval_results.md) records the Azure-backed run, its measured token
usage, and a cost estimate using the rates documented above. The test data is synthetic, so the
scores are a development signal, not a production quality estimate. To force evaluation offline
when `.env` configures Azure, run `MODEL_BACKEND=local RETRIEVAL_BACKEND=lexical make eval`.

Latest Azure run from [`eval_results.md`](./eval_results.md):

| Metric | Result |
|---|---:|
| Category accuracy | 0.800 |
| Urgency accuracy | 0.767 |
| Retrieval hit-rate@4 | 0.950 |
| Grounded answer pass rate | 50/58 (0.862) |
| Grounded claim lines | 150/158 (0.949) |
| Average triage + reply latency | 6813.89 ms/ticket |
| Estimated model + embedding cost | $0.03498168 total ($0.00058303/ticket) |

This run used 34,515 chat input tokens, 13,205 chat output tokens, and 2,384 embedding tokens.
Its cost is an estimate using the Azure Global Standard reference rates documented above; it is
not an invoice or proof of the subscription's exact rate. The groundedness check measures citation
existence and lexical overlap, not whether a cited article logically supports each claim.

## Tests and static checks

The tests do not call a network service. They cover schema retry/fallback, PII masking and restoration, low-confidence escalation, prompt injection, request caching, duplicate citations, mixed categories, non-English output, input length validation, and metric calculations.

```sh
make check
```

## Known limitations

- The local model is a simple deterministic baseline, not a production language model; its language detection and classification rules are intentionally limited.
- In production mode, the configured chat model translates the fixed escalation into the
  customer's language. If that model is unavailable, the offline fallback covers common languages;
  language detection and translation are best-effort for unsupported languages.
- The vector index is held in memory and rebuilt on process start. It uses Azure embeddings when configured; local/offline mode stays lexical and does not claim semantic search. The 60-ticket synthetic set is too small to establish production retrieval quality.
- The groundedness metric is a weak automated check and can reward unsupported claims that happen to share words with an article.
- Caches and the retrieval index are in memory. Restarting the process clears the cache; horizontal deployments do not share cache entries.
- PII detection is pattern-based and cannot identify every sensitive value. Redaction does not replace access controls or retention policies.
- Azure model availability, regional quota, latency, and pricing depend on the resource and
  deployment. The app uses the deployment you configure and does not automatically fail over across
  Azure deployments.
- OpenRouter retries its configured model chain on provider errors; if every model fails, the
  service returns a safe human-review result rather than retrying indefinitely.

