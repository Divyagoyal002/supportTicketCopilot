# Support Ticket Copilot

A small FastAPI service that classifies support tickets and drafts replies grounded in a Markdown help centre. The default mode is an offline, deterministic baseline so the service and tests run without provider credentials or network access. A configurable OpenAI-compatible chat-completions adapter is included for model-backed runs.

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
# Edit .env and replace MODEL_API_KEY with your OpenRouter key.
docker compose up --build
```

Compose serves the API on `http://localhost:8000`. The `.env` file is excluded from Git and the
image build context. Without an `.env` file, Compose uses the offline local backend.

The API listens on `http://localhost:8000`; interactive docs are at `/docs`. `GET /health` checks that the service is running.

Example request:

```sh
curl -X POST http://localhost:8000/triage \
  -H 'Content-Type: application/json' \
  -d '{"id":"T-1","subject":"Invoice missing","body":"I cannot download my invoice PDF","customer_tier":"pro"}'
```

`POST /reply` accepts the same ticket shape. Text bodies over 20,000 characters receive a validation response; an empty ticket returns a human-review triage and an escalation reply.

## Model provider

The default `MODEL_BACKEND=local` uses deterministic rules and does not call an LLM. For real model
calls, `.env.example` configures OpenRouter's free-model router at `https://openrouter.ai/api/v1`.
Create an OpenRouter API key and set it as `MODEL_API_KEY` in your ignored `.env` file. The model
chain starts with `openrouter/free`, which dynamically selects an available free model, followed by
`google/gemma-4-26b-a4b-it:free` and `liquid/lfm-3-1.7b:free`. OpenRouter tries the next model when
the current one is unavailable or rate-limited. The comma-separated `MODEL_FALLBACK_MODELS` setting
can change this chain; when `MODEL_BACKEND=openrouter`, the app rejects model IDs that do not end in
`:free` (except `openrouter/free`) to avoid accidentally configuring a paid fallback.

OpenRouter currently documents a 20 requests/minute and 50 requests/day cap for free-variant models;
failed attempts count toward the daily cap. The cap can change, so check OpenRouter's [free model
collection](https://openrouter.ai/collections/free-models/) before relying on it. Free availability
and model quality are not guaranteed. `openrouter/free` and the named fallback models may change or
become unavailable. Another OpenAI-compatible endpoint can be selected with
`MODEL_BACKEND=openai_compatible`, `MODEL_BASE_URL`, `MODEL_NAME`, and `MODEL_API_KEY`. Token rates
can be supplied with `COST_PER_MILLION_INPUT_TOKENS_USD` and
`COST_PER_MILLION_OUTPUT_TOKENS_USD`; they are not hard-coded because rates vary by provider/model.
Secrets are read from environment variables or the ignored `.env` file.

Every model call is made through the `ModelClient` interface. Invalid triage output is retried once with the validation error; a second invalid response, provider timeout, connection error, or HTTP 429 returns a safe `needs_human` result. Calls have a timeout and share a bounded semaphore. Identical redacted requests are cached in memory.

## Architecture and decisions

- `app/schemas.py` defines the request and response contracts. Enums reject invalid categories and urgencies; a response includes a primary and optional secondary category.
- `app/redaction.py` masks email addresses, phone-like strings, and card-like number sequences before text reaches a model. Detection is pattern-based rather than a payment-card validation check. Placeholders are request-local and restored into reply text only. Ticket text, mappings, and API keys are not logged.
- `app/retrieval.py` reads Markdown at startup, keeps heading context, and splits each section into chunks of at most 500 whitespace-delimited words with a 60-word overlap. This is a tokenizer-free approximation (roughly 600 tokens for an average English chunk), chosen to keep setup and indexing deterministic for this small corpus.
- Retrieval combines BM25 ranking with sparse TF-IDF cosine similarity. Both are lexical methods; the combination helps exact terms and repeated terms but does not understand arbitrary paraphrases. The confidence threshold defaults to `0.12`; below it, `/reply` escalates instead of asking a model to guess. Tune this threshold against reviewed examples before production use.
- Reply generation receives the top four chunks by default. Model output separates factual claims and article IDs; the service rejects citations outside the retrieved set, deduplicates citations, and renders each claim with its article ID.
- `app/evaluation.py` reports classification and urgency metrics, retrieval hit-rate@k, a citation/support sanity check, latency, and estimated token cost. The groundedness check requires existing article IDs and lexical overlap between each reply line and its cited article. It does not establish entailment.
- JSON logs carry a request ID, latency, cache status, token counts, and estimated cost. A supplied request ID is accepted only when it has UUID form; otherwise the service generates one.

## Data

No challenge zip was present in the workspace, so this repository includes 15 small synthetic Markdown articles in `kb/`, 60 synthetic tickets and gold labels in `data/tickets.jsonl` and `data/labels.jsonl`, and three adversarial tickets in `data/adversarial_tickets.jsonl`. The synthetic labels make the harness runnable, but they are not evidence of performance on real customer traffic.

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

Without provider settings, the run measures the offline baseline and reports zero provider token
cost. With the OpenRouter `.env` enabled, evaluation makes two model requests per labeled ticket
(120 calls total), so it can exceed the free daily quota. See [eval_results.md](./eval_results.md)
for the committed offline run. To force it offline even when `.env` configures OpenRouter, run
`MODEL_BACKEND=local make eval`.

## Tests and static checks

The tests do not call a network service. They cover schema retry/fallback, PII masking and restoration, low-confidence escalation, prompt injection, request caching, duplicate citations, mixed categories, non-English output, input length validation, and metric calculations.

```sh
make check
```

## Known limitations

- The local model is a simple deterministic baseline, not a production language model; its language detection and classification rules are intentionally limited.
- The current retrieval index is lexical. Multilingual dense embeddings may improve paraphrase recall, but should be tested against the same labeled data before adoption.
- The groundedness metric is a weak automated check and can reward unsupported claims that happen to share words with an article.
- Caches and the retrieval index are in memory. Restarting the process clears the cache; horizontal deployments do not share cache entries.
- PII detection is pattern-based and cannot identify every sensitive value. Redaction does not replace access controls or retention policies.
- OpenRouter's free tier has low, changeable quotas and is unsuitable for the scenario's 2,000 tickets/day without another provider or a paid plan. OpenRouter free endpoints may also retain prompts under the selected model/provider's policies; review those policies before sending real customer data.
- OpenRouter retries the configured free model chain on provider errors; if every model fails, the
  service returns a safe human-review result rather than retrying indefinitely.

