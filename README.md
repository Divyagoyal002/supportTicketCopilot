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

The API listens on `http://localhost:8000`; interactive docs are at `/docs`. `GET /health` checks that the service is running.

Example request:

```sh
curl -X POST http://localhost:8000/triage \
  -H 'Content-Type: application/json' \
  -d '{"id":"T-1","subject":"Invoice missing","body":"I cannot download my invoice PDF","customer_tier":"pro"}'
```

`POST /reply` accepts the same ticket shape. Text bodies over 20,000 characters receive a validation response; an empty ticket returns a human-review triage and an escalation reply.

## Model provider

The default `MODEL_BACKEND=local` uses deterministic rules and does not call an LLM. To run against an OpenAI-compatible chat-completions service, copy `.env.example` to `.env` and set `MODEL_BACKEND=openai_compatible`, `MODEL_BASE_URL`, `MODEL_NAME`, and `MODEL_API_KEY`. Token rates can be supplied with `COST_PER_MILLION_INPUT_TOKENS_USD` and `COST_PER_MILLION_OUTPUT_TOKENS_USD`; these are intentionally not hard-coded because rates vary by provider and model. Secrets are read from environment variables or the ignored `.env` file.

Every model call is made through the `ModelClient` interface. Invalid triage output is retried once with the validation error; a second invalid response, provider timeout, connection error, or HTTP 429 returns a safe `needs_human` result. Calls have a timeout and share a bounded semaphore. Identical redacted requests are cached in memory.

## Architecture and decisions

- `app/schemas.py` defines the request and response contracts. Enums reject invalid categories and urgencies; a response includes a primary and optional secondary category.
- `app/redaction.py` masks email addresses, phone-like strings, and Luhn-valid card-like numbers before text reaches a model. Placeholders are request-local and restored into reply text only. Ticket text, mappings, and API keys are not logged.
- `app/retrieval.py` reads Markdown at startup, keeps heading context, and splits each section into chunks of at most 500 whitespace-delimited words with a 60-word overlap. This is a tokenizer-free approximation (roughly 600 tokens for an average English chunk), chosen to keep setup and indexing deterministic for this small corpus.
- Retrieval combines BM25 ranking with sparse TF-IDF cosine similarity. Both are lexical methods; the combination helps exact terms and repeated terms but does not understand arbitrary paraphrases. The confidence threshold defaults to `0.12`; below it, `/reply` escalates instead of asking a model to guess. Tune this threshold against reviewed examples before production use.
- Reply generation receives the top four chunks by default. Model output separates factual claims and article IDs; the service rejects citations outside the retrieved set, deduplicates citations, and renders each claim with its article ID.
- `app/evaluation.py` reports classification and urgency metrics, retrieval hit-rate@k, a citation/support sanity check, latency, and estimated token cost. The groundedness check requires existing article IDs and lexical overlap between each reply line and its cited article. It does not establish entailment.
- JSON logs carry a request ID, latency, cache status, token counts, and estimated cost. A supplied request ID is accepted only when it has UUID form; otherwise the service generates one.

## Data

No challenge zip was present in the workspace, so this repository includes 15 small synthetic Markdown articles in `kb/`, 60 synthetic tickets and gold labels in `data/tickets.jsonl` and `data/labels.jsonl`, and three adversarial tickets in `data/adversarial_tickets.jsonl`. The synthetic labels make the harness runnable, but they are not evidence of performance on real customer traffic.

## Evaluation

Run the 60 labeled examples and update the committed report with:

```sh
make eval
```

The default run measures the offline baseline. It reports zero provider token cost because no provider is called. To evaluate a configured model, set the provider and token rates first. See [eval_results.md](./eval_results.md) for the latest committed run.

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
- Provider rate limits are handled by returning for human review rather than retrying indefinitely.

