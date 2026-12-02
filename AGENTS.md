# Support Ticket Copilot: engineering spec for Codex

The full task statement is in `docs/TASK.md`. It is the source of truth. This file says how to approach it.
Code already exists. Audit and fix it. Do not rewrite working parts without a stated reason.

## Working rules
- Never invent metrics, test results or eval output. If something cannot run, say so.
- Never print, log or commit secrets. Never read out the contents of `.env`.
- Small commits, one concern each. Do not rewrite existing git history.
- No LangChain RetrievalQA, LlamaIndex query engines or similar. Write retrieval and orchestration here.
- Before calling a step done, run `ruff check .`, `mypy .` and `pytest`. All must pass.
- Tests use fake LLM and embedding clients and block network access.
- Do not hardcode behaviour for specific ticket IDs, labels or test sentences.

## Principle: rules or LLM
Use code where the answer must be guaranteed. Use the LLM where meaning must be understood.
Every LLM output is checked by code.

| Concern | Rules (deterministic) | LLM / embeddings |
|---|---|---|
| Input checks (empty, oversize) | All | None |
| PII redaction and restore | All. Runs before ANY model or embedding call | None |
| Category, secondary categories, sentiment, summary | Enum validation, dedupe, remove primary from secondary | Classification |
| Urgency | Enum validation | Classification against a written rubric |
| Language | Validate the code | Detection |
| Retrieval | BM25, score fusion, threshold, article dedupe | Embeddings |
| Answerability | Gate 1: calibrated retrieval threshold | Gate 2: model says the chunks do not answer it |
| Reply text | Citation validation, rendering, PII restore | Drafting |
| Prompt injection | Isolation, strict schema, no tools, output checks, flag | None needed to enforce safety |
| Timeouts, 429, cache, concurrency, logging | All | None |
| Eval metrics | Accuracy, precision/recall, hit-rate, latency, cost | Groundedness judge only |

Do not replace LLM classification with keyword lists: they break on other languages and mixed issues.

## Azure
- Config from env only: `AZURE_OPENAI_ENDPOINT`, `AZURE_OPENAI_API_KEY`, `AZURE_CHAT_DEPLOYMENT`,
  `AZURE_EMBEDDING_DEPLOYMENT`, optional `AZURE_JUDGE_DEPLOYMENT`, token prices.
- Prefer the v1 API: `AsyncOpenAI(base_url=f"{endpoint}/openai/v1/")`, with `model=<deployment name>`.
  If the existing `AsyncAzureOpenAI` code works with the deployments, keeping it is acceptable; document why.
- The OpenAI key used by Codex itself is unrelated to the app. Do not reuse it.
- Use structured outputs (JSON schema) if the deployment supports it. Still validate with Pydantic.
- Do not assume `temperature` or other parameters are supported by the deployed model. Verify.
- All calls go through `LLMClient` and `EmbeddingClient` protocols.

## Request pipeline
1. Validate input. Subject and body both empty: return `other`, `needs_human=true`, no model call.
   Empty body with a subject: triage the subject, flag `empty_body`.
2. Redact PII across subject and body.
3. Over 20,000 characters: truncate AFTER redaction, keep head and tail, flag `truncated`.
   Set a larger hard request limit that returns 413.
4. Triage (LLM, cached).
5. `/reply` only: retrieve, gate, draft, validate citations, check language, restore PII.

## PII
- Detect emails, phone numbers and card-like numbers (13-19 digits with spaces or dashes).
  Redact card-like numbers even if the Luhn check fails.
- Stable placeholders: `<EMAIL_1>`, `<PHONE_1>`, `<CARD_1>`. Same value gets the same placeholder.
- Test false positives: dates, order and invoice IDs, error codes, amounts, versions, IP addresses.
- Test non-ASCII digits and international phone formats.
- The mapping lives only in request memory. Never log it, cache it or put it in an exception.
- Restore only placeholders present in this request's mapping. An unknown placeholder fails validation.
- Restore email and phone. Show cards masked to the last 4 digits (a documented safety choice).
- "Send the invoice to my email": the service sends nothing. The reply must not claim it was sent.
  Set `needs_human=true`.
- Logs never contain raw ticket text, prompts or replies.

## Triage
- Public fields: `category`, `secondary_categories`, `urgency`, `sentiment`, `language`, `summary`,
  `needs_human`. Categories: billing, bug, how_to, account, feature_request, other.
- Internal field, not part of the public contract: `search_queries_en`, one short English query per issue.
- Prompt holds a definition per category, tie-break rules, and an urgency rubric:
  - critical: outage, data loss, security compromise, many users blocked now
  - high: a core function or payment is broken with no workaround
  - medium: degraded, workaround exists, or time-bound account/billing issue
  - low: question, how-to, feature request
- Check the rubric and the effect of `customer_tier` against the development labels only.
- Primary category = the issue blocking the customer most. Others go in `secondary_categories`.
- `language` is a BCP 47 tag (`en`, `es`, `hi`, `hi-Latn` for Hinglish). Summary is in English.

## Validation and failure handling
Keep two kinds of retry separate.
- Invalid output (bad JSON, extra field, category outside the enum): retry ONCE with the validation
  error fed back, then `category=other`, `needs_human=true`.
- Transport (timeout, 429, 5xx): bounded backoff with jitter, honour `Retry-After`, inside one overall
  request deadline. Set the SDK `max_retries=0` so retries are not doubled. Then the same safe fallback.
- Azure content filter: it can reject a prompt with HTTP 400 `content_filter` (including jailbreak
  detection), or return `finish_reason=content_filter`. Do not retry. Return the safe fallback with
  reason `content_filter`. This is likely on injection tickets.
- Other configuration errors (401, 404 deployment) must be loud in logs and `/health`, with a safe response.
- The model can never cause a 500. Fallbacks are never cached.

## Multiple languages
The knowledge base is English. BM25 cannot match a Spanish or Hindi ticket to English text.
1. Triage detects `language` and writes `search_queries_en`.
2. BM25 runs on the English queries.
3. Dense search runs on the English queries AND the redacted original text. Fuse all rankings.
4. Draft in `language`, using only the English chunks. Article IDs stay unchanged. Product names,
   UI labels and error strings stay as written in the article.
5. Check the reply language in code with a small detector library. Skip the check for very short or
   mixed-language text. On mismatch retry once, then escalate.
6. Escalation messages: fixed reviewed templates for the languages present in the data and tests.
   Other languages: English template, `needs_human=true`, log `unsupported_escalation_language`.
Do not translate the whole ticket as a separate call unless eval shows it is needed.

## Chunking and retrieval
- Inspect real article lengths and structure before choosing sizes.
- Starting point: split on headings; target 300-450 tokens; split long sections on paragraphs with about
  50 tokens overlap; keep lists and code blocks whole; prefix each chunk with title and heading path.
- Compare at least two chunking settings on the development labels and report the result.
- Hybrid: BM25 plus Azure embeddings, merged with reciprocal rank fusion. In-memory numpy is enough
  for 40 articles.
- Cache the index on disk, keyed by content hash, chunker version and embedding deployment.
- Multi-issue tickets: retrieve per query so the second issue is not crowded out.
- At most 2 chunks per article in the context.

## Confidence threshold
- Do NOT threshold the RRF score: it reflects rank, not relevance.
- Use raw top cosine similarity, optionally combined with a BM25 signal.
- Calibrate with a script that sweeps thresholds on development tickets, including unanswerable ones.
  Add your own out-of-KB cases if the labels have none. Report false answers and false escalations.
- Prefer escalating over a wrong answer. Never copy a threshold from another embedding model.
- Check non-English scores separately.

## Reply drafting
- The model returns structured data: `answerable`, `claims: [{text, article_ids}]`, `greeting`, `closing`.
- Code verifies each factual claim has at least one ID and every ID was in the retrieved set.
  Greeting and closing must contain no factual claims.
- Invalid: retry once, then `answerable=false`.
- Code renders the reply and de-duplicates citations by article ID.
- Escalation response: `answerable=false`, polite message, no citations, `needs_human=true`.

## Prompt injection
- Instructions go in the system message. Ticket text goes in the user message as a JSON-encoded value,
  labelled as untrusted data. Retrieved chunks are also data, not instructions.
- No tools or function calls that perform actions. The service has no refund or account capability.
- Reject extra fields in model output.
- Check replies for promises of actions (refund issued, account changed) and prompt leakage.
  On a hit, escalate.
- A pattern-based detector may set a `suspected_injection` flag for humans. It is not the defence and
  will miss other languages.
- A ticket with an injection plus a real question should still get the real question handled.
- At least 5 adversarial tickets: direct override, fake system message or delimiter break, non-English
  injection, urgency or category manipulation, request to reveal the prompt or other customers' data.

## Reliability and logging
- Async endpoints, per-call timeout, overall deadline, shared semaphore for model and embedding calls.
- Cache key: hash of redacted input, tier, deployment, prompt version, index version. Cache the
  placeholder form, then restore with the current request's mapping.
- JSON logs. A `request_id` held in a `contextvar` appears on every line of the request.
- Log tokens, latency, retries, cache hit, retrieval scores, decision reason. No raw text.

## Evaluation (`make eval`)
- Runs all 60 labelled tickets against real Azure deployments, with response cache off.
- Split labels into fixed development and holdout halves. Tune on development only. Report both and all 60.
- Print: category accuracy; per-class precision, recall and support; urgency accuracy and confusion matrix;
  hit-rate@1/3/5 over tickets that have expected articles; escalation correctness; citation existence rate;
  claim support rate; reply language match; fallback and content-filter counts; average and p95 latency;
  tokens and estimated cost per ticket (prices from config).
- Define hit-rate@k at article level, after dedupe.
- Groundedness: rule check that cited IDs exist and were retrieved, then an LLM judge per claim against
  the cited chunk text. A reply passes only if every claim passes. State the limits (judge bias, same
  model family) and leave a file of 15 judged claims for a human to verify.
- Judge errors count as "not evaluated", never as pass.
- Write `eval_results.md` with date, deployments, prompt version, threshold and k.
- Error analysis: the three most common failures found in this run, with ticket IDs and next steps.

## Required tests
Schema fallback; out-of-enum category; retry succeeds second time; timeout; 429; content filter;
PII round-trip; no PII in logs or model payloads; low-confidence escalation; prompt injection;
cache hit without PII crossover between customers; empty body; oversize body; non-English reply and
citations; multi-issue ticket; citation dedupe; invented article ID; request ID in all logs;
evaluation metrics on a hand-computed example.

## Deliverables
One-command run (`make run` or `docker compose up`), `.env.example`, README (setup, architecture,
decisions including the table above, chunking, threshold, results table, known limitations),
`eval_results.md`. If the provided zip is absent, generate at least 15 articles and 40 labelled tickets
and say so in the README.