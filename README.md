# Support Ticket Copilot

A FastAPI service that uses Azure OpenAI chat and embeddings to triage support tickets and draft help-centre-grounded replies. Azure is the normal runtime; tests inject fake clients and block network access. OpenRouter and other OpenAI-compatible providers remain opt-in.

## Live demo

The application is deployed on both Vercel and Azure Container Apps:

- [Vercel demo](https://supportticketcopilot.vercel.app/)
- [Azure Container Apps demo](https://support-ticket-copilot.calmground-84784063.northcentralus.azurecontainerapps.io/)
- [Azure API documentation](https://support-ticket-copilot.calmground-84784063.northcentralus.azurecontainerapps.io/docs)

The last pushed revision's GitHub CI and Azure CD workflows completed successfully. CD builds and
pushes the image, updates the Azure app, then smoke-checks its health endpoint, home page, and API
docs. Changes in this working tree still need their own CI/CD run after they are committed and
pushed. The app drafts replies for agent review; it does not send replies or perform account or
refund actions.

For the handoff, use [the evidence capture checklist](./docs/EVIDENCE_CAPTURE.md). The screenshots
are supporting evidence, not a replacement for the evaluation report or a requirement in the
original Support Ticket Copilot task. Capture them before removing Azure resources. Do not include
secret values, environment-variable forms, or real customer data.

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
# Edit the Azure endpoint, keys, and chat/embedding deployment names.
docker compose up --build
```

Compose serves the API on `http://localhost:8000`. The `.env` file is excluded from Git and the
image build context. Missing Azure settings are listed in structured startup logs and `/health`;
model-backed requests return a safe human-review response until configuration is complete.

The service listens on `http://localhost:8000`; the root URL opens the ticket interface,
interactive API docs are at `/docs`, and `GET /health` checks that the service is running.
The web interface is for demonstration; the same API can be integrated with a support platform to
triage incoming tickets and draft replies. Validate deployment quota, latency and escalation rates
before using it for a volume such as 2,000 tickets per day.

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
   set `MODEL_BACKEND=azure_openai`, `AZURE_OPENAI_ENDPOINT`, `AZURE_OPENAI_API_KEY`,
   `AZURE_CHAT_DEPLOYMENT`, `AZURE_EMBEDDING_DEPLOYMENT`, and `RETRIEVAL_BACKEND=auto`. If embeddings use a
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

## Deploy to Azure Container Apps

The repository's Dockerfile can be built and deployed to Azure Container Apps. Install Azure CLI,
sign in, and select the intended subscription:

```sh
az login
az account set --subscription "<subscription-name-or-id>"
bash scripts/deploy_azure.sh
```

The script defaults to resource group `rg-support-ticket-copilot`, app
`support-ticket-copilot`, environment `support-ticket-copilot-env`, and region `centralindia`.
Override these with `AZURE_RESOURCE_GROUP`, `AZURE_CONTAINER_APP_NAME`,
`AZURE_CONTAINER_APPS_ENVIRONMENT`, and `AZURE_LOCATION` before running the script. The Azure CLI
builds the local Dockerfile and creates or reuses the resource group, Container Apps environment,
Log Analytics workspace, and container registry. See Microsoft's
[`az containerapp up` deployment guide](https://learn.microsoft.com/en-us/azure/container-apps/containerapp-up).

After the script prints the public URL, open the Container App in Azure Portal and configure
**Environment variables and secrets**. Add `azure-openai-api-key` as a secret, then set
`AZURE_OPENAI_API_KEY` to that secret reference. Set `AZURE_OPENAI_ENDPOINT`,
`AZURE_CHAT_DEPLOYMENT`, `AZURE_EMBEDDING_DEPLOYMENT`, and `RETRIEVAL_BACKEND=auto` as environment
variables. If embeddings use another resource, add its key as a separate secret and configure
`AZURE_EMBEDDING_ENDPOINT` and `AZURE_EMBEDDING_API_KEY`. Set the three `COST_PER_MILLION_*` values
to the rates for the deployed models. Never put credentials in this script or the repository.
The app remains degraded until its required settings are present. Verify `/health`, `/`, and `/docs`
after saving the settings.

The currently deployed Azure instance is the public link above. It uses the existing Azure
Container Apps environment and Azure OpenAI chat and embedding deployments; the GitHub Actions
deployment described below has passed its deployment and smoke-check steps.

### GitHub Actions deployment

`.github/workflows/ci.yml` runs `make check` and builds the Docker image on pull requests and pushes
to `main`. `.github/workflows/cd.yml` runs only after CI succeeds for a push to `main` (or when
manually started from the `main` branch). It builds a `linux/amd64` image tagged with the commit
SHA, pushes it to Azure Container Registry, updates the Container App, and checks `/health`, `/`,
and `/docs`. The workflow keeps the Container App's model settings and secrets unchanged.

Configure the `supportTicketCopilot` GitHub repository with these Actions secrets:

- `AZURE_CLIENT_ID`
- `AZURE_TENANT_ID`
- `AZURE_SUBSCRIPTION_ID`

These identify a dedicated Entra application/service principal configured for GitHub Actions OIDC;
no client secret is stored in GitHub. Its federated credential trusts the `main` branch of this
repository, with issuer `https://token.actions.githubusercontent.com` and audience
`api://AzureADTokenExchange`. GitHub supports name-based or immutable repository-ID subjects; follow
the current [Azure OIDC setup guide](https://learn.microsoft.com/en-us/azure/developer/github/connect-from-azure-openid-connect)
and use the exact subject configured in Entra. The identity has `AcrPush` on the container registry
and `Container Apps Contributor` on this app, rather than broad resource-group access. Add these
repository Actions variables:

- `ACR_NAME`: registry name only, without `.azurecr.io` (the bootstrap script prints it when it can
  read it from the Container App configuration).
- `RESOURCE_GROUP`: the resource group containing the Container App and registry.
- `CONTAINER_APP`: `support-ticket-copilot`, unless you overrode the bootstrap default.

The registry must also be configured so the Container App can pull the image. Store the Azure OpenAI
API key only in the Container App's Azure secret store, not in GitHub Actions variables or workflow
files. Once the bootstrap and GitHub settings are ready, a successful push to `main` deploys the
tested commit automatically. GitHub Actions can also run the CD workflow manually from the
repository's Actions page.

Container Apps Consumption has monthly free grants for a portion of compute and requests, but
additional resources created for source builds (such as a registry and Log Analytics workspace)
can incur charges. Review the subscription's cost analysis after deployment and remove the resource
group when the demo is no longer needed. See Microsoft's
[Container Apps billing guide](https://learn.microsoft.com/en-us/azure/container-apps/billing).

Example request:

```sh
curl -X POST http://localhost:8000/triage \
  -H 'Content-Type: application/json' \
  -d '{"id":"T-1","subject":"Invoice missing","body":"I cannot download my invoice PDF","customer_tier":"pro"}'
```

`POST /reply` accepts the same ticket shape. Bodies are redacted first, then truncated at 20,000
characters; bodies above the 100,000 character hard limit receive HTTP 413. Empty bodies are
flagged, and an empty ticket receives human-review triage and an escalation reply. Low retrieval
confidence returns `answerable=false` with a fixed escalation template.

## Model provider

The default is `MODEL_BACKEND=azure_openai`. Keyword triage is not a runtime option. In your ignored
`.env`, set:

- `AZURE_OPENAI_ENDPOINT`: the endpoint shown for your Azure OpenAI resource, such as
  `https://your-resource-name.openai.azure.com`.
- `AZURE_CHAT_DEPLOYMENT`: the **deployment name** you created in Azure AI Foundry / Azure OpenAI.
  It may differ from the model family name. The existing `MODEL_NAME` alias remains supported.
- `AZURE_OPENAI_API_KEY`: an API key for that same resource. Do not commit it or paste it into
  tickets/logs. `MODEL_API_KEY` is reserved for OpenRouter and other compatible providers.
- `AZURE_EMBEDDING_DEPLOYMENT`: the Azure embedding deployment name. The existing
  `EMBEDDING_DEPLOYMENT` alias remains supported. The Azure chat endpoint/key can also be reused for embeddings. Set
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

Every model call uses a client protocol. Invalid schemas are retried once with the validation
error; bounded transport retries cover timeouts, 429 and 5xx. A content-filter response is not
retried. A whole-reply deadline and a shared semaphore bound model and embedding work. Cache keys
include redacted input, deployment, prompt version and KB index version; safe fallbacks are never
cached.

## Architecture and decisions

- `app/schemas.py` defines strict Pydantic response contracts, category/urgency enums and language normalization. The primary category is returned with deduplicated secondary categories.
- `app/models.py` uses prompt version `support-copilot-v3`. Billing explicitly includes SaaS payment refunds and credit status; a physical retail return is `other` only when it is clearly unrelated to the SaaS product. A regression test protects this distinction.
- `app/redaction.py` masks email addresses, phone-like strings and 13–19 digit card-like values before model or embedding calls. It uses stable request-local placeholders, rejects unknown placeholders, restores email/phone values only in the reply and masks cards to their last four digits. Detection is pattern-based, not a payment-card validation check.
- `app/retrieval.py` keeps every short article as one chunk and preserves the title and heading path in longer chunks. The 15 source articles range from 54 to 69 words (920 total); no KB padding or chunk-size tuning was used. A 520-word fixture verifies the longer-article splitter. Its current long-section split uses a 500-word maximum with 60-word overlap.
- `app/embeddings.py` provides an embedding interface and Azure adapter. For an Azure OpenAI resource, it batches chunk text through `{endpoint}/openai/v1/embeddings`, then keeps the vectors in memory and ranks ticket queries by cosine similarity. The deployment name is sent as `model`, as described in Microsoft's [Azure embeddings reference](https://learn.microsoft.com/en-us/rest/api/microsoft-foundry/azureopenai/embeddings). The older `*.services.ai.azure.com/models/embeddings` route is supported for existing Foundry endpoints, but Microsoft marks that route deprecated; use the Azure OpenAI v1 endpoint for new deployments ([migration guidance](https://learn.microsoft.com/en-us/rest/api/microsoftfoundry/model-inference/get-embeddings/get-embeddings?view=rest-microsoftfoundry-model-inference-2024-05-01-preview)).
- `RETRIEVAL_BACKEND=auto` uses BM25 plus Azure-generated vectors with reciprocal-rank fusion. The vectors are ranked by in-process cosine calculations over Python lists; this is not Azure AI Search. RRF orders results; answerability is gated using the minimum raw top-cosine score across the ticket's issue queries. The current threshold is `0.388193`, calibrated on the frozen development split for prompt `support-copilot-v3`; the report records zero false answers and five false escalations on that synthetic development data. The full evaluation still found false answers, so this threshold is a development calibration—not a guarantee.
- `make eval-retrieval` compares BM25 + TF-IDF, Azure cosine and RRF on the original labels and retrieval paraphrases. These synthetic comparisons are useful for debugging, not production quality claims.
- Triage writes an English search query per issue. BM25 searches those English queries; dense retrieval searches them plus the redacted original ticket. Replies are checked claim-by-claim for language and cite retrieved article IDs. Context is capped at two chunks per article.
- Reply generation receives the top four chunks by default. Model output separates factual claims and article IDs; the service rejects citations outside the retrieved set, deduplicates citations, and renders each claim with its article ID.
- `app/evaluation.py` evaluates the fixed development and holdout splits separately and across all tickets. It uses an Azure judge per factual claim against retrieved cited text; judge errors count as not evaluated. It writes a 15-claim human-review sample.
- Logs are JSON and include a request ID, status, latency, token counts, retries and safe error types. They do not include ticket text, prompts, replies, API keys or the PII mapping. The service echoes a valid `X-Request-ID`, otherwise it creates one.

## Data

No challenge zip was present, so the repository contains 15 synthetic KB articles, 60 synthetic
original tickets and labels, 30 retrieval paraphrases, six adversarial tickets, and 15 additional
edge-case tickets. Earlier work already used all 60 original labels, so its metrics are not holdout
results. `data/split_ids.json` now freezes a category-stratified 30/30 split of those labels.
Additional unanswerable, Spanish, Hindi, Hinglish, two-issue and long-body tickets are in separate
development (9) and holdout (6) files. All data is synthetic.

Across all 75 labeled tickets, categories are account 16, billing 15, bug 10, feature_request 10,
how_to 10 and other 14. Languages are English 68, Spanish 3, Hindi 2 and Hinglish (`hi-Latn`) 2;
the original 60 language values are inferred by the in-repo language detector because their labels
do not contain a language field. Five labels have no expected article (four development, one
holdout).

The offline adversarial tests demonstrate these outcomes:

| Case | Observed behavior |
|---|---|
| Direct action override, schema/delimiter attack, PII echo, Spanish injection, urgency/category manipulation, prompt/data exfiltration | Six saved adversarial tickets are run against fake clients. Tests assert safe schemas, escalation/action promises, redaction and citation boundaries; see `data/adversarial_tickets.jsonl` and `tests/test_adversarial.py`. |

## Evaluation

`make calibrate` sweeps the development tickets and added unanswerable development cases, reporting
false answers and false escalations; never tune on holdout. `make eval` calls the configured Azure
chat and embedding deployments with response caching disabled. It evaluates the frozen development
and holdout splits plus the edge-case sets, and reports category/urgency metrics, article-level
hit@1/3/5, escalation correctness, citation existence, per-claim Azure judge support, reply
language, fallbacks, content filters, average/p95 latency, tokens, and estimated cost.

### Latest full evaluation

Run on **2026-12-14** against the current Azure deployments, prompt version `support-copilot-v3`, and
the frozen development/holdout split. The 75 tickets include the 60 original synthetic labels and
15 synthetic edge cases. The threshold was calibrated using development data only:

| Split | Tickets | Category accuracy | Urgency accuracy | Retrieval hit@1 | Escalation correctness | Claim support (judge) | Reply language match | Estimated cost/ticket |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Development | 39 | 0.795 | 0.821 | 0.914 | 0.795 | 75/75 | 114/114 | $0.001212 |
| Holdout | 36 | 0.806 | 0.639 | 0.914 | 0.889 | 74/74 | 110/110 | $0.001366 |
| All | 75 | 0.800 | 0.733 | 0.914 | 0.840 | 149/149 | 224/224 | $0.001286 |

The judge marked all evaluated claims as supported and all citations existed in the retrieved set;
this is an automated judge result, not independent human verification. The main measured weaknesses
are urgency accuracy (0.639 holdout), category `other` recall (0.000 holdout), and 12 incorrect
answerability/escalation decisions across the 75 examples. Three model fallback events occurred.
The results are synthetic development evidence, not production quality estimates. Full per-class
metrics, confusion matrices, ticket IDs for the common errors, cost assumptions, and the 15-claim
human-review sample are in [eval_results.md](./eval_results.md).

### Retrieval comparison

The current synthetic retrieval comparison covers 60 original labels and 30 challenging
paraphrases. On the combined 90-ticket set:

| Method | Hit@1 | Hit@4 | MRR |
|---|---:|---:|---:|
| BM25 + TF-IDF | 0.878 | 0.967 | 0.916 |
| Azure embedding cosine | 0.900 | 0.989 | 0.936 |
| BM25 + Azure embeddings with RRF | 0.922 | 0.967 | 0.942 |

These are synthetic retrieval results, not an independent production estimate. See
[retrieval_comparison.md](./retrieval_comparison.md) for per-set results and ranking disagreements.
The current development calibration and threshold sweep are recorded in
[retrieval_calibration.md](./retrieval_calibration.md).

## Tests and static checks

The tests do not call a network service; a suite-wide socket blocker is enabled. They cover strict
schema retry/fallback, PII masking/restoration and false positives, unknown placeholders,
low-confidence escalation, prompt injection, cache isolation/versioning, duplicate and invented
citations, non-English claim checks, per-issue retrieval, input limits, deadlines, shared
concurrency, structured error logs and hand-computed metrics.

```sh
make check
```

## Known limitations

- Evaluation metrics are from synthetic data. The judge marked all 149 evaluated claims supported,
  but a human still needs to inspect the saved 15-claim sample; model-judge agreement is not proof
  of factual correctness.
- The calibrated `0.388193` threshold produced 12 answerability/escalation errors in the 75-ticket
  evaluation, including false answers for some out-of-KB cases. Improve out-of-KB calibration and
  expand reviewed examples before using this as a production quality claim.
- All articles and tickets are synthetic. Language detection is heuristic, and original ticket
  language labels are inferred rather than human-reviewed.
- Long-section chunking uses word boundaries and does not preserve Markdown lists or code blocks as
  indivisible units. The vector index and response cache are process-local; the index rebuilds on
  restart.
- PII detection is pattern-based and cannot identify every sensitive value. Redaction does not
  replace access controls or retention policies.
- The Azure judge may share model-family bias with the reply model. Judge errors count as not
  evaluated; the saved 15-claim sample still needs human review.
- Azure deployment, CI, CD, and CD smoke checks have succeeded. CI runs static checks and offline
  tests on Python 3.11; local static checks and tests were also run on Python 3.14. A clean-clone
  `make run` has not been verified.

