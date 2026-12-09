# Adaptive Deterministic RAG

An asynchronous FastAPI backend for bounded, multi-tenant retrieval-augmented generation. MongoDB
is the authoritative database and telemetry store; Qdrant is the read-only runtime retrieval index;
OpenAI is the default text and embedding provider; Cohere is the configured reranker.

The service deliberately keeps model intelligence inside deterministic boundaries. Models return
schema-validated suggestions and evaluations. Python code owns retries, security filters, budgets,
and terminal states.

## Current scope

- `POST /v1/rag/query` for conversational or standalone RAG queries.
- Dense and BM25 sparse Qdrant search, rank fusion, MongoDB authorization hydration, input-bounded
  Cohere reranking, structural context completion, bounded context packing, grounded generation, and
  parallel faithfulness/completeness evaluation.
- Follow-up detection and a pre-search check that preserves recognized identifiers and numeric
  constraints. Generation and evaluation use the caller's literal question on every attempt.
- Numbered citations that point only at verified sources.
- Four finite search tries: happy path, recall expansion, query recovery, and context isolation.
- One generation repair at most, then `COMPLETE`, `VERIFIED_PARTIAL`, or
  `INSUFFICIENT_EVIDENCE`.
- One retry for a transient provider failure, and fixed fallbacks when the rewrite, query
  embedding, rerank or query-recovery model fails.
- Request events and detailed RAG traces stored centrally in MongoDB.
- No production ingestion, document-mutation, or vector-write API.

Langfuse, agent modes, deep-research flows, recency scoring/decay, and multiple reranker providers
are intentionally **not implemented**. The ports and composition root leave room for them without
putting speculative code in the current runtime.

## Repository layout

| Path | Responsibility |
| --- | --- |
| `config/` | Committed stable defaults and the safe local overlay |
| `src/app.py` | FastAPI factory and lifespan |
| `src/server.py` | ASGI entrypoint and local runner |
| `src/container.py` | Startup-only provider resolution and dependency composition |
| `src/routes/` | HTTP transport, controllers, validators, and dependencies |
| `src/middleware/` | Concurrency-safe ASGI request context and request telemetry |
| `src/handlers/` | RAG orchestration and deterministic policy |
| `src/handlers/search_strategies/` | One module per bounded search try |
| `src/models/` | Domain models, request/response shapes, model output schemas, and trace records; imports no other application package |
| `src/services/` | Reusable application services and provider-facing protocols |
| `src/providers/` | OpenAI, Cohere, MongoDB and Qdrant adapters, the BM25 sparse encoder and the offline passage tokenizer |
| `src/managers/` | All normal runtime MongoDB and Qdrant operations |
| `src/db/` | Collection declarations, physical vector index naming, and idempotent startup initialization |
| `src/utils/` | Settings, prompts, logging, errors, provider retries, optional-stage fallbacks, concurrency helpers, shared word lists, and task-local request context |
| `scripts/seed_dummy_data.py` | The only dummy-data/vector writer; local development only |
| `scripts/smoke_live_providers.py` | One live call per provider operation; checks keys, models, and schemas |
| `scripts/prefetch_tokenizer.py` | Prepare the pinned vocabulary for offline evidence packing |
| `tests/` | Unit, boundary, concurrency, and in-memory Qdrant tests |
| `eval/` | Example offline evaluation fixtures: a golden question set and ranking-metric inputs |
| `docs/` | Architecture and dependency rules, and the adversarial review record |

Python modules use snake_case even where the conceptual folder name is “search strategies.”

## Request flow

```mermaid
flowchart TD
    A["FastAPI route + trusted identity"] --> B["QueryHandler port"]
    B --> C["Deterministic SearchHandler"]
    C --> D["Qdrant search + Mongo authorization"]
    D --> E["Rerank + bounded context"]
    E --> F["Generate + parallel evaluation"]
    F --> G["Complete, verified partial, or abstain"]
    C --> H["Mongo telemetry queue"]
```

Qdrant receives mandatory tenant, role, and active-version filters inside the vector manager.
MongoDB then rehydrates candidate content and independently rechecks tenant, ACL, deletion state,
and the authoritative current document version. Request metadata filters apply to hydrated seeds
before reranking and to structural neighbors before packing. Filter keys start with a letter and
contain only letters, digits, `_` and `-`. A request with any other key, including a dotted path,
is rejected as invalid. A hit that Qdrant matched but whose MongoDB metadata fails the filters is
dropped and counted in a `rag.retrieval.metadata_mismatch` event, which signals drift between the
two stores.

For each passage, packing charges the greater of its stored count and its locally measured size.
By default the measure is the full UTF-8 byte length. A deployment with a verified
`o200k_base` mapping can measure ordinary-text tokens instead. The same charge applies to the
document share and overall budget. An inflated stored count still limits admission.
The document-share limit applies when at least two documents each have a seed that fits the
overall budget. If the limit held passages back while budget remained, a second pass offers them
again in rank order without the share limit, still within the overall budget and the seed and
neighbor limits, so the share limit spreads the budget across documents without leaving it
unused. Setting `context.max_neighbors_per_seed` to zero skips
neighbor lookups.
The seed estimates its stored count as one per four characters, rounded up. Cohere has a separate
passage budget. The rest of the generation prompt is outside the evidence packing budget.

## Configuration model

Stable and safe values live in YAML. Secrets, external endpoints, and deployment selection come
from environment variables with no application prefix.

| Source | Examples |
| --- | --- |
| `config/default.yaml` | Models, candidate budgets, follow-up detection, policy bounds, timeouts, provider retries, collection alias, sparse encoder |
| `config/local.yaml` | Local-only overrides: `DEBUG` logging, trace accounting fields, and smaller telemetry queue and batch sizes |
| Environment / `.env` | API keys, OpenAI and Cohere base URLs, MongoDB URI, Qdrant URL/key, trusted-header secrets |
| Environment / `.env` | `APP_ENV`, `CONFIG_DIR`, and `TELEMETRY_HASH_KEY` |

`APP_ENV=local` loads `default.yaml` and then `local.yaml`. Other environments load only
`default.yaml`; no `dev.yaml` or `prod.yaml` is required. Unknown YAML keys fail startup so a typo
cannot silently select a default.

| Evidence packing setting | Default | Meaning |
| --- | --- | --- |
| `context.tokenizer_encoding` | `utf8_bytes` | Use the full UTF-8 byte length, or select `o200k_base` to count passage tokens offline. |
| `context.tokenizer_verified_for` | `null` | In tokenizer mode, set the exact `ai.generation_model` value whose encoding you verified. Keep this null in byte mode. |

Confirm the deployed generation model's encoding before enabling tokenizer mode. A model name
change requires updating the verification setting after checking the new deployment. Compare
required evidence coverage on held-out questions before enabling this mode in production.

| Cohere rerank setting | Default | Meaning |
| --- | --- | --- |
| `reranker.max_passage_utf8_bytes` | `2048` | Maximum UTF-8 bytes of text sent for one candidate. |
| `reranker.max_total_passage_utf8_bytes` | `65536` | Maximum sum of UTF-8 bytes across all candidate texts in one rerank call. |

Both limits are positive integers, and the total cannot be smaller than the per-passage limit.
The defaults give the 30-candidate happy path room for 2 KiB per candidate and let an 80-candidate
recall attempt send more short passages rather than a fixed number of documents. These are
application limits, not Cohere token limits or HTTP body limits: the query, JSON quoting and
escaping, and other request fields are not counted. The adapter submits prefixes in fusion order,
without splitting UTF-8 characters, and leaves unsent candidates available without a Cohere score
after the scored results. If nothing fits, it keeps the fusion order without making a call.
Generation still uses the full authorized chunks under its own packing rules. A lower cap can hide
matches near the end of a passage or leave some candidates unscored, so check answer quality before
lowering it. The byte budget does not predict Cohere's reported usage or charge.

| Conversation history setting | Default | Meaning |
| --- | --- | --- |
| `contextualization.write_history_provenance` | `true` | Save the evidence references a later turn needs before it can reuse this answer. |

Set it to `false` only while an instance that can't read enriched turns is still running. Saved
turns then keep the legacy message format, and later requests cannot reuse them as history. Once
an enriched turn is stored, roll back only to a version that can read it. Disabling new writes
leaves existing rows intact.

| Query intent setting | Default | Meaning |
| --- | --- | --- |
| `retrieval.query_drift_threshold` | `0.5` | Reject a rewrite when it drops a positive share of the literal question's content words at or above this threshold. |
| `telemetry.write_query_intent_fields` | `false` | Include the rewrite decision and proposed drift score in new request traces. Enable after all trace readers support these fields. |

After enabling enriched traces, use a compatible reader for rollbacks while those traces exist.

| Answer verification setting | Default | Meaning |
| --- | --- | --- |
| `policy.verify_answers` | `true` | Reject blank drafts, check every citation marker against the claim at its position, and record each attempt's outcome in traces. |

`policy.verify_answers` turns on the checks and their trace format together, because
an attempt rejected before judging has no verdicts to store in the old layout. Set it to `false`
only while a trace reader that doesn't accept the new attempt format is still deployed; answers
and traces then behave as before. Once traces in the new format exist, roll back only to a reader
that accepts attempts with an outcome and citation assessments.

| Trace accounting setting | Default | Meaning |
| --- | --- | --- |
| `telemetry.write_accounting_fields` | `false` | Store each provider call, whether the reported usage is complete, what the handler returned, and the returned document IDs in new request traces. |

Request totals always come from every provider call the request made, including calls of an attempt
that a failed judge or a cancellation cut short. `telemetry.write_accounting_fields` adds the
per-call records and the handler outcome to stored traces. A retried call has one record per try;
only the retry's record stores `retry_ordinal`, so a call that wasn't retried keeps the earlier
record layout. The failed first try has unknown usage, so a request with a retry reports partial
`usage_coverage`. While it is `false`, new MongoDB rows keep the previous top-level keys and
pending traces read the same way. `config/local.yaml` sets it to `true`. For other deployments,
upgrade every trace reader first, and after enabling it roll back only to a reader that accepts
these fields. A deployment that already writes them should upgrade its readers before its writers,
because an older reader can't read a trace with a retry.

| Provider retry setting | Default | Meaning |
| --- | --- | --- |
| `retries.max_retries` | `1` | Retries per provider call after a transient failure. `0` turns retries off; one is the most allowed. |
| `retries.backoff_seconds` | `0.25` | Wait before the retry when the provider didn't send `Retry-After`. |
| `retries.min_retry_seconds` | `1` | Skip the retry unless at least this much of the stage's time would be left after the wait. |

The application retries OpenAI, Cohere and Qdrant calls itself; the OpenAI client's own retries are
off. Only failures an immediate retry can clear count as transient: a connection failure other than
a timeout, 429 and 5xx. For OpenAI that follows its SDK's rule, which adds 408 and 409, honours an
`x-should-retry` response header and counts any transport error as a connection failure. For
Cohere it also includes 499. Timeouts, invalid responses and other errors are not retried. A retry
waits for the provider's `Retry-After` when it sends one, and starts only if at least
`retries.min_retry_seconds` of the stage's timer and of the attempt deadline would be left after
the wait, so a retry that starts late can still time out. MongoDB keeps its driver's own retries.
The local seed script runs outside any request budget and gives its OpenAI client
`retries.max_retries` SDK retries instead: at most one, none when it is `0`, and unlike the
application's retries these also retry timeouts.

`APP_ENV` defaults to `production` when unset, so a missing value fails closed. Production startup
rejects the placeholder `AUTH_SHARED_TOKEN`, `DEBUG_TOKEN`, and `TELEMETRY_HASH_KEY` values, and it
rejects any of the three that is shorter than 32 characters or equal to another of the three.
Production also requires `https://` for each endpoint that receives a credential: `OPENAI_BASE_URL`
when `OPENAI_API_KEY` is set, `COHERE_BASE_URL` when `COHERE_API_KEY` is set, and `QDRANT_URL` when
`QDRANT_API_KEY` is set. A `MONGODB_URI` that carries a username or password, or names an
`authMechanism`, must use TLS. The check reads the URI the way PyMongo does: option names are
case-insensitive, `ssl` is an alias of `tls`, values must be lowercase `true` or `false`, and a
`mongodb+srv://` URI uses TLS unless it sets `tls=false` or `ssl=false`. Other TLS options, such
as `tlsCAFile`, don't count as a request for TLS here, so set `tls=true` with them. No hostname is
resolved.
In every environment, startup rejects a URI whose options are invalid or conflicting, or that
repeats a TLS or authentication option, where the driver would warn and then drop or override a
value. Configuration errors name the setting but never print the URI or another secret.

The complete environment surface is:

```dotenv
# Unset APP_ENV means production.
APP_ENV=local
CONFIG_DIR=config
# Evidence packing is configured in YAML with context.tokenizer_encoding and context.tokenizer_verified_for.
# Cohere passage limits are configured in YAML with reranker.max_passage_utf8_bytes and reranker.max_total_passage_utf8_bytes.
# Conversation history writes are configured in YAML with contextualization.write_history_provenance.
# Query rewrite diagnostics are configured in YAML with telemetry.write_query_intent_fields.
# Answer verification is configured in YAML with policy.verify_answers.
# Trace accounting fields are configured in YAML with telemetry.write_accounting_fields.
# Provider retries are configured in YAML with retries.max_retries, retries.backoff_seconds and retries.min_retry_seconds.
OPENAI_API_KEY=
OPENAI_BASE_URL=
COHERE_API_KEY=
COHERE_BASE_URL=https://api.cohere.com
MONGODB_URI=mongodb://localhost:27017
QDRANT_URL=http://localhost:6333
QDRANT_API_KEY=
AUTH_SHARED_TOKEN=replace-this-auth-token
DEBUG_TOKEN=replace-this-debug-token
TELEMETRY_HASH_KEY=replace-this-telemetry-key
```

Model calls use OpenAI Structured Outputs in strict mode. The provider sends each output model's
schema with its defaults removed, because strict mode rejects `default`; the defaults still apply
when the application builds those models itself. `ai.reasoning_effort` maps a model name to the
reasoning effort sent with its calls (default: `gpt-5.6-luna: low`). Models not listed use the
provider default. Reasoning tokens count against `ai.max_output_tokens`.

There is no model-price table. Traces record provider-reported token usage and provider request IDs
from API responses. They do not invent a dollar cost when a provider response does not contain one.

## Local development

Requirements: `uv`, Docker Compose, and Python 3.13.9. Run these steps in order.

1. Install dependencies and create `.env`:

   ```bash
   uv python install 3.13.9
   uv sync --frozen --all-groups
   uv run --frozen python -m scripts.prefetch_tokenizer
   cp .env.example .env
   ```

   The prefetch command prepares the local vocabulary used by tokenizer mode and its tests.
   Run it once after installing dependencies on a clean checkout. CI and the Docker build run
   the same command. Byte-mode startup needs no vocabulary. Tokenizer-mode startup requires
   a valid local copy and fails if it is missing or corrupt.

   Add valid OpenAI and Cohere keys and replace the placeholder `AUTH_SHARED_TOKEN`, `DEBUG_TOKEN`,
   and `TELEMETRY_HASH_KEY` values. `.env.example` sets `APP_ENV=local`, which the seed script
   requires.

2. Confirm that your keys can reach every configured model. The script makes one live call per
   operation (embedding, rerank, follow-up detection, contextualization, query recovery, generation,
   and both evaluators), prints one line each, and exits non-zero if any fails. It needs no
   database.

   ```bash
   PYTHONPATH=src uv run --frozen python scripts/smoke_live_providers.py
   ```

3. Start the backing stores:

   ```bash
   docker compose up -d mongo qdrant
   ```

4. Seed the local handbook (see [Local dummy seed](#local-dummy-seed)). Until this runs, the index
   is empty and every query ends in `INSUFFICIENT_EVIDENCE`.

   ```bash
   PYTHONPATH=src uv run --frozen python scripts/seed_dummy_data.py \
     --tenant-id local-tenant --user-id local-admin
   ```

5. Start the API on the host:

   ```bash
   uv run --frozen uvicorn server:app --app-dir src --host 0.0.0.0 --port 8000
   ```

   Or run the API in Docker as well. The compose file sets `APP_ENV=local` and points the API at the
   `mongo` and `qdrant` services; the seed from step 4 is already in their volumes.

   ```bash
   docker compose up --build
   ```

6. Send the [example query](#routes). The seed grants the `reader` and `administrator` roles in
   `local-tenant`, which matches the example headers. OpenAPI is available at
   `http://localhost:8000/docs`.

If the first run fails:

| Symptom | Cause and fix |
| --- | --- |
| A smoke-test line shows `FAIL` | The key cannot use that model, or the model rejects the configured reasoning effort. Change the model, or remove it from `ai.reasoning_effort`. |
| Startup reports that `adaptive_rag_chunks` uses the legacy layout | A collection from an older version has the alias name. Delete it (or the `qdrant-data` volume) and seed again. |
| Startup reports that the alias points to another collection | The embedding model, dimension, sparse settings, or vector names changed. The seed script runs the same check, so delete the alias first (locally, deleting the `qdrant-data` volume also works), then seed again; it creates the new physical collection and points the alias at it. See [Retrieval index](#retrieval-index). |
| Startup reports that the alias does not exist | Only `APP_ENV=local` creates an empty index. In any other environment, build the physical collection the message names and point the alias at it before starting the API. |
| Every answer is `INSUFFICIENT_EVIDENCE` | The index is empty, or the request's tenant or roles do not match the seeded document. |

## Routes

| Method and path | Authentication | Purpose |
| --- | --- | --- |
| `GET /health/live` | None | Process liveness |
| `GET /health/ready` | None | MongoDB and Qdrant readiness |
| `POST /v1/rag/query` | Trusted identity | Run bounded RAG |
| `GET /v1/rag/requests/{request_id}/trace` | Trusted identity + debug token | Read a trace as its owner or a tenant administrator |

The trusted-header adapter expects:

| Header | Meaning |
| --- | --- |
| `X-Auth-Token` | Gateway-to-service shared secret |
| `X-Tenant-ID` | Tenant authorization boundary |
| `X-User-ID` | Audited caller and conversation owner |
| `X-Roles` | Comma-separated document roles |
| `X-Debug-Token` | Additional secret for trace access |

A trusted reverse proxy must authenticate the caller, strip client-supplied identity headers, and
inject these values. Replace this adapter with verified OIDC/JWT authentication before exposing the
service directly to untrusted clients.

Example query. Put your own `AUTH_SHARED_TOKEN` value in `X-Auth-Token`:

```bash
curl -sS http://localhost:8000/v1/rag/query \
  -H 'X-Auth-Token: replace-this-auth-token' \
  -H 'X-Tenant-ID: local-tenant' \
  -H 'X-User-ID: local-user' \
  -H 'X-Roles: reader' \
  -H 'Content-Type: application/json' \
  -d '{"conversation_id":"demo","message":"How does deterministic search stop?"}'
```

## Local dummy seed

Production source contains no vector write operation. The sole writer is the fixed, idempotent
local seed script, and it refuses to run unless `APP_ENV=local`. There is no HTTP seed route. Run it
directly, as in step 4 of [Local development](#local-development).

It creates the physical collection and alias when they are missing, writes dense embeddings and
BM25 sparse vectors, and links chunks in sequence. It uses the same encoder settings as the API, so
both resolve to the same physical collection.

Seeding the handbook again is safe. The first seed creates one document, one version, two chunks
and two points, then advances the tenant's `system_state.corpus_version` by one. A repeat keeps
the same IDs and creation times and leaves `corpus_version` alone, but it restores any missing
rows or points, embedding only the missing passages. An interrupted seed resumes on the next run
and is counted once, as are two runs started together. The tenant's `system_state.local_seed`
records a fingerprint of the handbook content and whether its seed completed. Before writing
anything, the script refuses records under the handbook's fixed IDs that hold other content, and
a seed record for different content.

A handbook seeded by an older version of the script left no completion record. If its records
exist and the tenant already has a `corpus_version`, the script can't tell whether that seed was
counted, so it stops and asks. Rerun with `--legacy-counter adopt` if it was counted (the counter
stays as it is) or `--legacy-counter count` if it was interrupted (the counter advances once). The
choice is stored with the completion record. The script still prints the document ID, version ID
and number of chunks indexed.

## Retrieval index

Queries address `vector_store.collection_alias` (default `adaptive_rag_chunks`), not a physical
collection. The alias targets `<alias>__<digest>`, where the digest hashes the encoder fingerprint,
cosine distance, IDF modifier, vector names, and dense dimension. Changing the embedding model,
dimension, sparse settings, or vector names therefore creates a new physical collection instead of
mixing incompatible vectors.

Sparse vectors are BM25 term weights hashed into `vector_store.sparse.hash_space`. Qdrant applies IDF
at query time, so the sparse vector configuration must request the IDF modifier.

Startup validates the physical collection (dense size and distance, sparse vector name, IDF
modifier). With `APP_ENV=local` it creates a missing physical collection and attaches the alias
only after validation. In any other environment a missing alias stops startup instead of leaving
the API ready over an empty index; the indexer builds the collection and attaches the alias.
Startup also fails when the alias targets another collection, or when a legacy collection uses the
alias name. Both errors name the migration: reindex into the new physical collection, then switch
the alias.

## Answers and conversational queries

With a `conversation_id`, the service stores the user message and the assistant answer together.
The stored answer preserves partial-answer disclosures and ordinary Markdown, but not citation
markers: every marker is removed from the stored copy. The service reads history only when
`contextualization.enabled` is true. It walks recent complete pairs for the same tenant, user and
conversation, stopping at the first pair whose evidence it cannot verify against current access,
document versions, passage content and request filters. Legacy turns remain stored. They cannot
supply model input. With legacy-format writes enabled, newly saved turns also lack reusable
provenance.

The follow-up detector sees only the authorized tail. The rewriter selects relevant and recent
messages from that same window. Each stage has a hard `max_context_characters` limit on the sum
of its Unicode `role: content` strings. An oversized newest message contributes its role and a
suffix of its text. The current question, JSON escaping and fixed prompt envelope are separate.
A detector timeout can use only this already authorized and bounded history.

Before retrieval, the service checks the proposed standalone question against the caller's words.
For example, “What about the second one?” can resolve to a named process from the authorized
history. A rewrite that changes `P17` to `P18`, July 21st to July 22nd, or `500 MB/s` to
`500 MB` falls back to the literal question, even when it keeps every other word.
The check keeps limits with their fields, years with their dates, and the original spelling
of each named JSON key. A rewrite can reorder those terms while preserving their meaning.
A rejected rewrite's entities, constraints and conversation facts are
discarded. Generation, repair and both judges receive the literal question as the answer target
and the accepted question to resolve references. Query-recovery variants are for search only.

Answers cite evidence with numbered markers such as `[1]` or `[1, 2]`. `citations` lists each cited
passage once, numbered by first appearance. Markers that do not refer to verified evidence are
removed. Setting `answers.inline_citations: false` removes all markers and returns no citations.
The generator's own markers may separate labels with commas, semicolons or "and", or give a range
such as `[E1-E3]`; the checks and the rendering read all of these the same way, and `E01` is `E1`.
A range wider than the citation limit fails the citation check.

With `policy.verify_answers` enabled, a draft with no letter or digit outside its markers, such as
one holding only markers, punctuation or Markdown symbols, skips both judges. It cannot become a
partial answer, and the policy moves to the next unused strategy. A short answer such as `No [E1].`
still counts. The faithfulness judge receives a table of every marker in the draft, up to 32, with
its position and claimed labels. It returns one assessment per marker. An answer passes only when
every marker's labels all support the claim at that position and no material claim lacks a citation.
Swapped, partly wrong or missing citations fail, and the single repair receives the same table to
correct them. A draft with more than 32 markers, or more than 32 labels in one marker, is rejected
without judging. `COMPLETE` also needs at least one named requirement, and every answered
requirement must cite packed evidence. A judge that reports `COMPLETE` without that fails the
attempt as missing retrieval evidence, and the policy moves to the next unused strategy. The cited
chunks become the answer's sources. Judge quality still limits how well this catches a wrong but
plausible citation.

Before delivery, MongoDB rechecks every packed passage from the selected answer, including
uncited passages, and the evidence inherited from history. History is inherited only when it
reached the answer: through an accepted rewrite, or through conversation facts in the prompts of
an attempt that didn't isolate them. A question answered as asked starts a new chain of evidence,
so its saved turn depends only on its own passages.
If a passage is missing, loses eligibility, or changes its model-visible content,
the API returns `INSUFFICIENT_EVIDENCE` with the literal question as unanswered and empty sources
and citations. A conversation turn stores the abstention, and a `rag.evidence.withdrawn` event
records the reason and the status that was selected. A final store failure remains an error.

A failed request returns a JSON `error` code. `REQUEST_DEADLINE_EXCEEDED` (504) means the attempt
deadline expired before any strategy finished, or the request deadline expired during the final
checks. When the attempt deadline expires after at least one strategy finished without a verified
answer, the response is the standard abstention with `metadata.degraded` set and the last
finished strategy in `metadata.strategy`. `OPERATION_TIMEOUT` (504) means a
stage timer expired, or an upstream client's own timeout did: an OpenAI or Cohere call, a Qdrant
request, or a MongoDB operation, including server selection. Any other provider or store failure
is `SERVICE_UNAVAILABLE` (503), including a transient failure whose retry also failed or didn't
fit and a Qdrant rate limit. `GET /health/ready` reports a failed or timed-out dependency as
503.
Partial answers end with a verification disclosure that lists the unanswered requirements. The
completeness judge writes that list, and it reaches the caller unverified, so it is quoted only
when each requirement is a run of consecutive words from the caller's own question, ignoring case
and punctuation. A requirement that adds a number, a negation or any other word, or that comes
only from the accepted rewrite, is not quoted.
Otherwise the disclosure reads "I could not verify every part of this question from the available
sources." and `unanswered_requirements` holds the literal question.
`metadata.degraded` is true when the attempt deadline, a stage or client timeout, or an
infrastructure failure ended the attempts and an earlier verified partial answer was returned
instead, or when the attempt deadline ended them after a finished strategy and the standard
abstention was returned.

Optional stages fall back instead of failing the request when they time out or their provider
fails after its retry. A failed rewrite answers the literal question, a failed query embedding
searches with the sparse terms alone, and a failed rerank keeps the fusion order. When the
query-recovery model fails, that strategy counts as tried and the next one runs. A query variant
whose search times out or fails transiently is left out of the merge, unless every variant
failed. MongoDB, the other searches, generation and the judges have no fallback. A fallback
doesn't set `metadata.degraded`. Each one emits a `rag.stage.fallback` event with the stage,
the reason (`timeout`, `transient` or `failed`) and the strategy.

## Startup and observability

The FastAPI lifespan owns all shared asynchronous clients. Startup concurrently initializes the
two independent stores, creates missing MongoDB collections, ensures all MongoDB indexes and TTLs,
ensures the Qdrant payload indexes, and rejects an incompatible existing vector schema. With
`APP_ENV=local` it also creates the physical Qdrant collection and the alias when absent; in any
other environment a missing alias stops startup. A longer `mongodb.trace_retention_days` or
`telemetry_retention_days` is applied to the existing TTL index on the next startup with
`collMod`, which needs a role beyond `readWrite` (such as `dbAdmin`) on the database. A shorter one
stops startup, because lowering a TTL deletes stored records; apply it by hand with `collMod`.

One bounded telemetry service captures HTTP events, RAG attempt events, errors, provider usage, and
detailed request traces. Its sink is a small protocol; MongoDB is the only implementation today.
Writes are batched off the response path, queued traces remain readable in-process, and shutdown
drains the queue within `telemetry.shutdown_timeout_seconds` before the external clients close.

Persistence stays best effort, bounded and off the response path. Traces are written before
routine events, and a trace that needs the last free queue slot evicts the newest waiting event.
Each trace is an insert-only upsert keyed by tenant and request ID, so a batch that failed
part-way through on a transient store error is retried once with the same records; a stored
trace that differs from the retried one is reported as a conflict and left unchanged. Permanent
failures are not retried. Shutdown spends one `telemetry.shutdown_timeout_seconds` budget on
draining, the retry and cancellation, and refuses new traces once it begins. Dropped events and
traces, retries, failed batches and traces abandoned at shutdown are logged with their request
IDs and counted in the service's `delivery_counts`. A trace can still be lost if the process
dies or the store stays unavailable past the retry.

Trace text follows `telemetry.content_mode`. `redacted` (the default) stores lengths and
HMAC-SHA256 digests keyed by `TELEMETRY_HASH_KEY`, `metadata_only` stores lengths only, and `full`
stores text. Application logs are structured JSON on stderr, and an unexpected error is logged once
unless it happens after the response has started. A logged exception shows the exception types and
frame locations of its whole cause chain and of any task-group members, never their messages,
source lines or locals, since a message can quote a rejected record or a provider reply. In a
single uvicorn process, uvicorn's startup and access logs are JSON too; the supervisor that
`--reload` or `--workers` starts logs in plain text. Access logs include the client address and the request path with its query string. Queue
saturation and sink failures are logged there
with the affected request IDs. OpenTelemetry is not used.

## Extension boundaries

- Routes depend on `QueryHandler`, not `SearchHandler`; another explicitly selected query mode can
  be composed later without rewriting transport code.
- Search tries implement `SearchStrategy` and are registered once in a finite registry.
- Model, embedding, vector search, reranker, repository, conversation, and telemetry dependencies
  are narrow `Protocol` ports.
- `container.py` is the only composition root and the only place that selects concrete providers.
- Ranking and context construction are separate services, leaving a focused seam for future scoring
  policies without adding recency behavior now.

## Quality gates

On a clean checkout, run the vocabulary prefetch command from local development before pytest.
The tokenizer tests use the local file and block network access during their offline checks.

```bash
uv lock --check
uv run ruff format --check src scripts tests
uv run ruff check src scripts tests
uv run mypy
uv run pytest --cov --cov-report=term-missing
uv pip check
```

CI (`.github/workflows/ci.yml`) runs the first five on every push and pull request, with ruff over
the whole repository. Run `uv pip check` locally; CI does not.

See [docs/architecture.md](docs/architecture.md) for dependency rules and
[docs/adversarial-review.md](docs/adversarial-review.md) for the completed review loop.
