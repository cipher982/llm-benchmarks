# LLM Benchmarks API Service

Benchmark runner that calls LLM APIs and measures performance. Deployed as two instances:
- **clifford** (VPS): OpenRouter (every non-Bedrock provider is measured as an OpenRouter endpoint)
- **EC2**: Bedrock only (uses IAM role)

---

## Operating model

**This site is meant to run itself.** The goal is a living system maintained by
AI agents, not by David. He used to hand-curate the model catalogue; that is
being retired because current models can do it continuously and cheaply.

- **Gate on reversibility, not uncertainty.** Enabling or disabling a model,
  requeuing jobs, redeploying — reversible and logged. Do them without asking.
  **Concurrency and cadence are excluded** — see the spend rule below.
- **Spend inference, not human attention.** Ambiguity is resolved with more
  model calls, not a review queue. This covers one-off calls to settle a
  question; it does not cover raising the standing measurement rate.
- **Never build a queue that waits on David.** Routing low confidence to
  "human review" is a design failure.
- **Leave a trail.** Every mutation carries a reason and timestamp so a later
  agent can audit and reverse it.
- **Escalate only for** spending money and destroying published history — and
  even then, notify and continue with everything else.

Full context: `~/git/llmbench/AGENTS.md`. Roadmap: `docs/platform-plan.md`.

---

## DO NOT INCREASE SPEND RATE

**Hard owner constraint, 2026-08-18. This overrides the "do it without asking"
clauses above.** The budget for this site is a few dollars a day. Concurrency
and cadence are not routine reversible changes — they set a recurring bill.

The knobs are **not in this repo**. They are in the deployment compose:
`~/git/me/domains/mytech/infrastructure/manual-apps/llm-bench-dashboard/compose.yaml`

| Knob | Now | What it does |
|---|---|---|
| Endpoint hot tier | 8+ providers, one endpoint every 3h | Frequently refreshes models with broad provider adoption |
| Endpoint medium tier | 3–7 providers, one endpoint every 24h | Daily model-page refresh |
| Endpoint long tier | 1–2 providers, one endpoint every 96h | Bounds long-tail spend |
| `FRESH_MINUTES` | `5760` (4 days) | Fallback for direct providers and OpenRouter models without endpoints |
| `BENCHMARK_MAX_COST_PER_RUN_USD` | `0.005` | Ceiling on one run, not the average |
| `OPENROUTER_CONCURRENCY` / `BENCHMARK_CONCURRENCY_OPENROUTER` | `4` | Burst ceiling only — how fast due work drains |

Provider count is the popularity proxy, but a tier opportunity benchmarks only
the oldest endpoint for that model. Sweeping every provider at the faster tier
would make popular-model cost grow twice: more providers times more frequent
sweeps. Models with admitted endpoints do not also receive an unpinned
model-level job.

Measured 2026-09-01: 237 endpoint models (792 endpoints) plus 30 OpenRouter
models without endpoints. The default tiers schedule 314.5 requests/day:

```
25 hot models * 8 opportunities/day   = 200
72 medium models * 1 opportunity/day  =  72
140 long models / 4 days              =  35
30 models without endpoints / 4 days =   7.5
```

At the measured **$0.00301/run**, that is **$0.95/day or $28.81/month**.
The dedicated key has a separate $30 monthly hard cap.

**Before changing any knob, compute the new $/day and put the number in the
commit message.** A change whose cost was never calculated is not reversible in
practice; it is an open-ended charge that surfaces on a bill days later.

**Growing the catalogue is a spend change too.** A newly admitted model adds
one opportunity stream at its provider-count tier. Adding a provider to an
existing model lengthens that provider rotation and may promote the model into
a faster tier; it does not turn one opportunity into a full endpoint sweep.

**What this costs, honestly.** A hot model page changes every three hours, but
its individual provider rows rotate: every 1–4.25 days for the current 8–34
provider range. Medium provider rows revisit every 3–7 days; long-tail rows
every 4–8 days. The publication confidence tiers therefore mature at different
rates. The budget wins until the owner says otherwise; do not replace rotation
with full sweeps or speed up the tiers without recalculating spend.

---

## Repository Structure

**Parent directory structure:**
```
~/git/llmbench/
├── llm-benchmarks/           # THIS REPO - Benchmark runner
└── llm-benchmarks-dashboard/ # Separate repo - Next.js dashboard
```

Always `cd` into the specific subdirectory before git operations.

**Key files:**
- `api/llm_bench/scheduler/` - Mongo-backed scheduler, queue, worker, health, and process-isolated runner
- `api/bench_simple_runner.py` - Bedrock/remote HTTP-ingest runner
- `api/llm_bench/cloud/providers/` - `openrouter` (clifford) and `bedrock` (EC2). The direct-provider modules were deleted 2026-11-11; all other providers reach the site through OpenRouter endpoints
- `api/llm_bench/models_db.py` - Loads enabled models from MongoDB
- `TROUBLESHOOTING.md` - Error patterns and solutions

---

## Architecture

### Two Runners

| Instance | Providers | Why Separate |
|----------|-----------|--------------|
| **clifford** | openrouter | Mongo-backed scheduler with isolated provider worker lanes; every non-Bedrock provider is an OpenRouter endpoint |
| **EC2** | bedrock | Needs AWS IAM role + MongoDB via HTTP bridge |

**HTTP Ingest Bridge:** EC2 POSTs results to `https://bench-ingest.drose.io` (on clifford), which writes to MongoDB. `bench-ingest` is a manual app, not a Coolify app: tracked deploy state is in `~/git/me/domains/mytech/infrastructure/manual-apps/bench-ingest/`, runtime secrets are on clifford at `/etc/estate/stacks/bench-ingest/.env.secrets` (the older `/home/drose/manual-apps/bench-ingest/` layout is unused), and deploys use `~/git/me/domains/mytech/bin/manual-app deploy bench-ingest --repo-dir ~/git/llmbench/bench-ingest`.

**Configuration:** clifford scheduler config lives in the tracked manual-app compose at `~/git/me/domains/mytech/infrastructure/manual-apps/llm-bench-dashboard/compose.yaml` — not in this repo's `docker-compose.yml`, which is not what runs in production. `bench-ingest` config/secrets live in the manual-app remote `.env.secrets`. The RND Bedrock runner loads `/etc/bedrock-bench/runner.env`, but its model worklist comes from `bench-ingest` `/runner-config`, not from a static env var.

---

## MongoDB

**Connection:** Use the service env on clifford; do not ask the user for `MONGODB_URI`. The RND Bedrock runner must never receive MongoDB credentials.

**Credentials (rotated 2026-11-11):** `mongod` runs on clifford (systemd, auth on, port 27017 open only to tailnet, Docker and private ranges). The canonical values are in Infisical `ops-infra/prod`: `LLM_BENCH_MONGO_WRITER_PASSWORD` and `LLM_BENCH_MONGO_WRITER_URI` (user `writer`, role `readWrite` on `llm-bench`), plus `CLIFFORD_MONGO_ADMIN_PASSWORD` (user `admin` in `admin`, role `root`). The writer URI lives in these consumers, and all of them must change together: `/home/drose/manual-apps/llm-bench-dashboard/.env.service` and `.env.dashboard`, `/etc/estate/stacks/bench-ingest/.env.secrets`, `/etc/llm-benchmarks/health-check.env`, and `/srv/services/sauron/state/secrets.env` (`LLM_BENCH_MONGODB_URI`, also read by the Kopia Mongo export). Rotate with the admin user via `db.getSiblingDB("llm-bench").updateUser("writer", {pwd: ...})`, rewrite those files, then recreate the containers (`docker compose ... up -d --no-build`) and restart `sauron`.

**Key collections:**
- `models` - Enabled models (provider, model_id, enabled, deprecated)
- `bench_jobs` - Scheduler queue
- `bench_model_health` - Authoritative freshness/error state
- `metrics_cloud_v2` - Successful runs (run_ts, tokens_per_second)
- `errors_cloud` - Failed runs (ts, message, stage)
- `provider_catalog` - Models discovered from provider APIs (managed by Sauron)

**Quick commands:**
```bash
# Check errors (last 24h)
mongosh "$MONGODB_URI" --eval "db.errors_cloud.aggregate([{\$match: {ts: {\$gte: new Date(Date.now()-86400000)}}}, {\$group: {_id: '\$provider', count: {\$sum: 1}}}])"

# List enabled models
mongosh "$MONGODB_URI" --eval "db.models.find({enabled: true}, {provider: 1, model_id: 1})"

# Disable a model
mongosh "$MONGODB_URI" --eval "db.models.updateOne({provider: 'X', model_id: 'Y'}, {\$set: {enabled: false, disabled_reason: 'Reason', disabled_at: new Date()}})"
```

---

## Common Issues

| Symptom | Quick Fix |
|---------|-----------|
| Bedrock `ProfileNotFound: zh-ml-mlengineer` | Remove stale `AWS_PROFILE` from clifford env vars; Bedrock runs on the RND EC2 instance only |
| `output_tokens not within 10%` on a Bedrock row | Bedrock uses `strict_pm10`; OpenRouter rows use `visible_nonzero` |

**Full troubleshooting:** See `TROUBLESHOOTING.md`

---

## Deployment

**clifford (manual-app).** Coolify was retired from personal infra on 2026-06-26.
This one command builds and deploys both the dashboard and the runner:
```bash
cd ~/git/llmbench && ~/git/me/domains/mytech/bin/manual-app deploy llm-bench-dashboard
```
The deploy gates on the commit being pushed to `origin/main`. Leave out
`--repo-dir`: `~/git/llmbench` is a plain folder holding two repos, and since
2026-11-23 manual-app fails on it with "not a git repository" when the flag is
passed. Run it on cinder; the pre-deploy `next build` needs the dashboard's
`node_modules`, which cube-ws does not have.

**RND EC2 Bedrock runner (via AWS SSM):**
```bash
aws sso login --profile zh-marketing-preprod-engineer
aws ssm start-session --target i-056bc81c58a387657 --region us-east-1 --profile zh-marketing-preprod-engineer
```

**Logs:**
```bash
ssh clifford 'docker logs -f llm-bench-api-service'   # fixed name, no hash suffix
```

---

## Adding/Disabling Models

**Critical rules:**
- **Bedrock:** Use `us.anthropic.*` / `us.meta.*` prefixes (not `anthropic.*` / `meta.*`)
- **Bedrock display/canonical names:** never include date/timestamp checkpoint suffixes; keep one enabled alias per display model (no duplicate `claude-opus-4.6` rows from regional/global/date variants).
- **Bedrock runner config:** enable/disable models in MongoDB `models`; production does not use `BENCHMARK_MODELS` except with the explicit emergency `BENCHMARK_MODELS_OVERRIDE=1`.
- **OpenRouter:** use provider-reported usage tokens; streamed text chunks can omit hidden/reasoning tokens
- **Bedrock ingest bridge:** `bench-ingest.drose.io` must preserve additive metric fields; schema-v2 runner fields are lost if the bridge rejects or ignores extras.
- **The benchmark surface is any endpoint that takes a query and returns text.**
  That includes guard, moderation, router and compound models — a user asking
  "how fast is Llama Guard" is asking a real question, and latency on a
  classifier is useful information. Do not disable a text-returning model for
  being the "wrong kind" of model.
  Only genuinely non-text endpoints are out: embeddings, TTS, transcription,
  image and video. Do not detect those by name pattern — two passes of that
  still let through `veo`, `kling`, `vidu`, `ideogram`, `parakeet`. A real call
  is the reliable classifier, because a non-text model cannot return text
  tokens at a measurable rate.
- **Provider `/models` does not tell you what is benchmarkable.** Together
  lists dedicated-endpoint-only models with normal pricing and `type: "chat"`,
  and its `running` field is `false` for all 274 models including working ones.
  Only a live call distinguishes them.

**Commands:**
```bash
# Add
mongosh "$MONGODB_URI" --eval "db.models.insertOne({provider: 'openai', model_id: 'gpt-4o', enabled: true, created_at: new Date()})"

# Disable (record a class so a recoverable reason gets a recheck date)
mongosh "$MONGODB_URI" --eval "db.models.updateOne({provider: 'X', model_id: 'Y'}, {\$set: {enabled: false, disabled_class: 'hard_model', disabled_reason: 'Endpoint 404s', disabled_at: new Date()}})"
```

---

## Provider Discovery

**Sauron job:** `llm-bench-provider-discovery` (07:00 UTC daily)

Fetches models from provider APIs → stores in `provider_catalog`. Email
reporting is disabled in `run()`; the agent digest owns notification.

This job was registered `enabled=False` from ~2026-04-29 to 2026-08-04, so
`provider_catalog` silently went three months stale while still looking like a
live source. A disabled Sauron job is indistinguishable from a healthy one —
check `curl http://127.0.0.1:8876/jobs` on clifford before trusting it.

**Providers:** Groq, Together, Cerebras, OpenAI, Anthropic, Fireworks, DeepInfra

**Check catalog:**
```bash
ssh clifford 'mongosh "$MONGODB_URI" --quiet --eval "db.provider_catalog.aggregate([{\$group: {_id: \"\$provider\", count: {\$sum: 1}}}])"'
```

---

## Related Docs

- **Detailed troubleshooting:** `TROUBLESHOOTING.md` (create if complex patterns emerge)
- **Cross-repo context + operating model:** `~/git/llmbench/AGENTS.md`
- **Roadmap and open questions:** `docs/platform-plan.md`
- **Dashboard:** `~/git/llmbench/llm-benchmarks-dashboard/backend/`
- **Sauron:** `~/git/sauron/AGENTS.md`

---

## Agent learnings

Format: `- (YYYY-MM-DD) [category] Insight.`
Categories: `gotcha`, `pattern`, `deploy`, `perf`, `data`.

- (2026-08-04) [gotcha] `log_mongo` copies only keys listed in
  `OPTIONAL_METRIC_FIELDS`. A new metric field set by the runner is silently
  dropped unless it is added there too — 92 rows were written carrying none of
  a new provenance contract. Tests that mock the writer cannot see this; assert
  against `_optional_metric_fields` output instead.
- (2026-08-04) [pattern] Verify an invariant by running it against production
  before trusting it. Of the first three findings, two were the check being
  wrong: queue-age measured `created_at` and read normal exponential backoff as
  stalls, and a terminal-reason check fired on 466 correctly-dead models
  including a provider whose API shut down in 2024.
- (2026-08-04) [gotcha] Sauron's control API needs `X-Sauron-Control-Token`
  (not `X-Control-Token`); the value is `SAURON_CONTROL_TOKEN` in Infisical.
  Sauron has no docker CLI, so a job cannot `docker exec` into a container —
  jobs reach llm-bench through Mongo only.
- (2026-08-04) [gotcha] Do not guess OpenRouter model IDs from memory —
  `openai/gpt-5.3-mini` was invented and every call 400'd. List them first:
  `curl -s https://openrouter.ai/api/v1/models -H "Authorization: Bearer $KEY"`.
  `openai/gpt-5.6-luna` honours `response_format: json_object`; the identity
  normalizer uses it.
- (2026-08-04) [data] The publication pipeline groups by
  `(providerCanonical, display_name)`, so two providers share a chart line only
  when their display names match exactly. `claude-haiku-4.5` vs
  `claude-haiku-4-5` split a three-provider model into two lines. Unifying
  names within a derived identity group took 3+ provider lines from 3 to 6.
  Two guards matter: only unify across providers, and never rename onto a name
  the same provider already publishes — both merge deployments instead of
  adding a provider.
- (2026-08-05) [gotcha] A bounded list is a coverage leak when the bound is
  applied to *which* items are considered rather than how much work one pass
  creates. `scheduler_pass` sliced each provider's models at `--limit` (100);
  DeepInfra had 112, so the same twelve were never scheduled — no error, no
  dead letter, nothing disabled — and one more fell off every time admission
  added a model. Cap the work, order by staleness, never slice the population.
- (2026-08-05) [pattern] A permanently red check is as useless as no check.
  The staleness horizon multiplied the invariant loop's cadence (how often we
  look) instead of the measurement period (how often a model's turn comes
  around, measured at 45 min), so thirteen healthy models were reported starved
  on every run. Measure the real period before setting a threshold against it.
- (2026-08-05) [data] `unknown` was carrying three verdicts: deleted models,
  dedicated-endpoint refusals (Together/Fireworks answer 400, not 404), and
  reasoning models that spend the whole 64-token budget before emitting
  anything visible. The last is not a failure — it is the profile failing to
  measure the model — and is now `budget_exhausted`, terminal without
  quarantine. `llm_error_classifier.py` has no caller anywhere, so nothing ever
  resolves what is left in `unknown`.
- (2026-11-27) [gotcha] A spend-neutral redistribution needs a coverage floor. The core-set tail stretch had only a
  50x cap; when the catalogue shrank and new releases grew the core to 46 endpoints, the stretch reached 8x and the
  1-2 provider tier waited 33 days per turn against the 24-day coverage horizon. 61 listed, healthy models were
  unmeasured by design, with no error anywhere. Bound any cadence multiplier by the period the invariant assumes.
- (2026-12-06) [perf] Check per-pass Mongo cost with `db.adminCommand({top:1})` deltas and
  mongod's slow-query log, not row counts. The 30-second scheduler pass rewrote all ~2,200
  model health docs (clock fields made every write real), the classifier ran 2,411 unindexed
  full scans of `errors_cloud` an hour, and every loop opened its own MongoClient: 17 GB/day
  of traffic, ~0.4 mongod core for the classifier alone, and 136 MB/day of mongod log.
- (2026-08-05) [gotcha] `invariants.evaluate` writes to `bench_check_runs` by
  default. Pass `record=False` for any exploratory or fault-injection run: the
  watchdog endpoint and the external dead man both read the newest row, so a
  deliberate failure written there pages for a fault that is already gone.

## Spend controls (2026-09-02)

Four knobs sit on top of the tier cadence. None of them can raise the bill;
two are off by default.

| Env | Default | What it does |
|---|---|---|
| `BENCHMARK_MAX_ROUTED_JOBS_PER_DAY` | `300` | Hard ceiling on jobs admitted to the OpenRouter lane in any trailing 24h, counted in an hourly ledger (`provider_state` `openrouter:admissions:*`) that every path increments: scheduled, core-set, pinned-profile, manual, probe, dead-letter requeue. At the ceiling the scheduler refuses, logs `ceiling_hit`, and `routed_jobs_under_daily_ceiling` pages. A backlog after a key-cap reset drains at this rate, oldest first. |
| `BENCHMARK_CORE_SET` | `1` | Core-set concentration: the best-served endpoints of the twenty most widely served models plus anything new on OpenRouter, sampled every 5.5h so they reach the official Delivered TPS gate inside a week; the tail's tiers are stretched by the factor that keeps jobs/day at the flat baseline (278.7 → 278.7 on today's population, $0.81/day at $0.0029/row). Recomputed daily into `provider_state` `openrouter:core_set` with a reason per member. Coverage floor (2026-11-27): the stretch never pushes a tail model past one turn per model measurement period (`FRESH_MINUTES` x 1.5, 6 days), the period `desired_models_are_being_measured` assumes; when the core cannot fit beside that, `fit()` drops core members lowest priority first (second endpoints, then recent, then rank, then flagships) and records them under `trimmed`. The scheduler also paces endpoint admissions to the core set's `baseline_jobs_per_day` in the trailing 24h, so a backlog drains over days instead of tripping the routed ceiling. |
| `BENCHMARK_REASONING_PUBLISH` | `0` | Pin targets dead-lettered `budget_exhausted` to `cloud-reasoning-v1` (2048 tokens under `BENCHMARK_REASONING_MAX_COST_PER_RUN_USD`, default `0.05`) and measure them once a day as published rows. 198 targets on 2026-09-02: $0.8/day at median completion prices, $6.1/day at p90, at most $9.9/day at the ceiling. These rows reach Delivered TPS (profile-independent) and are dropped from the legacy charts by `cleanTransformCloud`; both intended. |
| `BENCHMARK_REASONING_FLOOR_TTL_DAYS` | `14` | Least-reasoning requests (2026-11-11, `scheduler/reasoning.py`). Each OpenRouter endpoint is asked for reasoning `none`, then `minimal`, then `low`, then the provider default; refused rungs are unbilled 400s and the accepted rung is stored in `bench_reasoning_floors` for this many days. Reasoning effort is the cost lever, not `max_tokens`: the stream closes at the 64th visible token and providers stop billing at the disconnect (billed vs read, 453 runs, 76 providers, 2026-11-11), so every rung keeps the price-clamped budget as a runaway fuse. Do not add a short cap: it saved nothing and turned slow starters into paid, empty failures. |
| `BENCHMARK_ENDPOINT_BLOCK_ROTATION` | `1` | Whole-day tiers (24h, 96h) carry one extra 4h block per cycle so an endpoint's samples walk all six UTC blocks the publication gate needs. Only ever lengthens an interval. |

The OpenRouter key's own limit is read hourly into `provider_state`
`openrouter:key_limit`; `openrouter_key_has_headroom` pages when the balance
is gone or under three days at the current burn. The key capped on
2026-08-20 and the fleet was silent for eleven days with every check green.
