from __future__ import annotations

import os
from datetime import timedelta

SCHEDULER_TICK_SECONDS = int(os.getenv("SCHEDULER_TICK_SECONDS", "30"))
DEFAULT_DEADLINE_SECONDS = int(os.getenv("BENCHMARK_DEADLINE_SECONDS", "120"))
LEASE_GRACE_SECONDS = int(os.getenv("BENCHMARK_LEASE_GRACE_SECONDS", "60"))
DEFAULT_MAX_ATTEMPTS = int(os.getenv("BENCHMARK_MAX_ATTEMPTS", "2"))
DEFAULT_BACKOFF_SECONDS = int(os.getenv("BENCHMARK_RETRY_BACKOFF_SECONDS", str(15 * 60)))
MAX_BACKOFF_SECONDS = int(os.getenv("BENCHMARK_RETRY_MAX_BACKOFF_SECONDS", str(6 * 60 * 60)))
DEAD_LETTER_RETRY_AFTER_SECONDS = int(os.getenv("BENCHMARK_DEAD_LETTER_RETRY_AFTER_SECONDS", str(15 * 60)))
# Retryable failures must not retry forever. Unbounded resurrection trades a
# ratchet that loses models for a queue that never lets one go.
MAX_DEAD_LETTER_REQUEUES = int(os.getenv("BENCHMARK_MAX_DEAD_LETTER_REQUEUES", "20"))
MAX_RETRY_ATTEMPTS = int(os.getenv("BENCHMARK_MAX_RETRY_ATTEMPTS", "12"))
BILLING_DEAD_LETTER_RETRY_AFTER_SECONDS = int(
    os.getenv("BENCHMARK_BILLING_DEAD_LETTER_RETRY_AFTER_SECONDS", str(6 * 60 * 60))
)

PROVIDER_CONCURRENCY_DEFAULTS: dict[str, int] = {
    "anthropic": 2,
    "cerebras": 2,
    "deepinfra": 3,
    "fireworks": 2,
    "groq": 3,
    "openai": 2,
    "together": 2,
    "vertex": 2,
}
OPENROUTER_CONCURRENCY_DEFAULT = int(os.getenv("OPENROUTER_CONCURRENCY", "4"))

RETRYABLE_ERROR_KINDS = {
    "network",
    "rate_limit",
    "timeout",
    "transient_provider",
}

# The measurement protocol a verdict was reached under. Bump when the request
# shape changes — token budget, early stopping, retry policy, reasoning
# controls.
#
# v2 (2026-08-16): budget 64 -> 2048, the stream closes at the 64th visible
# token, and validation stopped asking whether output landed near the budget.
MEASUREMENT_PROTOCOL_VERSION = 2

# Failure kinds that describe the measurement rather than the model. A model
# that could not be measured at 64 tokens has been told nothing about itself,
# so the verdict expires when the protocol that produced it does — otherwise
# 419 models stay permanently dead-lettered for exhausting a budget that no
# longer exists, and every future protocol change needs a human with a mongosh
# session to undo it.
PROTOCOL_DEPENDENT_ERROR_KINDS = {"budget_exhausted"}

# Reasoning-profile publication (BENCHMARK_REASONING_PUBLISH, default off).
#
# A target that dead-letters `budget_exhausted` under the default profile is
# a model that answered but spent the budget it could afford on thinking —
# under the per-run cost ceiling a $75/M model gets ~66 tokens. With the flag
# on, such a target is pinned to `cloud-reasoning-v1` (2048 tokens under its
# own, higher ceiling) and measured once a day instead of staying dead. The
# rows publish; the dashboard's legacy charts drop non-default profiles and
# Delivered TPS is profile-independent, which is intended.
REASONING_PROFILE_ID = "cloud-reasoning-v1"

# The hard ceiling on routed work. Independent of every cadence, tier and
# core-set calculation above: however those are configured or misconfigured,
# no more than this many jobs may enter the OpenRouter lane in any trailing
# 24 hours. 300 is today's ~287 with a little slack. The 2026-08-17 runaway
# (11,118 rows, $45.75 in a day) and the 2026-09-01 catch-up burst (1,258
# rows) are both the shape this exists to make impossible.
ROUTED_LANES = frozenset({"openrouter"})


def max_routed_jobs_per_day() -> int:
    try:
        return max(1, int(os.getenv("BENCHMARK_MAX_ROUTED_JOBS_PER_DAY", "300")))
    except ValueError:
        return 300


REASONING_CADENCE_SECONDS = int(os.getenv("BENCHMARK_REASONING_CADENCE_SECONDS", str(24 * 60 * 60)))


def reasoning_publish_enabled() -> bool:
    return os.getenv("BENCHMARK_REASONING_PUBLISH", "0").strip().lower() in {"1", "true", "yes"}


OVERLOADED_ERROR_MARKERS = (
    "overloaded",
    "model busy",
    "retry later",
    "temporarily unavailable",
)


def fresh_minutes() -> int:
    return int(os.getenv("FRESH_MINUTES", "30"))


def cadence_seconds(fresh_minutes_value: int | None = None) -> int:
    return (fresh_minutes_value if fresh_minutes_value is not None else fresh_minutes()) * 60


def model_measurement_period_seconds() -> int:
    """How often a model's turn is meant to come around.

    A model is rescheduled once its last success passes 1.5x the freshness
    horizon (health.compute_freshness_status), so that is the period, whatever
    FRESH_MINUTES is set to. The coverage invariant allows four missed turns
    (invariants.MODEL_STALENESS_MULTIPLIER), and the core-set tail stretch may
    slow a model down to one turn per period but never past it. One number for
    both, so the scheduler cannot drift out of what the invariant assumes.
    """
    return int(cadence_seconds() * 1.5)


def provider_concurrency(provider: str) -> int:
    env_name = f"BENCHMARK_CONCURRENCY_{provider.upper()}"
    if os.getenv(env_name):
        return int(os.environ[env_name])
    return PROVIDER_CONCURRENCY_DEFAULTS.get(provider, 2)


def openrouter_concurrency() -> int:
    return max(1, int(os.getenv("OPENROUTER_CONCURRENCY", str(OPENROUTER_CONCURRENCY_DEFAULT))))


def excluded_providers() -> set[str]:
    """Providers this host runs no worker for.

    Two reasons qualify and they behave identically here: the provider runs on
    a different host (bedrock, on the EC2 runner with its IAM role), or it has
    been retired onto OpenRouter transport. Either way, admitting or scheduling
    a job for it leaves work in the queue that nothing will ever claim, which
    trips the queue invariants rather than failing visibly.

    Retirement has to be enforced here and not only by disabling rows, because
    discovery is additive: it will re-add a provider's models next time it runs,
    and without this they would quietly come back.
    """
    raw = os.getenv("BENCHMARK_EXCLUDED_PROVIDERS", "bedrock")
    return {provider.strip() for provider in raw.split(",") if provider.strip()}


def openrouter_model_allowed(model_id: str) -> bool:
    """Apply operator transport exclusions before any paid request.

    Prefix policy closes the discovery/remote-guardrail race for newly listed
    models. It does not exclude the same model from a direct-provider lane.
    """
    # ~vendor/*-latest is OpenRouter's moving alias for a model it also lists
    # under its own id. Measuring both counts that model twice.
    if model_id.startswith("~"):
        return False
    raw = os.getenv("BENCHMARK_OPENROUTER_EXCLUDED_MODEL_PREFIXES", "")
    return not any(model_id.startswith(prefix.strip()) for prefix in raw.split(",") if prefix.strip())


def is_retryable_failure(error_kind: str | None, error_message: str | None = None) -> bool:
    if error_kind in RETRYABLE_ERROR_KINDS:
        return True
    if error_kind != "unknown" or not error_message:
        return False
    message = error_message.lower()
    return any(marker in message for marker in OVERLOADED_ERROR_MARKERS)


def retry_backoff(error_kind: str | None = None, attempt: int = 1) -> timedelta:
    del error_kind  # Kept in the signature for callers that classify by kind.
    multiplier = 2 ** max(0, attempt - 1)
    return timedelta(seconds=min(DEFAULT_BACKOFF_SECONDS * multiplier, MAX_BACKOFF_SECONDS))


def should_retry(
    error_kind: str | None,
    attempt: int,
    max_attempts: int,
    error_message: str | None = None,
) -> bool:
    # Provider weather is not a terminal model decision. Keep these jobs
    # recoverable so a short outage cannot permanently remove a model — but
    # bounded, so a permanently broken model cannot cycle forever.
    if is_retryable_failure(error_kind, error_message):
        return attempt < MAX_RETRY_ATTEMPTS
    # The model worked and the profile could not measure it. Retrying spends
    # money to reproduce the same result, because nothing about the next
    # attempt is different — same model, same 64-token budget.
    if error_kind == "budget_exhausted":
        return False
    if attempt >= max_attempts:
        return False
    if not error_kind:
        return True
    return error_kind == "unknown"


def endpoint_targets_enabled() -> bool:
    """Whether the scheduler measures endpoints rather than models.

    Off by default, deliberately. Endpoint targets multiply the fleet roughly
    threefold — 946 endpoints against 325 models at the time of writing — while
    OpenRouter work shares a single concurrency gate of
    ``BENCHMARK_CONCURRENCY_OPENROUTER``. Turning that on implicitly, as a side
    effect of deploying the catalogue, would burst the queue against a lane that
    cannot drain it. It is one env var so it can be turned on, watched, and
    turned off again.
    """

    return os.getenv("BENCHMARK_ENDPOINT_TARGETS", "0").strip().lower() in {"1", "true", "yes"}


def endpoint_targets_per_pass() -> int:
    """How many endpoint jobs one scheduler pass may create per provider.

    Bounds the work a pass creates, never which endpoints are eligible. The
    remainder stays eligible and sorts to the front of the next pass, because a
    bound applied to the population rather than the batch is how twelve
    DeepInfra models went unscheduled for months.
    """

    try:
        return max(1, int(os.getenv("BENCHMARK_ENDPOINT_TARGETS_PER_PASS", "25")))
    except ValueError:
        return 25


# Bump when tail cadences change. The scheduler stamps each tail endpoint's
# health doc with the new version and a start time, and
# `endpoint_targets_are_being_measured` measures lateness from that start, so
# an endpoint is judged against the new cadence only after three of its own
# cycles under it.
# 2: 2026-11-27, the core-set coverage floor cut tail cadences from up to
#    100 days to 6 days per model turn. Endpoints last sampled under the old
#    cadence were instantly "three cycles late" without having been skipped.
ENDPOINT_ROTATION_POLICY_VERSION = 2


def endpoint_tier_interval_seconds(provider_count: int) -> int:
    """How often one model earns an endpoint measurement opportunity.

    Provider count is a cheap popularity proxy. A tier opportunity measures one
    oldest endpoint, not every endpoint, so a popular model costs one request
    per interval instead of multiplying its faster cadence by every provider.
    """

    hot_min = int(os.getenv("BENCHMARK_ENDPOINT_HOT_PROVIDER_MIN", "8"))
    medium_min = int(os.getenv("BENCHMARK_ENDPOINT_MEDIUM_PROVIDER_MIN", "3"))
    if provider_count >= hot_min:
        hours = float(os.getenv("BENCHMARK_ENDPOINT_HOT_HOURS", "3"))
    elif provider_count >= medium_min:
        hours = float(os.getenv("BENCHMARK_ENDPOINT_MEDIUM_HOURS", "24"))
    else:
        hours = float(os.getenv("BENCHMARK_ENDPOINT_LONG_HOURS", "96"))
    return max(60, int(rotate_utc_block(hours) * 60 * 60))


UTC_BLOCK_HOURS = 4


def endpoint_block_rotation_enabled() -> bool:
    return os.getenv("BENCHMARK_ENDPOINT_BLOCK_ROTATION", "1").strip().lower() in {"1", "true", "yes"}


def rotate_utc_block(hours: float) -> float:
    """Lengthen a whole-day cadence by one 4h block so it walks the clock.

    Publication (dashboard `endpointPublication.ts`) needs an endpoint's
    samples spread across the six 4h UTC blocks: four of six for a preliminary
    figure, all six for an official one. A cadence that is a whole number of
    days lands in the same block every time — measured 2026-09-02, 451 of 794
    enabled endpoints sit on the 24h and 96h tiers and 456 endpoints had seen
    exactly three blocks in two weeks — so those endpoints could never publish
    however long they were measured. Adding a block per cycle (24h → 28h,
    96h → 112h) visits every block over six cycles.

    Only ever lengthens an interval, so it cannot raise jobs per day; on the
    2026-09-02 population it lowers them from ~287 to ~276.
    """
    if not endpoint_block_rotation_enabled():
        return hours
    if hours <= 0 or hours % 24 != 0:
        return hours
    return hours + UTC_BLOCK_HOURS
