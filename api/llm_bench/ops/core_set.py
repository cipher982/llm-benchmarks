"""Core-set concentration: enough samples on the endpoints that matter to publish.

The rotation tiers spread ~280 jobs a day across ~800 endpoints, which gives a
hot model's endpoint about four samples a week and a long-tail endpoint one.
Publication (dashboard `endpointPublication.ts`) wants eight deduplicated
samples across four UTC blocks for a preliminary figure and thirty across all
six for an official one, so under the flat rotation no endpoint could ever
publish — measured 2026-09-02: 762 endpoints, 0 preliminary, 0 official.

This module picks a small core — the best-served endpoints of the most widely
served models, plus anything new on OpenRouter — and samples each of them
every 5.5 hours (4.36/day: the official gate inside a week, and a 5.5h step
walks all six 4h blocks). The rest of the catalogue is slowed by exactly the
factor that keeps total jobs per day at or below what the rotation alone
would create, so concentration is a redistribution, never a spend increase.

The slowdown has a floor on coverage: no tail model is pushed past one turn
per measurement period (`policies.model_measurement_period_seconds`, 6 days
at FRESH_MINUTES=5760), the period the `desired_models_are_being_measured`
invariant assumes. An unbounded stretch reached 8x on 2026-11-27 (46 core
endpoints against a 229 jobs/day baseline), which put the 1-2 provider tier
at one turn every 33 days against a 24-day coverage horizon: fifty-odd
healthy, listed models went unmeasured by design. When the core cannot fit
beside a tail held to that floor, the core gives way, lowest priority first
(second endpoints, then recent models, then rank, then flagships), and the
dropped members are recorded with the arithmetic.

The selection is recomputed once a day from `bench_endpoints` and the
OpenRouter catalogue and written to `provider_state` with a reason per
member, the arithmetic, and a timestamp. Nothing here is a hand-written list:
a later agent can read why each endpoint is in, and `BENCHMARK_CORE_SET=0`
restores the flat rotation.
"""

from __future__ import annotations

import math
import os
from datetime import datetime
from datetime import timedelta
from datetime import timezone
from typing import Any

from pymongo.database import Database

from llm_bench.ops import endpoint_discovery
from llm_bench.scheduler import policies
from llm_bench.scheduler.mongo import models_collection_name

STATE_ID = "openrouter:core_set"
PROVIDER_STATE_COLLECTION = "provider_state"
CATALOG_COLLECTION = "openrouter_catalog"
CORE_SET_POLICY_VERSION = 3

# 5.5h: 4.36 samples/day per core endpoint, so thirty deduplicated samples
# arrive inside the seven-day publication window, and successive samples land
# 1.5 blocks apart so six cycles visit every 4h UTC block.
DEFAULT_CORE_INTERVAL_SECONDS = int(5.5 * 60 * 60)
RECOMPUTE_AFTER = timedelta(hours=24)

# The most widely served models, by provider count (the same popularity proxy
# the tiers use). The first ten contribute two endpoints, the next ten one.
TOP_MODELS = 20
DEEP_MODELS = 10
RECENT_DAYS = 14

# First-party vendors, as a policy list (not a model list): the newest model
# each of these has on OpenRouter joins the core, chosen by the catalogue's
# `created` date. Provider count never selects a flagship — a Claude or GPT
# is served by one or two endpoints, not thirty — and a benchmark that shows
# no Claude, GPT, Gemini, Grok or Mistral is not showing what a new visitor
# came to compare. Vendor ids are OpenRouter's org prefixes.
FIRST_PARTY_VENDORS: tuple[str, ...] = ("anthropic", "openai", "google", "x-ai", "mistralai")

# The stretch cannot be less than one (that would speed the tail up) and is
# capped so a pathological population cannot park the tail for months. The
# coverage floor (tail_interval_seconds) bounds each model's interval more
# tightly than this whenever a cap is in force.
MAX_TAIL_STRETCH = 50.0

# Trim order when the core does not fit beside a covered tail: the first role
# listed is the last to go. Breadth before depth, so a model's second endpoint
# is dropped before any model loses its only core endpoint.
ROLE_PRIORITY: tuple[str, ...] = ("flagship", "top", "recent", "depth")

DAY_SECONDS = 86400.0


def enabled() -> bool:
    return os.getenv("BENCHMARK_CORE_SET", "1").strip().lower() not in {"0", "false", "no"}


def core_interval_seconds() -> int:
    try:
        return max(60, int(os.getenv("BENCHMARK_CORE_SET_INTERVAL_SECONDS", str(DEFAULT_CORE_INTERVAL_SECONDS))))
    except ValueError:
        return DEFAULT_CORE_INTERVAL_SECONDS


def _as_utc(value: datetime | None) -> datetime | None:
    if value is None:
        return None
    return value if value.tzinfo else value.replace(tzinfo=timezone.utc)


def _served_rank(row: dict[str, Any]) -> tuple[float, float, str]:
    """Best-served first: OpenRouter's own uptime, then its throughput, then a stable name."""
    uptime = row.get("or_uptime_1d")
    throughput = row.get("or_throughput_p50")
    return (
        -(float(uptime) if isinstance(uptime, (int, float)) else -1.0),
        -(float(throughput) if isinstance(throughput, (int, float)) else -1.0),
        str(row.get("endpoint_tag") or ""),
    )


def endpoint_rows_by_model(db: Database, *, provider: str) -> dict[str, list[dict[str, Any]]]:
    """Enabled endpoints of enabled, non-deprecated models, grouped by model."""
    enabled_models = set(
        db[models_collection_name()].distinct(
            "model_id",
            {"provider": provider, "enabled": True, "deprecated": {"$ne": True}},
        )
    )
    rows_by_model: dict[str, list[dict[str, Any]]] = {}
    for row in db[endpoint_discovery.endpoints_collection_name()].find(
        {"enabled": True, "model_id": {"$in": sorted(enabled_models)}},
        {
            "model_id": 1,
            "endpoint_tag": 1,
            "provider_canonical": 1,
            "or_uptime_1d": 1,
            "or_throughput_p50": 1,
        },
    ):
        if row.get("model_id") and row.get("endpoint_tag"):
            rows_by_model.setdefault(row["model_id"], []).append(row)
    return rows_by_model


def provider_count(rows: list[dict[str, Any]]) -> int:
    return len(
        {row.get("provider_canonical") or endpoint_discovery.provider_canonical(row["endpoint_tag"]) for row in rows}
    )


def _recent_models(db: Database, *, now: datetime) -> dict[str, str]:
    """Model ids new on OpenRouter inside the recency window, with why."""
    cutoff = now - timedelta(days=RECENT_DAYS)
    out: dict[str, str] = {}
    for doc in db[CATALOG_COLLECTION].find(
        {"$or": [{"created": {"$gte": cutoff}}, {"first_seen_at": {"$gte": cutoff}}]},
        {"openrouter_id": 1, "matched_model_id": 1, "created": 1, "first_seen_at": 1},
    ):
        created = _as_utc(doc.get("created"))
        first_seen = _as_utc(doc.get("first_seen_at"))
        if created is not None and created >= cutoff:
            why = f"new on OpenRouter: created {created.date().isoformat()}"
        elif first_seen is not None:
            why = f"new to the catalogue: first seen {first_seen.date().isoformat()}"
        else:
            continue
        for key in ("openrouter_id", "matched_model_id"):
            model_id = doc.get(key)
            if model_id and model_id not in out:
                out[model_id] = why
    return out


def _flagship_models(db: Database, rows_by_model: dict[str, list[dict[str, Any]]]) -> dict[str, str]:
    """The newest model per first-party vendor that has an enabled endpoint, with why."""
    candidates: dict[str, list[tuple[datetime, str, str]]] = {}
    ids = [m for m in rows_by_model if "/" in m and m.split("/", 1)[0] in FIRST_PARTY_VENDORS]
    if not ids:
        return {}
    for doc in db[CATALOG_COLLECTION].find(
        {"openrouter_id": {"$in": ids}},
        {"openrouter_id": 1, "created": 1, "first_seen_at": 1},
    ):
        model_id = doc.get("openrouter_id")
        created = _as_utc(doc.get("created"))
        basis = "created"
        if created is None:
            created = _as_utc(doc.get("first_seen_at"))
            basis = "first seen"
        if not model_id or created is None:
            continue
        vendor = model_id.split("/", 1)[0]
        candidates.setdefault(vendor, []).append((created, model_id, basis))
    out: dict[str, str] = {}
    for vendor, rows in candidates.items():
        created, model_id, basis = max(rows)
        out[model_id] = f"newest {vendor} model on OpenRouter ({basis} {created.date().isoformat()})"
    return out


def select(db: Database, *, provider: str = "openrouter", now: datetime | None = None) -> list[dict[str, Any]]:
    """The core members, each carrying the reason it was chosen.

    Every other enqueuer skips `policies.excluded_providers()`; so does this.
    The check is on the lane, not on an endpoint's upstream: `groq` as an
    OpenRouter endpoint tag is routed work this host runs a worker for, and it
    is exactly the kind of endpoint the site wants sampled well.
    """
    now = now or datetime.now(timezone.utc)
    if provider in policies.excluded_providers():
        return []
    rows_by_model = endpoint_rows_by_model(db, provider=provider)
    if not rows_by_model:
        return []

    ranked = sorted(
        ((model_id, rows, provider_count(rows)) for model_id, rows in rows_by_model.items()),
        key=lambda item: (-item[2], item[0]),
    )

    members: list[dict[str, Any]] = []
    chosen: set[tuple[str, str]] = set()

    def add(model_id: str, row: dict[str, Any], reason: str, count: int, role: str) -> None:
        key = (model_id, row["endpoint_tag"])
        if key in chosen:
            return
        chosen.add(key)
        members.append(
            {
                "model_id": model_id,
                "endpoint_tag": row["endpoint_tag"],
                "provider_canonical": row.get("provider_canonical")
                or endpoint_discovery.provider_canonical(row["endpoint_tag"]),
                "reason": reason,
                "role": role,
                "provider_count": count,
                "or_uptime_1d": row.get("or_uptime_1d"),
                "or_throughput_p50": row.get("or_throughput_p50"),
            }
        )

    for rank, (model_id, rows, count) in enumerate(ranked[:TOP_MODELS], start=1):
        take = 2 if rank <= DEEP_MODELS else 1
        for position, row in enumerate(sorted(rows, key=_served_rank)[:take]):
            add(
                model_id,
                row,
                f"rank {rank} model by provider count ({count} providers); "
                "best-served endpoint by OpenRouter uptime then throughput",
                count,
                "top" if position == 0 else "depth",
            )

    for model_id, why in sorted(_recent_models(db, now=now).items()):
        rows = rows_by_model.get(model_id)
        if not rows:
            continue
        best = sorted(rows, key=_served_rank)[0]
        add(model_id, best, why + "; best-served endpoint", provider_count(rows), "recent")

    for model_id, why in sorted(_flagship_models(db, rows_by_model).items()):
        rows = rows_by_model[model_id]
        best = sorted(rows, key=_served_rank)[0]
        add(model_id, best, why + "; best-served endpoint", provider_count(rows), "flagship")

    # Highest priority first, so trimming from the end drops the least
    # valuable member. The sort is stable: within a role, selection order.
    members.sort(key=lambda m: ROLE_PRIORITY.index(m["role"]))
    return members


def tail_interval_seconds(tier_seconds: int, stretch: float, cap_seconds: int | None) -> int:
    """One tail model's interval between opportunities.

    The stretch slows the tier interval down, but never past the coverage cap,
    and the cap never speeds up a tier that is already slower than it.
    """
    stretched = tier_seconds * stretch
    if cap_seconds:
        stretched = min(stretched, max(tier_seconds, cap_seconds))
    return int(stretched)


def tail_interval_for(doc: dict[str, Any] | None, tier_seconds: int) -> int:
    """The tail interval the recorded core set prescribes for one tier."""
    if not doc:
        return tier_seconds
    stretch = float(doc.get("tail_stretch") or 1.0)
    cap = doc.get("tail_interval_cap_seconds")
    return tail_interval_seconds(tier_seconds, stretch, int(cap) if cap else None)


def _tail_jobs_per_day(tail_tiers: list[int], stretch: float, cap_seconds: int | None) -> float:
    return sum(DAY_SECONDS / tail_interval_seconds(tier, stretch, cap_seconds) for tier in tail_tiers)


def budget(
    rows_by_model: dict[str, list[dict[str, Any]]],
    members: list[dict[str, Any]],
    *,
    interval_seconds: int,
    cap_seconds: int | None = None,
) -> dict[str, Any]:
    """Jobs-per-day arithmetic that makes concentration spend-neutral.

    baseline   what the flat rotation would create: one opportunity per model
               per tier interval, every model.
    core       len(members) * 86400 / interval.
    tail       the rotation over models that still have a non-core endpoint.
    stretch    the smallest factor >= 1 with core + tail(stretch) <= baseline,
               where each tail model's interval is its tier interval times
               the stretch, held at or under `cap_seconds`. Without a cap this
               is tail / (baseline - core).
    fits       whether that factor exists. When it does not, the projection
               exceeds the baseline and the caller must shrink the core.
    """
    core_keys = {(m["model_id"], m["endpoint_tag"]) for m in members}
    baseline = 0.0
    tail_tiers: list[int] = []
    for model_id, rows in rows_by_model.items():
        tier = policies.endpoint_tier_interval_seconds(provider_count(rows))
        baseline += DAY_SECONDS / tier
        if any((model_id, row["endpoint_tag"]) not in core_keys for row in rows):
            tail_tiers.append(tier)
    tail = sum(DAY_SECONDS / tier for tier in tail_tiers)
    core = len(members) * DAY_SECONDS / interval_seconds
    headroom = baseline - core

    def fits_at(stretch: float) -> bool:
        return core + _tail_jobs_per_day(tail_tiers, stretch, cap_seconds) <= baseline + 1e-9

    if not tail_tiers:
        stretch = 1.0
        fits = core <= baseline + 1e-9
    elif fits_at(1.0):
        stretch = 1.0
        fits = True
    elif not fits_at(MAX_TAIL_STRETCH):
        stretch = MAX_TAIL_STRETCH
        fits = False
    elif cap_seconds is None:
        stretch = min(MAX_TAIL_STRETCH, max(1.0, tail / headroom))
        fits = True
    else:
        # Tail jobs/day only falls as the stretch grows, so bisect for the
        # smallest stretch that fits. Keep the upper bound: it always fits.
        low, high = 1.0, MAX_TAIL_STRETCH
        for _ in range(60):
            mid = (low + high) / 2
            if fits_at(mid):
                high = mid
            else:
                low = mid
        stretch = high
        fits = True
    # Stored to four places, rounded up: the scheduler reads the stored
    # figure, and a larger stretch only lowers tail jobs/day, so it still fits.
    stretch = math.ceil(stretch * 10_000) / 10_000
    return {
        "baseline_jobs_per_day": round(baseline, 2),
        "core_jobs_per_day": round(core, 2),
        "tail_jobs_per_day_unstretched": round(tail, 2),
        "tail_stretch": stretch,
        "tail_interval_cap_seconds": cap_seconds,
        "projected_jobs_per_day": round(core + _tail_jobs_per_day(tail_tiers, stretch, cap_seconds), 2),
        "fits": fits,
    }


def fit(
    rows_by_model: dict[str, list[dict[str, Any]]],
    members: list[dict[str, Any]],
    *,
    interval_seconds: int,
    cap_seconds: int | None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Drop core members, lowest priority first, until the core fits.

    `members` must already be in priority order (select() returns it so).
    Returns the kept members, the dropped ones, and the final arithmetic.
    """
    kept = list(members)
    dropped: list[dict[str, Any]] = []
    while True:
        arithmetic = budget(rows_by_model, kept, interval_seconds=interval_seconds, cap_seconds=cap_seconds)
        if arithmetic["fits"] or not kept:
            return kept, dropped, arithmetic
        dropped.append(kept.pop())


def compute(db: Database, *, provider: str = "openrouter", now: datetime | None = None) -> dict[str, Any]:
    """Select, cost, and record the core set."""
    now = now or datetime.now(timezone.utc)
    interval = core_interval_seconds()
    cap = policies.model_measurement_period_seconds()
    rows_by_model = endpoint_rows_by_model(db, provider=provider)
    selected = select(db, provider=provider, now=now)
    members, dropped, arithmetic = fit(rows_by_model, selected, interval_seconds=interval, cap_seconds=cap)
    trimmed = [
        {
            "model_id": m["model_id"],
            "endpoint_tag": m["endpoint_tag"],
            "role": m["role"],
            "reason": m["reason"],
            "dropped_because": (
                "core did not fit the jobs/day baseline beside a tail held to one turn per "
                f"{cap}s measurement period; lowest-priority member dropped first"
            ),
        }
        for m in dropped
    ]
    doc: dict[str, Any] = {
        "provider": provider,
        "kind": "core_set",
        "policy_version": CORE_SET_POLICY_VERSION,
        "computed_at": now,
        "core_interval_seconds": interval,
        "member_count": len(members),
        "members": members,
        "trimmed_count": len(trimmed),
        "trimmed": trimmed,
        **arithmetic,
    }
    db[PROVIDER_STATE_COLLECTION].update_one({"_id": STATE_ID}, {"$set": doc}, upsert=True)
    doc["_id"] = STATE_ID
    return doc


def load(db: Database) -> dict[str, Any] | None:
    return db[PROVIDER_STATE_COLLECTION].find_one({"_id": STATE_ID})


def refresh_if_stale(
    db: Database, *, provider: str = "openrouter", now: datetime | None = None
) -> dict[str, Any] | None:
    """The current core set, recomputed once a day. None when the feature is off."""
    if not enabled():
        return None
    now = now or datetime.now(timezone.utc)
    doc = load(db)
    if doc is not None:
        computed_at = _as_utc(doc.get("computed_at"))
        fresh = computed_at is not None and now - computed_at < RECOMPUTE_AFTER
        same_policy = doc.get("policy_version") == CORE_SET_POLICY_VERSION
        same_interval = doc.get("core_interval_seconds") == core_interval_seconds()
        same_cap = doc.get("tail_interval_cap_seconds") == policies.model_measurement_period_seconds()
        if fresh and same_policy and same_interval and same_cap:
            return doc
    return compute(db, provider=provider, now=now)


def members_by_target(doc: dict[str, Any] | None) -> dict[tuple[str, str], dict[str, Any]]:
    if not doc:
        return {}
    return {(m["model_id"], m["endpoint_tag"]): m for m in doc.get("members", [])}
