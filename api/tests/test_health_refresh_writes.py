"""The per-pass health refresh writes only what changed.

`refresh_all_model_docs` runs every 30 seconds. It used to rewrite all ~2,200
model-level records each time, because `updated_at` and `staleness_seconds`
move with the clock, which was most of the daemon's Mongo traffic. The
statuses it produces must stay what a full rewrite would produce.
"""

from datetime import datetime
from datetime import timedelta
from datetime import timezone

import mongomock
from llm_bench.scheduler import health

NOW = datetime(2026, 12, 6, 12, 0, tzinfo=timezone.utc)
CADENCE = 3600


def _db():
    db = mongomock.MongoClient()["llm-bench"]
    db.models.insert_many(
        [
            {"provider": "openrouter", "model_id": "fresh", "enabled": True},
            {"provider": "openrouter", "model_id": "aging", "enabled": True},
            {"provider": "openrouter", "model_id": "never", "enabled": True},
            {"provider": "openrouter", "model_id": "off", "enabled": False},
            {"provider": "openrouter", "model_id": "retired", "enabled": True, "deprecated": True},
            {"provider": "openrouter", "model_id": "new", "enabled": True},
        ]
    )
    for model_id, last in [
        ("fresh", NOW - timedelta(minutes=10)),
        ("aging", NOW - timedelta(minutes=80)),
        ("never", None),
        ("off", NOW - timedelta(days=3)),
        ("retired", NOW - timedelta(days=3)),
    ]:
        db.bench_model_health.insert_one(
            {
                "_id": f"openrouter:{model_id}",
                "provider": "openrouter",
                "model_id": model_id,
                "endpoint_tag": None,
                "last_success_at": last,
            }
        )
    # An endpoint record must not be touched by the model-level refresh.
    db.bench_model_health.insert_one(
        {
            "_id": "openrouter:fresh:ep",
            "provider": "openrouter",
            "model_id": "fresh",
            "endpoint_tag": "ep",
            "last_success_at": None,
            "freshness_status": "untouched",
        }
    )
    return db


def _full_rewrite(db, now):
    """What the old refresh did: rewrite every model-level record."""
    for model in db.models.find({}):
        health.refresh_model_health_doc(
            db,
            provider=model["provider"],
            model_id=model["model_id"],
            enabled=bool(model.get("enabled")),
            deprecated=bool(model.get("deprecated")),
            cadence_seconds=CADENCE,
            now=now,
        )


def _state(db):
    return {
        (d["model_id"], d.get("endpoint_tag")): (d.get("enabled"), d.get("cadence_seconds"), d.get("freshness_status"))
        for d in db.bench_model_health.find({})
    }


def _count_writes(monkeypatch, db):
    calls = {"ops": 0}
    original = type(db.bench_model_health).update_one

    def counting(self, *args, **kwargs):
        calls["ops"] += 1
        return original(self, *args, **kwargs)

    monkeypatch.setattr(type(db.bench_model_health), "update_one", counting)
    return calls


def test_statuses_match_a_full_rewrite_over_time():
    incremental, reference = _db(), _db()
    for minutes in (0, 1, 30, 31, 95, 200, 400):
        now = NOW + timedelta(minutes=minutes)
        health.refresh_all_model_docs(incremental, cadence_seconds=CADENCE, now=now)
        _full_rewrite(reference, now)
        assert _state(incremental) == _state(reference), f"diverged at +{minutes}m"
    assert _state(incremental)[("fresh", "ep")][2] == "untouched"


def test_an_unchanged_catalogue_writes_nothing(monkeypatch):
    db = _db()
    health.refresh_all_model_docs(db, cadence_seconds=CADENCE, now=NOW)
    calls = _count_writes(monkeypatch, db)
    before = {d["_id"]: d.get("updated_at") for d in db.bench_model_health.find({})}

    health.refresh_all_model_docs(db, cadence_seconds=CADENCE, now=NOW + timedelta(seconds=30))

    assert calls == {"ops": 0}
    assert {d["_id"]: d.get("updated_at") for d in db.bench_model_health.find({})} == before


def test_staleness_is_rewritten_once_it_drifts(monkeypatch):
    db = _db()
    health.refresh_all_model_docs(db, cadence_seconds=CADENCE, now=NOW)
    calls = _count_writes(monkeypatch, db)
    later = NOW + timedelta(seconds=health.STALENESS_REFRESH_SECONDS + 1)

    health.refresh_all_model_docs(db, cadence_seconds=CADENCE, now=later)

    fresh = db.bench_model_health.find_one({"_id": "openrouter:fresh"})
    assert fresh["staleness_seconds"] == int((later - (NOW - timedelta(minutes=10))).total_seconds())
    assert fresh["updated_at"].replace(tzinfo=timezone.utc) == later
    # Only the two records with a running staleness clock; disabled and
    # never-run records carry none.
    assert calls["ops"] == 2


def test_a_missing_record_is_created():
    db = _db()
    health.refresh_all_model_docs(db, cadence_seconds=CADENCE, now=NOW)
    doc = db.bench_model_health.find_one({"model_id": "new"})
    assert doc["freshness_status"] == "never_run"
    assert doc["enabled"] is True


def test_duplicate_catalogue_rows_settle_like_a_full_rewrite():
    incremental, reference = _db(), _db()
    for db in (incremental, reference):
        db.models.insert_one({"provider": "openrouter", "model_id": "fresh", "enabled": False})
    for minutes in (0, 1, 2):
        now = NOW + timedelta(minutes=minutes)
        health.refresh_all_model_docs(incremental, cadence_seconds=CADENCE, now=now)
        _full_rewrite(reference, now)
        assert _state(incremental) == _state(reference)
