"""A recurring error must not erase the classifier's verdict on it.

2026-11-27: Featherless answered "produced no output. Please try again." for
xiaomi/mimo-v2.6-flash-mopd. The classifier judged the fingerprint
`transient_provider` at 12:07. The 12:45 recurrence reset the rollup to the
taxonomy's `unknown`, `classified_at` stayed fresh so the classifier would not
re-ask for a week, propagation skips unknowns, and the job sat as an
unretryable dead letter until endpoint_targets_are_being_measured went critical.
"""

import mongomock
from llm_bench.ops.error_rollups import resolved_error_kind
from llm_bench.ops.error_rollups import upsert_error_rollup
from llm_bench.scheduler import policies
from llm_bench.scheduler.runner import log_error_mongo

MESSAGE = "APIError: Upstream error from Featherless: MiMo produced no output. Please try again."


def _log(client):
    return log_error_mongo(
        provider="openrouter",
        model_id="xiaomi/mimo-v2.6-flash-mopd",
        stage="generate",
        message=MESSAGE,
        client=client,
        db_name="llm-bench",
    )


def _judge(db, kind):
    db.error_rollups.update_many({}, {"$set": {"error_kind": kind, "classified_by": "llm"}})


def test_unknown_recurrence_keeps_the_classifier_verdict(monkeypatch):
    monkeypatch.setenv("MONGODB_URI", "mongodb://unused")
    client = mongomock.MongoClient()
    db = client["llm-bench"]

    assert _log(client) == "unknown"
    _judge(db, "transient_provider")

    kind = _log(client)

    rollup = db.error_rollups.find_one()
    assert rollup["error_kind"] == "transient_provider"
    assert rollup["count"] == 2
    assert kind == "transient_provider"
    newest = list(db.errors_cloud.find())[-1]
    assert newest["error_kind"] == "transient_provider"
    assert newest["reclassified_by"] == "llm"
    # The job acting on it retries instead of dead-lettering.
    assert policies.should_retry(kind, attempt=2, max_attempts=2, error_message=MESSAGE)
    assert not policies.should_retry("unknown", attempt=2, max_attempts=2, error_message=MESSAGE)


def test_classifier_saying_unknown_stays_unknown(monkeypatch):
    monkeypatch.setenv("MONGODB_URI", "mongodb://unused")
    client = mongomock.MongoClient()
    _log(client)
    _judge(client["llm-bench"], "unknown")

    assert _log(client) == "unknown"
    assert "reclassified_by" not in list(client["llm-bench"].errors_cloud.find())[-1]


def test_a_definite_kind_still_overwrites():
    coll = mongomock.MongoClient()["db"]["error_rollups"]
    common = dict(collection=coll, fingerprint="fp", provider="p", model_name="m", stage="s", normalized_message="x")
    upsert_error_rollup(error_kind="unknown", **common)
    assert coll.find_one()["error_kind"] == "unknown"
    upsert_error_rollup(error_kind="rate_limit", **common)
    assert coll.find_one()["error_kind"] == "rate_limit"
    upsert_error_rollup(error_kind="unknown", **common)
    assert coll.find_one()["error_kind"] == "rate_limit"
    # Not an LLM verdict, so record-time adoption ignores it.
    assert resolved_error_kind(collection=coll, fingerprint="fp") is None
