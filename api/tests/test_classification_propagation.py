"""A verdict nothing reads is not a verdict.

The classifier resolved error fingerprints on `error_rollups`. Retry policy and
the catalogue tools read `last_attempt_error_kind` on the job. Nothing joined
them, so a model could be correctly diagnosed as permanently gone and still be
retried forever.
"""

import mongomock
from llm_bench.ops.llm_error_classifier import propagate_classifications


def _db():
    client = mongomock.MongoClient()
    db = client["llm-bench"]
    db.error_rollups.insert_many(
        [
            {
                "fingerprint": "fp-gone",
                "provider": "openai",
                "model_name": "codex-mini-latest",
                "error_kind": "hard_model",
                "classified_by": "llm",
            },
            {
                "fingerprint": "fp-open",
                "provider": "openai",
                "model_name": "still-unknown",
                "error_kind": "unknown",
                "classified_by": "llm",
            },
        ]
    )
    return client, db


def test_a_resolved_kind_reaches_the_job_that_acts_on_it():
    client, db = _db()
    db.errors_cloud.insert_one(
        {
            "provider": "openai",
            "model_name": "codex-mini-latest",
            "fingerprint": "fp-gone",
            "error_kind": "unknown",
            "ts": 100,
        }
    )
    db.bench_jobs.insert_one(
        {
            "_id": "openai:codex-mini-latest",
            "provider": "openai",
            "model_id": "codex-mini-latest",
            "status": "dead_letter",
            "last_attempt_error_kind": "unknown",
        }
    )

    stats = propagate_classifications(client, "llm-bench")

    assert stats == {"errors_updated": 1, "jobs_updated": 1}
    assert db.bench_jobs.find_one({})["last_attempt_error_kind"] == "hard_model"
    assert db.errors_cloud.find_one({})["error_kind"] == "hard_model"


def test_a_stale_fingerprint_cannot_overwrite_a_newer_failure():
    """Only the newest error for a model is adopted.

    A model that 404'd last month and is rate-limited today must not be labelled
    hard_model — that reads as authoritative and would retire a live model.
    """
    client, db = _db()
    db.errors_cloud.insert_many(
        [
            {
                "provider": "openai",
                "model_name": "codex-mini-latest",
                "fingerprint": "fp-gone",
                "error_kind": "unknown",
                "ts": 100,
            },
            {
                "provider": "openai",
                "model_name": "codex-mini-latest",
                "fingerprint": "fp-recent-unclassified",
                "error_kind": "unknown",
                "ts": 200,
            },
        ]
    )
    db.bench_jobs.insert_one(
        {
            "_id": "openai:codex-mini-latest",
            "provider": "openai",
            "model_id": "codex-mini-latest",
            "status": "dead_letter",
            "last_attempt_error_kind": "unknown",
        }
    )

    stats = propagate_classifications(client, "llm-bench")

    assert stats["jobs_updated"] == 0
    assert db.bench_jobs.find_one({})["last_attempt_error_kind"] == "unknown"


def test_a_job_that_already_has_a_verdict_is_left_alone():
    client, db = _db()
    db.errors_cloud.insert_one(
        {
            "provider": "openai",
            "model_name": "codex-mini-latest",
            "fingerprint": "fp-gone",
            "error_kind": "unknown",
            "ts": 100,
        }
    )
    db.bench_jobs.insert_one(
        {
            "_id": "openai:codex-mini-latest",
            "provider": "openai",
            "model_id": "codex-mini-latest",
            "status": "dead_letter",
            "last_attempt_error_kind": "rate_limit",
        }
    )

    stats = propagate_classifications(client, "llm-bench")

    assert stats["jobs_updated"] == 0
    assert db.bench_jobs.find_one({})["last_attempt_error_kind"] == "rate_limit"


def test_an_unresolved_rollup_propagates_nothing():
    client, db = _db()
    db.errors_cloud.insert_one(
        {
            "provider": "openai",
            "model_name": "still-unknown",
            "fingerprint": "fp-open",
            "error_kind": "unknown",
            "ts": 100,
        }
    )

    assert propagate_classifications(client, "llm-bench") == {"errors_updated": 0, "jobs_updated": 0}


def _reference_propagation(db, resolved: dict[str, str]) -> int:
    """The original one-update-per-fingerprint loop, kept as the oracle."""
    modified = 0
    for fingerprint, kind in resolved.items():
        result = db.errors_cloud.update_many(
            {"fingerprint": fingerprint, "error_kind": {"$in": [None, "unknown"]}},
            {"$set": {"error_kind": kind, "reclassified_by": "llm"}},
        )
        modified += result.modified_count
    return modified


def _seed_mixed_errors(db, rng):
    kinds = ["hard_model", "hard_capability", "rate_limit", "auth"]
    rollups = []
    for i in range(40):
        rollups.append(
            {
                "fingerprint": f"fp-{i}",
                "error_kind": rng.choice(kinds + ["unknown", None]),
                "classified_by": rng.choice(["llm", "llm", "rules"]),
            }
        )
    db.error_rollups.insert_many(rollups)
    rows = []
    for i in range(600):
        row = {
            "provider": "openrouter",
            "model_name": f"m{i % 17}",
            "ts": i,
            "error_kind": rng.choice([None, "unknown", "unknown", "rate_limit", "hard_model"]),
        }
        if rng.random() < 0.85:
            row["fingerprint"] = f"fp-{rng.randrange(50)}"
        if rng.random() < 0.1:
            del row["error_kind"]
        rows.append(row)
    db.errors_cloud.insert_many(rows)


def test_batched_propagation_matches_one_update_per_fingerprint(monkeypatch):
    """Grouping by kind and chunking the $in must change cost, not results."""
    import random

    from llm_bench.ops import llm_error_classifier as clf

    monkeypatch.setattr(clf, "PROPAGATION_CHUNK", 3)
    batched_client = mongomock.MongoClient()
    reference_client = mongomock.MongoClient()
    _seed_mixed_errors(batched_client["llm-bench"], random.Random(7))
    _seed_mixed_errors(reference_client["llm-bench"], random.Random(7))

    ref_db = reference_client["llm-bench"]
    resolved = {
        r["fingerprint"]: r["error_kind"]
        for r in ref_db.error_rollups.find({"classified_by": "llm", "error_kind": {"$nin": [None, "unknown"]}})
    }
    assert len(resolved) > clf.PROPAGATION_CHUNK, "fixture must exercise chunking"
    expected_modified = _reference_propagation(ref_db, resolved)
    assert expected_modified > 0

    calls = []
    errors = batched_client["llm-bench"].errors_cloud
    original = type(errors).update_many

    def counting_update_many(self, *args, **kwargs):
        calls.append(args[0] if args else kwargs.get("filter"))
        return original(self, *args, **kwargs)

    monkeypatch.setattr(type(errors), "update_many", counting_update_many)
    stats = propagate_classifications(batched_client, "llm-bench")

    assert stats["errors_updated"] == expected_modified
    project = {"_id": 0}
    got = sorted(map(repr, batched_client["llm-bench"].errors_cloud.find({}, project)))
    want = sorted(map(repr, ref_db.errors_cloud.find({}, project)))
    assert got == want
    # Far fewer commands than fingerprints: one per kind per chunk.
    by_kind: dict[str, int] = {}
    for kind in resolved.values():
        by_kind[kind] = by_kind.get(kind, 0) + 1
    assert len(calls) == sum(-(-n // clf.PROPAGATION_CHUNK) for n in by_kind.values())
    assert len(calls) < len(resolved)


def test_errors_collection_has_a_fingerprint_index():
    from llm_bench.scheduler import health

    db = mongomock.MongoClient()["llm-bench"]
    health.ensure_indexes(db)
    keys = [list(ix["key"]) for ix in db.errors_cloud.index_information().values()]
    assert [("fingerprint", 1), ("error_kind", 1)] in [[tuple(k) for k in key] for key in keys]
