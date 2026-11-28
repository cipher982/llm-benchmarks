from __future__ import annotations

from datetime import datetime
from datetime import timezone
from typing import Optional

from pymongo.collection import Collection


def _append_unique_sample(samples: list[str], value: str, *, limit: int = 3) -> list[str]:
    if not value:
        return samples[:limit]
    if value in samples:
        return samples[:limit]
    samples = [value, *samples]
    return samples[:limit]


def upsert_error_rollup(
    *,
    collection: Collection,
    fingerprint: str,
    provider: str,
    model_name: str,
    stage: str,
    error_kind: str,
    normalized_message: str,
    now: Optional[datetime] = None,
) -> None:
    now = now or datetime.now(timezone.utc)

    existing = collection.find_one({"fingerprint": fingerprint}, {"sample_messages": 1})
    existing_samples = []
    if isinstance(existing, dict):
        existing_samples = existing.get("sample_messages") or []

    samples = _append_unique_sample(list(existing_samples), normalized_message, limit=3)

    on_insert: dict = {"fingerprint": fingerprint, "first_seen": now}
    fields: dict = {
        "provider": provider,
        "model_name": model_name,
        "stage": stage,
        "last_seen": now,
        "sample_messages": samples,
    }
    # `unknown` is the taxonomy saying it has no opinion, not a verdict. It
    # must never overwrite one. The fingerprint includes the taxonomy's kind,
    # so a rollup holding anything else under an `unknown` fingerprint holds
    # the classifier's answer, and every recurrence used to reset it to
    # `unknown` while `classified_at` stayed fresh: the classifier would not
    # re-ask for a week and propagation skips unknowns, so a transient
    # "please try again" froze its endpoint as an unretryable dead letter.
    if error_kind == "unknown":
        on_insert["error_kind"] = error_kind
    else:
        fields["error_kind"] = error_kind

    collection.update_one(
        {"fingerprint": fingerprint},
        {"$setOnInsert": on_insert, "$set": fields, "$inc": {"count": 1}},
        upsert=True,
    )


def resolved_error_kind(*, collection: Collection, fingerprint: str) -> Optional[str]:
    """The classifier's verdict for a fingerprint, if it has reached one."""
    doc = collection.find_one({"fingerprint": fingerprint}, {"error_kind": 1, "classified_by": 1})
    if not doc or doc.get("classified_by") != "llm":
        return None
    kind = doc.get("error_kind")
    return kind if kind and kind != "unknown" else None
