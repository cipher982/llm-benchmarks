"""One Mongo client per process, not one per loop iteration.

Each daemon loop opened and closed its own client every pass: about 44,000
connections and 13,000 authentications a day against mongod.
"""

import os

from llm_bench.scheduler import mongo


def test_mongo_client_is_shared_and_survives_close(monkeypatch):
    monkeypatch.setenv("MONGODB_URI", "mongodb://127.0.0.1:1/?connect=false&serverSelectionTimeoutMS=1")
    monkeypatch.setattr(mongo, "_SHARED_CLIENTS", {})
    first = mongo.mongo_client()
    first.close()
    second = mongo.mongo_client()
    assert first is second
    assert (os.getpid(), os.environ["MONGODB_URI"]) in mongo._SHARED_CLIENTS


def test_a_different_process_gets_its_own_client(monkeypatch):
    monkeypatch.setenv("MONGODB_URI", "mongodb://127.0.0.1:1/?connect=false&serverSelectionTimeoutMS=1")
    monkeypatch.setattr(mongo, "_SHARED_CLIENTS", {})
    parent = mongo.mongo_client()
    monkeypatch.setattr(mongo.os, "getpid", lambda: -1)
    assert mongo.mongo_client() is not parent
