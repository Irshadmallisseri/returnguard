"""Qdrant stores candidates. Only the reviewed local file supplies citations."""

import math
from datetime import date

import httpx

from .model import embed


def payload(row, release):
    code, start, end, _ = row
    return {
        "release": release,
        "source_id": f"{code}@{start}",
        "start": date.fromisoformat(start).toordinal(),
        "end": date.fromisoformat(end).toordinal() if end else date.max.toordinal() + 1,
    }


def seed(client, rows, release):
    """One retry for transport failure. Recheck creation and upsert the same IDs."""
    try:
        _load(client, rows, release)
    except httpx.TransportError:
        _load(client, rows, release)


def _load(client, rows, release):
    collection = client.get("")
    if collection.status_code == 404:
        created = client.put("", json={"vectors": {"size": 384, "distance": "Cosine"}})
        if created.status_code != 409:
            created.raise_for_status()
        # A timed-out create may have completed before the second attempt.
        collection = client.get("")
    vectors = collection.raise_for_status().json()["result"]["config"]["params"][
        "vectors"
    ]
    if vectors["size"] != 384 or vectors["distance"] != "Cosine":
        raise ValueError("Unexpected collection schema")
    points = [
        {"id": i, "vector": embed(row[3]).tolist(), "payload": payload(row, release)}
        for i, row in enumerate(rows, start=1)
    ]
    result = client.put("points?wait=true", json={"points": points}).raise_for_status()
    if result.json()["result"]["status"] != "completed":
        raise ValueError("Incomplete policy load")


def query(client, vector, rows, release, day, docs):
    """Check all eight active records in this small corpus before taking top five."""
    on = date.fromisoformat(day).toordinal()
    request = {
        "query": vector.tolist(),
        "filter": {
            "must": [
                {"key": "release", "match": {"value": release}},
                {"key": "start", "range": {"lte": on}},
                {"key": "end", "range": {"gt": on}},
            ]
        },
        "params": {"exact": True},
        "with_payload": True,
        "limit": len(docs) + 1,
    }
    response = client.post("points/query", json=request).raise_for_status()
    points = response.json()["result"]["points"]
    scores = {}
    for point in points:
        idx = point["id"]
        score = point["score"]
        if type(idx) is not int or not 1 <= idx <= len(rows):
            raise ValueError("Unknown policy ID")
        row = rows[idx - 1]
        code = row[0]
        expected = payload(row, release)
        if (
            code in scores
            or point["payload"] != expected
            or expected["source_id"] != docs.get(code, {}).get("source_id")
            or type(score) not in (float, int)
            or not math.isfinite(score)
            or abs(score) > 1.00001
        ):
            raise ValueError("Invalid policy match")
        scores[code] = score
    if not scores or scores.keys() != docs.keys():
        raise ValueError("Incomplete active policy")
    return scores
