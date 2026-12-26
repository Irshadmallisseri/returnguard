"""Semantic candidates plus mandatory scope filters. Missing support fails closed."""

import hashlib
import json
import os
from contextlib import contextmanager

import httpx
import numpy as np

from . import DATA, qdrant
from .model import embed

DAY = "2026-03-31"
CORPUS = DATA / "policies.json"
INDEX = DATA / "vectors.npz"
# The rules were reviewed against this exact policy release.
RELEASE = "97257531ce1cde516be6570579911d61714e40601a2cc389c6012375596ede8e"
COLLECTION = f"returnguard_minilm_{RELEASE[:16]}"


def active(rows, day=DAY):
    result = {}
    for code, start, end, quote in rows:
        if start <= day and (end is None or day < end):
            if code in result:
                raise ValueError("Conflicting policy")
            result[code] = dict(source_id=f"{code}@{start}", quote=quote)
    return result


def reviewed_rows():
    raw = CORPUS.read_bytes()
    if hashlib.sha256(raw).hexdigest() != RELEASE:
        raise ValueError("Unreviewed policy")
    return json.loads(raw)


def corpus():
    return active(reviewed_rows())


@contextmanager
def backend(*, bootstrap=False):
    name = os.getenv("RETURNGUARD_RETRIEVER", "npz")
    if name == "npz":
        yield None
    elif name == "qdrant":
        port = int(os.getenv("RETURNGUARD_QDRANT_PORT", "6333"))
        url = f"http://127.0.0.1:{port}/collections/{COLLECTION}/"
        timeout = 30.0 if bootstrap else 2.0
        with httpx.Client(base_url=url, trust_env=False, timeout=timeout) as client:
            yield client
    else:
        raise ValueError("RETURNGUARD_RETRIEVER must be npz or qdrant")


def build():
    rows = reviewed_rows()
    docs = active(rows)
    with backend(bootstrap=True) as client:
        if client is not None:
            qdrant.seed(client, rows, RELEASE)
            search("return after delivery", client)
        else:
            vectors = np.stack([embed(d["quote"]) for d in docs.values()])
            np.savez(INDEX, vectors=vectors, release=RELEASE, keys=list(docs))


def search(query, client=None):
    rows = reviewed_rows()
    docs = active(rows)
    if client is not None:
        scores = qdrant.query(client, embed(query), rows, RELEASE, DAY, docs)
    else:
        with np.load(INDEX, allow_pickle=False) as index:
            if index["release"].item() != RELEASE or list(index["keys"]) != list(docs):
                raise ValueError("Stale index")
            values = index["vectors"] @ embed(query)
        if not np.isfinite(values).all():
            raise ValueError("Invalid vectors")
        scores = dict(zip(docs, values, strict=True))
    # Break ties by source order on both backends.
    return {
        key: round(float(scores[key]), 4)
        for key in sorted(docs, key=lambda key: -scores[key])[:5]
    }
