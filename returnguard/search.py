"""Semantic candidates plus mandatory scope filters. Missing support fails closed."""

import hashlib
import json

import numpy as np

from . import DATA
from .model import embed

DAY = "2026-03-31"
CORPUS = DATA / "policies.json"
INDEX = DATA / "vectors.npz"
# The rules were reviewed against this exact policy release.
RELEASE = "97257531ce1cde516be6570579911d61714e40601a2cc389c6012375596ede8e"


def active(rows):
    result = {}
    for code, start, end, quote in rows:
        if start <= DAY and (end is None or DAY < end):
            if code in result:
                raise ValueError("Conflicting policy")
            result[code] = dict(source_id=f"{code}@{start}", quote=quote)
    return result


def corpus():
    raw = CORPUS.read_bytes()
    docs = active(json.loads(raw))
    if hashlib.sha256(raw).hexdigest() != RELEASE:
        raise ValueError("Unreviewed policy")
    return docs


def build():
    docs = corpus()
    vectors = np.stack([embed(d["quote"]) for d in docs.values()])
    np.savez(INDEX, vectors=vectors, release=RELEASE, keys=list(docs))


def search(query):
    docs = corpus()
    with np.load(INDEX, allow_pickle=False) as index:
        if index["release"].item() != RELEASE or list(index["keys"]) != list(docs):
            raise ValueError("Stale index")
        scores = index["vectors"] @ embed(query)
    if not np.isfinite(scores).all():
        raise ValueError("Invalid vectors")
    return {
        key: round(float(score), 4)
        for key, score in sorted(zip(docs, scores, strict=True), key=lambda p: -p[1])[
            :5
        ]
    }
