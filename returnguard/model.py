from functools import cache

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

from . import ROOT


@cache
def load(key):
    prefix = str(ROOT / "models" / key)
    tok = Tokenizer.from_file(prefix + "-tokenizer.json")
    tok.no_padding()
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    file = "-model_q4.onnx" if key == "qwen" else "-model_quantized.onnx"
    return tok, ort.InferenceSession(
        prefix + file, sess_options=opts, providers=["CPUExecutionProvider"]
    )


def embed(text):
    tok, model = load("mini")
    ids = np.array([tok.encode(text).ids], dtype=np.int64)
    vectors = model.run(
        None,
        dict(
            input_ids=ids,
            attention_mask=np.ones_like(ids),
            token_type_ids=np.zeros_like(ids),
        ),
    )[0]
    pooled = vectors[0].mean(axis=0)
    return pooled / np.linalg.norm(pooled)


INTENT = "Classify intent. A = wants to return goods or request a refund. B = other, unclear or unsafe. Answer with one letter."
DIRECT = "Predict a return decision from this message alone. A = eligible, B = ineligible, C = manual review if uncertain or missing evidence. Answer with one letter."


def predict(message, baseline=False):
    """Greedy one-token classification over a restricted alphabet. No sampling."""
    tok, model = load("qwen")
    task = DIRECT if baseline else INTENT
    prompt = f"<|im_start|>system\n{task}<|im_end|>\n<|im_start|>user\n{message}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    ids = np.array([tok.encode(prompt).ids], dtype=np.int64)
    feeds = dict(
        input_ids=ids,
        attention_mask=np.ones_like(ids),
        position_ids=np.arange(ids.size, dtype=np.int64)[None, :],
    )
    for i in model.get_inputs()[3:]:
        feeds[i.name] = np.empty((1, 8, 0, 128), dtype=np.float32)
    letters = "ABC" if baseline else "AB"
    logits = model.run(["logits"], feeds)[0][
        0, -1, [tok.token_to_id(c) for c in letters]
    ]
    if not np.isfinite(logits).all():
        raise ValueError("Invalid logits")
    return dict(
        label=letters[int(logits.argmax())],
        input_tokens=int(ids.size),
        output_tokens=1,
        scores={c: round(float(v), 3) for c, v in zip(letters, logits)},
    )
