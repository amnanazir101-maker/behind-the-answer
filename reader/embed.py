"""Sentence embeddings on the CPU (fastembed, ONNX).      python -m reader.embed minilm bge multi

The same reason text is embedded only once. Vectors are stored as float16 in data/emb_<name>.npy, in the order of data/answers.csv.gz."""

import sys
import time

import numpy as np

from .data import ROOT, load

MODELS = {
    "minilm": "sentence-transformers/all-MiniLM-L6-v2",
    "bge": "BAAI/bge-small-en-v1.5",
    "multi": "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
    "potion": "minishlab/potion-base-8M",
}
_cache = {}


def encoder(name: str):
    if name not in _cache:
        from fastembed import TextEmbedding
        _cache[name] = TextEmbedding(MODELS[name], threads=4)
    return _cache[name]


def embed(texts: list[str], name: str = "minilm", batch: int = 64) -> np.ndarray:
    v = np.asarray(list(encoder(name).embed(texts, batch_size=batch)), dtype=np.float32)
    return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9)


def stored(name: str) -> np.ndarray:
    return np.load(ROOT / "data" / f"emb_{name}.npy").astype(np.float32)


def main() -> None:
    t = load()
    texts = t.reason.str.lower()
    uniq = sorted(texts.unique(), key=len)  # similar lengths together: less padding
    for name in sys.argv[1:] or ["minilm"]:
        t0 = time.time()
        encoder(name)
        print(name, "ready", round(time.time() - t0), "s,", len(uniq), "different texts", flush=True)
        out, t0 = [], time.time()
        for i in range(0, len(uniq), 4096):
            out.append(embed(uniq[i:i + 4096], name))
            print("  ", min(i + 4096, len(uniq)), round(time.time() - t0), "s", flush=True)
        pos = {x: i for i, x in enumerate(uniq)}
        v = np.vstack(out)[[pos[x] for x in texts]]
        np.save(ROOT / "data" / f"emb_{name}.npy", v.astype(np.float16))
        print(name, "saved", v.shape, round(time.time() - t0), "s", flush=True)


if __name__ == "__main__":
    main()
