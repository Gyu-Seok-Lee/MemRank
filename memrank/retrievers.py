"""Retrievers over one conversation's memory units.

Every retriever exposes `scores(query) -> np.ndarray` (one score per unit,
higher is better) so that fusion methods can combine them.
"""
from __future__ import annotations

import importlib.util

import math
import re
from collections import Counter
from pathlib import Path

import numpy as np

# Small English stopword list (keeps the code dependency-free).
STOPWORDS = set("""
a an the and or but if then else of to in on at by for with about against between into through
during before after above below from up down out off over under again further once here there
when where why how all any both each few more most other some such no nor not only own same so
than too very s t can will just don should now is am are was were be been being have has had
having do does did doing i me my myself we our ours ourselves you your yours yourself yourselves
he him his himself she her hers herself it its itself they them their theirs themselves what
which who whom this that these those would could also
""".split())

_TOK = re.compile(r"[a-z0-9]+")


def _stem(w: str) -> str:
    """Very light suffix stripping (plural/ing/ed), enough to match
    "paint"/"painted"/"painting" without an NLTK dependency."""
    for _ in range(2):  # e.g. "paintings" -> "painting" -> "paint"
        for suf in ("ing", "ed", "es", "s"):
            if len(w) > len(suf) + 3 and w.endswith(suf):
                w = w[: -len(suf)]
                break
        else:
            break
    return w


def tokenize(text: str, stem: bool = True) -> list[str]:
    """Lowercase alphanumeric tokens without stopwords, optionally with light suffix stripping (_stem)."""
    toks = [t for t in _TOK.findall(text.lower()) if t not in STOPWORDS]
    return [_stem(t) for t in toks] if stem else toks


class BM25:
    """Okapi BM25 (Robertson & Zaragoza, 2009) with the Lucene-style IDF
    log(1 + (N - df + 0.5) / (df + 0.5))."""

    name = "bm25"

    def __init__(self, docs: list[str], k1: float = 1.2, b: float = 0.75):
        self.k1, self.b = k1, b
        self.docs = [tokenize(d) for d in docs]
        self.N = len(self.docs)
        self.dl = np.array([len(d) for d in self.docs], dtype=float)
        self.avgdl = float(self.dl.mean()) if self.N else 0.0
        self.tf = [Counter(d) for d in self.docs]
        df = Counter(t for d in self.docs for t in set(d))
        self.idf = {t: math.log(1 + (self.N - n + 0.5) / (n + 0.5)) for t, n in df.items()}

    def weighted_scores(self, qweights: dict[str, float]) -> np.ndarray:
        """BM25 scores for a weighted bag of query terms (used by RM3)."""
        s = np.zeros(self.N)
        norm = self.k1 * (1 - self.b + self.b * self.dl / max(self.avgdl, 1e-9))
        for t, w in qweights.items():
            idf = self.idf.get(t)
            if idf is None:
                continue
            f = np.array([tf.get(t, 0) for tf in self.tf], dtype=float)
            s += w * idf * f * (self.k1 + 1) / (f + norm)
        return s

    def scores(self, query: str) -> np.ndarray:
        return self.weighted_scores({t: 1.0 for t in set(tokenize(query))})


class BM25RM3(BM25):
    """BM25 + RM3 pseudo-relevance feedback (Lavrenko & Croft 2001; Abdul-Jaleel et al. 2004).
    Expands the query with the top `n_terms` terms of a relevance model estimated
    from the top `fb_docs` BM25 results, interpolated with weight `orig_weight`."""

    name = "bm25+rm3"

    def __init__(self, docs: list[str], fb_docs: int = 5, n_terms: int = 10,
                 orig_weight: float = 0.6, **kw):
        super().__init__(docs, **kw)
        self.fb_docs, self.n_terms, self.orig_weight = fb_docs, n_terms, orig_weight

    def scores(self, query: str) -> np.ndarray:
        q = set(tokenize(query))
        first = BM25.scores(self, query)
        top = np.argsort(-first)[: self.fb_docs]
        w = np.exp(first[top] - first[top].max())  # softmax-style doc weights
        w = w / w.sum()
        rm: Counter = Counter()
        for wd, di in zip(w, top):
            L = max(len(self.docs[di]), 1)
            for t, c in self.tf[di].items():
                rm[t] += wd * c / L
        exp = dict(rm.most_common(self.n_terms))
        z = sum(exp.values()) or 1.0
        qw = {t: self.orig_weight / len(q) for t in q} if q else {}
        for t, v in exp.items():
            qw[t] = qw.get(t, 0.0) + (1 - self.orig_weight) * v / z
        return self.weighted_scores(qw)


class QLDirichlet:
    """Query likelihood with Dirichlet prior smoothing (Zhai & Lafferty 2001)."""

    name = "ql-dirichlet"

    def __init__(self, docs: list[str], mu: float = 50.0):
        self.mu = mu
        self.docs = [tokenize(d) for d in docs]
        self.tf = [Counter(d) for d in self.docs]
        self.dl = np.array([len(d) for d in self.docs], dtype=float)
        cf = Counter(t for d in self.docs for t in d)
        tot = sum(cf.values())
        self.pc = {t: c / tot for t, c in cf.items()}

    def scores(self, query: str) -> np.ndarray:
        s = np.zeros(len(self.docs))
        for t in tokenize(query):
            pc = self.pc.get(t)
            if pc is None:
                continue
            f = np.array([tf.get(t, 0) for tf in self.tf], dtype=float)
            s += np.log((f + self.mu * pc) / (self.dl + self.mu))
        return s


class TfidfSpace:
    """TF-IDF vector space (sublinear tf, smoothed idf, L2 norm) with an optional
    LSA projection (truncated SVD). Fit once on a background corpus; documents
    and queries are then mapped into the same space."""

    def __init__(self, corpus: list[str], lsa_dim: int | None = None, min_df: int = 2):
        toks = [tokenize(d) for d in corpus]
        df = Counter(t for d in toks for t in set(d))
        self.vocab = {t: i for i, t in enumerate(sorted(t for t, n in df.items() if n >= min_df))}
        N = len(toks)
        self.idf = np.zeros(len(self.vocab))
        for t, i in self.vocab.items():
            self.idf[i] = math.log((1 + N) / (1 + df[t])) + 1
        self.P = None
        if lsa_dim:
            X = self._tfidf(toks)
            _, _, Vt = np.linalg.svd(X, full_matrices=False)
            self.P = Vt[:lsa_dim].T  # vocab x k

    def _tfidf(self, toks: list[list[str]]) -> np.ndarray:
        X = np.zeros((len(toks), len(self.vocab)))
        for r, d in enumerate(toks):
            for t, c in Counter(d).items():
                i = self.vocab.get(t)
                if i is not None:
                    X[r, i] = 1 + math.log(c)
        X *= self.idf
        n = np.linalg.norm(X, axis=1, keepdims=True)
        return X / np.maximum(n, 1e-12)

    def embed(self, texts: list[str]) -> np.ndarray:
        """Rows of the TF-IDF (or LSA) space for the given texts, L2-normalized."""
        X = self._tfidf([tokenize(t) for t in texts])
        if self.P is not None:
            X = X @ self.P
            X /= np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)
        return X


class VectorSpace:
    """Cosine ranking in a TF-IDF or LSA space fit on a background corpus."""
    def __init__(self, docs: list[str], space: TfidfSpace, name: str):
        self.name, self.space = name, space
        self.D = space.embed(docs)

    def encode_queries(self, queries: list[str]) -> np.ndarray:
        """Query vectors in the same TF-IDF or LSA space as the memories, L2-normalized."""
        return self.space.embed(queries)

    def scores(self, query: str) -> np.ndarray:
        return self.D @ self.encode_queries([query])[0]


# Query/passage prefixes recommended by each model card.
DENSE_MODELS = {
    "bge-small": ("BAAI/bge-small-en-v1.5",
                  "Represent this sentence for searching relevant passages: ", ""),
    "e5-small": ("intfloat/e5-small-v2", "query: ", "passage: "),
    "minilm": ("sentence-transformers/all-MiniLM-L6-v2", "", ""),
    # Static word vectors (GloVe 6B, 300d): averaged over non-stopword tokens.
    "glove": ("glove-wiki-gigaword-300", "", ""),
}

MODEL_DIR = Path(__file__).resolve().parent.parent / "data" / "models"
_MODEL_CACHE: dict = {}


class OnnxMiniLM:
    """all-MiniLM-L6-v2 exported to ONNX (the copy chromadb ships), with mean
    pooling as in sentence-transformers. Used when Hugging Face is unreachable;
    download with scripts/download_models.sh."""

    def __init__(self, path: Path, max_len: int = 256):
        import onnxruntime as ort
        from tokenizers import Tokenizer
        self.tok = Tokenizer.from_file(str(path / "tokenizer.json"))
        self.tok.enable_truncation(max_len)
        self.tok.enable_padding(pad_id=0, pad_token="[PAD]")
        so = ort.SessionOptions()
        so.log_severity_level = 3
        self.sess = ort.InferenceSession(str(path / "model.onnx"), so,
                                         providers=["CPUExecutionProvider"])

    def encode(self, texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False):
        out = []
        for i in range(0, len(texts), batch_size):
            enc = self.tok.encode_batch(list(texts[i:i + batch_size]))
            ids = np.array([e.ids for e in enc], dtype=np.int64)
            mask = np.array([e.attention_mask for e in enc], dtype=np.int64)
            h = self.sess.run(None, {"input_ids": ids, "attention_mask": mask,
                                     "token_type_ids": np.zeros_like(ids)})[0]
            m = mask[..., None].astype(np.float32)
            out.append((h * m).sum(1) / np.clip(m.sum(1), 1e-9, None))
        e = np.vstack(out).astype(np.float32)
        return e / np.linalg.norm(e, axis=1, keepdims=True) if normalize_embeddings else e


class GloveAverage:
    """Mean of GloVe vectors over the non-stopword tokens of a text."""

    def __init__(self, path: Path):
        npy, vocab = path.with_suffix(".npy"), path.with_suffix(".vocab")
        if not npy.exists():
            import gzip
            words, vecs = [], []
            with gzip.open(path, "rt", encoding="utf8") as f:
                first = f.readline().split()
                if len(first) != 2:  # no word2vec header line
                    words.append(first[0])
                    vecs.append(np.asarray(first[1:], dtype=np.float32))
                for line in f:
                    w, *v = line.rstrip().split(" ")
                    words.append(w)
                    vecs.append(np.asarray(v, dtype=np.float32))
            np.save(npy, np.vstack(vecs))
            vocab.write_text("\n".join(words), encoding="utf8")
        self.V = np.load(npy, mmap_mode="r")
        self.idx = {w: i for i, w in enumerate(vocab.read_text(encoding="utf8").split("\n"))}

    def encode(self, texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False):
        out = np.zeros((len(texts), self.V.shape[1]), dtype=np.float32)
        for j, t in enumerate(texts):
            ids = [self.idx[w] for w in _TOK.findall(t.lower())
                   if w not in STOPWORDS and w in self.idx]
            if ids:
                out[j] = np.asarray(self.V[ids]).mean(0)
        if normalize_embeddings:
            out /= np.clip(np.linalg.norm(out, axis=1, keepdims=True), 1e-9, None)
        return out


def dense_available(key: str) -> bool:
    """True if the model can be loaded: from Hugging Face via sentence-transformers,
    or from the local copies that scripts/download_models.sh fetches."""
    if key in ("minilm", "glove") and key not in _MODEL_CACHE:
        local = (MODEL_DIR / "minilm-onnx" / "onnx" / "model.onnx" if key == "minilm"
                 else MODEL_DIR / "glove-wiki-gigaword-300.gz")
        if not local.exists() and (key == "glove" or importlib.util.find_spec("sentence_transformers") is None):
            name = "MiniLM" if key == "minilm" else "GloVe"
            print(f"[skip] {name} not downloaded (run `bash scripts/download_models.sh`); "
                  + ("hybrid uses BM25 only" if key == "minilm" else "GloVe baseline skipped"))
            return False
    try:
        get_encoder(key)
        return True
    except Exception as e:  # noqa: BLE001
        print(f"[skip] dense model {key} unavailable: {type(e).__name__}: {str(e)[:120]}")
        return False


ENCODER_BACKEND: dict[str, str] = {}


def get_encoder(key: str):
    """Load (once) the encoder for a dense model key: "glove", "minilm", or a DENSE_MODELS entry."""
    if key not in _MODEL_CACHE:
        if key == "glove":
            path = MODEL_DIR / "glove-wiki-gigaword-300.gz"
            if not path.exists():
                raise FileNotFoundError(f"{path} (run scripts/download_models.sh)")
            _MODEL_CACHE[key], ENCODER_BACKEND[key] = GloveAverage(path), "GloVe 6B 300d (gensim-data)"
            return _MODEL_CACHE[key]
        onnx = MODEL_DIR / "minilm-onnx" / "onnx"
        if key == "minilm" and (onnx / "model.onnx").exists():
            # The copy every reported number uses; preferred so results match on every machine.
            _MODEL_CACHE[key] = OnnxMiniLM(onnx)
            ENCODER_BACKEND[key] = "all-MiniLM-L6-v2 ONNX (chromadb copy, onnxruntime)"
            return _MODEL_CACHE[key]
        if key not in DENSE_MODELS:
            raise KeyError(f"unknown dense model {key}")
        from sentence_transformers import SentenceTransformer  # optional; needs Hugging Face access
        _MODEL_CACHE[key] = SentenceTransformer(DENSE_MODELS[key][0], device="cpu")
        ENCODER_BACKEND[key] = f"{DENSE_MODELS[key][0]} (sentence-transformers)"
    return _MODEL_CACHE[key]


class Dense:
    """Bi-encoder retrieval with cosine similarity (normalized embeddings)."""

    def __init__(self, docs: list[str], model_key: str = "minilm"):
        self.name = model_key
        self.model = get_encoder(model_key)
        _, self.qp, self.dp = DENSE_MODELS[model_key]
        self.D = self.model.encode([self.dp + d for d in docs], batch_size=64,
                                   normalize_embeddings=True, show_progress_bar=False)

    def encode_queries(self, queries: list[str]) -> np.ndarray:
        """Normalized query embeddings (with the model's query prefix, if any)."""
        return self.model.encode([self.qp + q for q in queries], batch_size=64,
                                 normalize_embeddings=True, show_progress_bar=False)

    def scores(self, query: str) -> np.ndarray:
        return self.D @ self.encode_queries([query])[0]


# ---------------- fusion ----------------

def rrf(score_lists: list[np.ndarray], k: int = 60) -> np.ndarray:
    """Reciprocal Rank Fusion (Cormack et al., SIGIR 2009)."""
    out = np.zeros_like(score_lists[0], dtype=float)
    for s in score_lists:
        ranks = np.empty(len(s), dtype=float)
        ranks[np.argsort(-s, kind="stable")] = np.arange(1, len(s) + 1)
        out += 1.0 / (k + ranks)
    return out


def minmax(s: np.ndarray) -> np.ndarray:
    """Min-max normalize scores to [0, 1] (all zeros if they are constant)."""
    lo, hi = float(s.min()), float(s.max())
    return np.zeros_like(s) if hi - lo < 1e-12 else (s - lo) / (hi - lo)


def linear_fusion(sparse: np.ndarray, dense: np.ndarray, alpha: float = 0.5) -> np.ndarray:
    """alpha * dense + (1 - alpha) * sparse, after per-query min-max normalization."""
    return alpha * minmax(dense) + (1 - alpha) * minmax(sparse)
