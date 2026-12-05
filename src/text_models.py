"""Word cloud and Word2Vec written with the allowed libraries only (numpy, matplotlib).

The lab book's library list does not include `wordcloud` or `gensim`, and the lecturer
answered in the course chat that methods missing from the allowed libraries must be
implemented by the student on top of those libraries. This module does that for the
two text-chapter items that used to rely on them.
"""

from __future__ import annotations

from collections import Counter

import matplotlib.pyplot as plt
import numpy as np


# ---------------------------------------------------------------------------- word cloud

def draw_word_cloud(ax: plt.Axes, frequencies: dict[str, int], cmap: str = "viridis",
                    seed: int = 0, min_size: float = 9, max_size: float = 46) -> int:
    """Draw a word cloud of `frequencies` on `ax` and return the number of words placed.

    Font size grows with the square root of the frequency. Words are placed from the most
    to the least frequent: each one walks an Archimedean spiral out from the centre of the
    axes until its bounding box overlaps no word already placed. A word that finds no free
    spot inside the axes is left out. Call this after the figure layout is final
    (for example after `tight_layout`), because positions are measured in pixels.
    """
    fig = ax.figure
    renderer = fig.canvas.get_renderer()
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    x0, y0, x1, y1 = ax.bbox.extents
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    to_data = ax.transData.inverted()

    items = sorted(frequencies.items(), key=lambda kv: kv[1], reverse=True)
    if not items:
        return 0
    f_max, f_min = items[0][1], items[-1][1]
    colours = plt.get_cmap(cmap)
    rng = np.random.default_rng(seed)
    placed: list[tuple[float, float, float, float]] = []

    def free(box: tuple[float, float, float, float]) -> bool:
        a0, b0, a1, b1 = box
        if a0 < x0 or b0 < y0 or a1 > x1 or b1 > y1:
            return False
        return all(a1 <= p0 or a0 >= p1 or b1 <= q0 or b0 >= q1 for p0, q0, p1, q1 in placed)

    for word, freq in items:
        scale = 1.0 if f_max == f_min else (np.sqrt(freq) - np.sqrt(f_min)) / (np.sqrt(f_max) - np.sqrt(f_min))
        size = min_size + scale * (max_size - min_size)
        text = ax.text(0.5, 0.5, word, fontsize=size, ha="center", va="center", fontweight="bold",
                       color=colours(0.45 + 0.55 * scale))
        extent = text.get_window_extent(renderer)
        w, h = extent.width + 2, extent.height + 2
        start = rng.uniform(0, 2 * np.pi)
        for step in range(4000):
            theta = start + 0.1 * step
            r = 1.5 * 0.1 * step
            px, py = cx + r * np.cos(theta), cy + 0.6 * r * np.sin(theta)
            box = (px - w / 2, py - h / 2, px + w / 2, py + h / 2)
            if free(box):
                placed.append(box)
                text.set_position(to_data.transform((px, py)))
                break
            if r > max(x1 - x0, y1 - y0):
                text.remove()
                break
        else:
            text.remove()
    return len(placed)


# ---------------------------------------------------------------------------- Word2Vec

def _scatter_add(target: np.ndarray, rows: np.ndarray, values: np.ndarray) -> None:
    """target[rows] += values, adding up repeated rows (a faster np.add.at)."""
    uniq, inverse = np.unique(rows, return_inverse=True)
    summed = np.zeros((len(uniq), values.shape[1]), dtype=values.dtype)
    order = np.argsort(inverse, kind="stable")
    bounds = np.searchsorted(inverse[order], np.arange(len(uniq)))
    summed[:] = np.add.reduceat(values[order], bounds, axis=0)
    target[uniq] += summed


class SkipGramWord2Vec:
    """Skip-gram Word2Vec with negative sampling, trained with mini-batch SGD in numpy.

    For a centre word c and a context word o, the model maximises
    log sigma(u_o . v_c) + sum_k log sigma(-u_k . v_c), where v are the input (word)
    vectors, u the output vectors and the k negative words are drawn from the unigram
    distribution raised to the power 3/4 (Mikolov et al., 2013). The window size of each
    centre word is drawn uniformly from 1..window, as in the original implementation, so
    nearer words are used more often. Frequent words are subsampled with threshold `sample`.
    """

    def __init__(self, vector_size: int = 100, window: int = 5, min_count: int = 2, negative: int = 5,
                 epochs: int = 20, lr: float = 0.025, batch_size: int = 1024, sample: float = 1e-3,
                 seed: int = 0):
        self.vector_size, self.window, self.min_count = vector_size, window, min_count
        self.negative, self.epochs, self.lr = negative, epochs, lr
        self.batch_size, self.sample, self.seed = batch_size, sample, seed

    def _pairs(self, docs_idx: list[np.ndarray], rng: np.random.Generator) -> np.ndarray:
        """All (centre, context) pairs of one epoch, after subsampling, as an (n, 2) array."""
        words = np.concatenate(docs_idx) if docs_idx else np.empty(0, dtype=np.int64)
        doc_id = np.repeat(np.arange(len(docs_idx)), [len(d) for d in docs_idx])
        if self.sample > 0 and len(words):
            keep = rng.random(len(words)) < self._keep_prob[words]
            words, doc_id = words[keep], doc_id[keep]
        spans = rng.integers(1, self.window + 1, size=len(words))
        centres, contexts = [], []
        for d in range(1, self.window + 1):
            i = np.arange(len(words) - d)
            j = i + d
            same_doc = doc_id[i] == doc_id[j]
            right = same_doc & (spans[i] >= d)           # context to the right of centre i
            left = same_doc & (spans[j] >= d)            # context to the left of centre j
            centres += [words[i[right]], words[j[left]]]
            contexts += [words[j[right]], words[i[left]]]
        return np.column_stack([np.concatenate(centres), np.concatenate(contexts)])

    def fit(self, docs: list[list[str]]) -> "SkipGramWord2Vec":
        rng = np.random.default_rng(self.seed)
        counts = Counter(w for d in docs for w in d)
        self.index_to_key = [w for w, c in counts.most_common() if c >= self.min_count]
        self.key_to_index = {w: i for i, w in enumerate(self.index_to_key)}
        freq = np.array([counts[w] for w in self.index_to_key], dtype=float)
        share = freq / freq.sum()
        self._keep_prob = np.minimum(1.0, np.sqrt(self.sample / share) + self.sample / share) \
            if self.sample > 0 else np.ones_like(share)
        noise = freq ** 0.75
        self._noise = noise / noise.sum()
        # Unigram table: sampling a uniform index into it draws words with probability _noise.
        table = np.repeat(np.arange(len(freq)), np.round(self._noise * 1_000_000).astype(np.int64))
        V, D = len(self.index_to_key), self.vector_size
        self.vectors = ((rng.random((V, D)) - 0.5) / D).astype(np.float32)
        out = np.zeros((V, D), dtype=np.float32)
        docs_idx = [np.array([self.key_to_index[w] for w in d if w in self.key_to_index], dtype=np.int64)
                    for d in docs]

        def sigmoid(x: np.ndarray) -> np.ndarray:
            return 1.0 / (1.0 + np.exp(-np.clip(x, -10, 10)))

        self.loss_history = []
        total_epochs = self.epochs
        for epoch in range(total_epochs):
            pairs = self._pairs(docs_idx, rng)
            pairs = pairs[rng.permutation(len(pairs))]
            lr = self.lr * (1 - epoch / total_epochs) + 1e-4
            epoch_loss = 0.0
            for start in range(0, len(pairs), self.batch_size):
                batch = pairs[start:start + self.batch_size]
                c, o = batch[:, 0], batch[:, 1]
                neg = table[rng.integers(0, len(table), size=(len(batch), self.negative))]
                targets = np.concatenate([o[:, None], neg], axis=1)          # (B, 1 + K)
                labels = np.zeros(targets.shape, dtype=np.float32)
                labels[:, 0] = 1.0
                v = self.vectors[c]                                           # (B, D)
                u = out[targets]                                              # (B, 1 + K, D)
                score = sigmoid(np.einsum("bkd,bd->bk", u, v))
                grad = (score - labels).astype(np.float32)                   # d loss / d (u . v)
                epoch_loss -= float(np.log(score[:, 0] + 1e-7).sum() + np.log(1 - score[:, 1:] + 1e-7).sum())
                grad_v = np.einsum("bk,bkd->bd", grad, u)
                grad_u = grad[:, :, None] * v[:, None, :]
                _scatter_add(self.vectors, c, -lr * grad_v)
                _scatter_add(out, targets.ravel(), -lr * grad_u.reshape(-1, D))
            self.loss_history.append(epoch_loss / max(len(pairs), 1))
        self._unit = self.vectors / np.maximum(np.linalg.norm(self.vectors, axis=1, keepdims=True), 1e-9)
        return self

    def __contains__(self, word: str) -> bool:
        return word in self.key_to_index

    def __getitem__(self, word: str) -> np.ndarray:
        return self.vectors[self.key_to_index[word]]

    def most_similar(self, word: str, topn: int = 10) -> list[tuple[str, float]]:
        sims = self._unit @ self._unit[self.key_to_index[word]]
        order = [i for i in np.argsort(-sims) if self.index_to_key[i] != word][:topn]
        return [(self.index_to_key[i], float(sims[i])) for i in order]
