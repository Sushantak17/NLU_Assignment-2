import os
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from gensim.models import Word2Vec
from sklearn.decomposition import PCA

from word2vec_scratch import (
    load_scratch_model, most_similar, cohesion_score as scratch_cohesion
)

MODELS_DIR  = os.path.join(os.path.dirname(__file__), "data", "models")
FIGURES_DIR = os.path.join(os.path.dirname(__file__), "figures")

QUERY_WORDS = ["research", "student", "phd", "exam", "professor"]

ANALOGIES = [
    ("undergraduate", "b.tech",     "postgraduate", "UG : B.Tech :: PG : ?"),
    ("faculty",       "research",   "student",      "faculty : research :: student : ?"),
    ("science",       "laboratory", "engineering",  "science : laboratory :: engineering : ?"),
]

VIZ_WORDS = [
    "research", "student", "phd", "professor", "faculty",
    "engineering", "science", "technology", "institute",
    "undergraduate", "postgraduate", "degree", "course",
    "laboratory", "publication", "jodhpur", "iit", "academic",
]


# ── Loaders ───────────────────────────────────────────────────────────────────

def load_gensim(name):
    path = os.path.join(MODELS_DIR, f"{name}.model")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Model not found: {path}\nRun train.py first.")
    return Word2Vec.load(path)


def gensim_neighbors(model, word, topn=5):
    if word not in model.wv:
        return []
    return model.wv.most_similar(word, topn=topn)


def gensim_cohesion(model, sample=200):
    vocab  = list(model.wv.index_to_key)[:sample]
    scores = []
    for w in vocab:
        nbrs = model.wv.most_similar(w, topn=5)
        scores.append(np.mean([s for _, s in nbrs]))
    return float(np.mean(scores))


def gensim_analogy(model, a, b, c):
    if any(w not in model.wv for w in [a, b, c]):
        return []
    return model.wv.most_similar(positive=[b, c], negative=[a], topn=3)


def scratch_analogy(W, vocab, id2word, a, b, c):
    if any(w not in vocab for w in [a, b, c]):
        return []
    # b - a + c
    vec = W[vocab[b]] - W[vocab[a]] + W[vocab[c]]
    norm = np.linalg.norm(vec)
    if norm < 1e-10:
        return []
    sims = W @ vec / (np.linalg.norm(W, axis=1) + 1e-10) / (norm + 1e-10)
    exclude = {vocab[a], vocab[b], vocab[c]}
    for idx in exclude:
        sims[idx] = -1
    top = np.argsort(sims)[::-1][:3]
    return [(id2word[i], float(sims[i])) for i in top]


# ── Nearest neighbors comparison ──────────────────────────────────────────────

def compare_neighbors(g_cbow, g_sg, W_cbow, W_sg, vocab, id2word):
    print("\n" + "=" * 100)
    print("  NEAREST NEIGHBORS COMPARISON  (top-5, cosine similarity)")
    print("=" * 100)
    print(f"  {'Word':<13} {'Gensim CBOW':<42} {'Scratch CBOW':<42}")
    print(f"  {'-'*97}")
    for word in QUERY_WORDS:
        gn = ", ".join(f"{w}({s:.3f})" for w, s in gensim_neighbors(g_cbow, word)) or "not in vocab"
        sn = ", ".join(f"{w}({s:.3f})" for w, s in most_similar(word, W_cbow, vocab, id2word)) or "not in vocab"
        print(f"  {word:<13} {gn:<42} {sn:<42}")

    print(f"\n  {'Word':<13} {'Gensim Skip-gram':<42} {'Scratch Skip-gram':<42}")
    print(f"  {'-'*97}")
    for word in QUERY_WORDS:
        gn = ", ".join(f"{w}({s:.3f})" for w, s in gensim_neighbors(g_sg, word)) or "not in vocab"
        sn = ", ".join(f"{w}({s:.3f})" for w, s in most_similar(word, W_sg, vocab, id2word)) or "not in vocab"
        print(f"  {word:<13} {gn:<42} {sn:<42}")


# ── Analogy comparison ────────────────────────────────────────────────────────

def compare_analogies(g_cbow, g_sg, W_cbow, W_sg, vocab, id2word):
    print("\n" + "=" * 100)
    print("  ANALOGY COMPARISON  (a : b :: c : ?)")
    print("=" * 100)
    print(f"  {'Analogy':<38} {'Gensim CBOW':<30} {'Scratch CBOW':<30}")
    print(f"  {'-'*97}")
    for a, b, c, label in ANALOGIES:
        gr = ", ".join(f"{w}({s:.3f})" for w, s in gensim_analogy(g_cbow, a, b, c)) or "skipped"
        sr = ", ".join(f"{w}({s:.3f})" for w, s in scratch_analogy(W_cbow, vocab, id2word, a, b, c)) or "skipped"
        print(f"  {label:<38} {gr:<30} {sr:<30}")

    print(f"\n  {'Analogy':<38} {'Gensim Skip-gram':<30} {'Scratch Skip-gram':<30}")
    print(f"  {'-'*97}")
    for a, b, c, label in ANALOGIES:
        gr = ", ".join(f"{w}({s:.3f})" for w, s in gensim_analogy(g_sg, a, b, c)) or "skipped"
        sr = ", ".join(f"{w}({s:.3f})" for w, s in scratch_analogy(W_sg, vocab, id2word, a, b, c)) or "skipped"
        print(f"  {label:<38} {gr:<30} {sr:<30}")


# ── Cohesion score comparison ─────────────────────────────────────────────────

def compare_cohesion(g_cbow, g_sg, W_cbow, W_sg, vocab, id2word):
    gc = gensim_cohesion(g_cbow)
    gs = gensim_cohesion(g_sg)
    sc = scratch_cohesion(W_cbow, vocab, id2word)
    ss = scratch_cohesion(W_sg, vocab, id2word)

    print("\n" + "=" * 60)
    print("  COHESION SCORE COMPARISON")
    print("=" * 60)
    print(f"  {'Model':<30} {'Cohesion Score':>15}")
    print(f"  {'-'*47}")
    print(f"  {'CBOW — Gensim':<30} {gc:>15.4f}")
    print(f"  {'CBOW — Scratch':<30} {sc:>15.4f}")
    print(f"  {'Skip-gram — Gensim':<30} {gs:>15.4f}")
    print(f"  {'Skip-gram — Scratch':<30} {ss:>15.4f}")
    print("=" * 60)

    return gc, gs, sc, ss


# ── PCA comparison plot ───────────────────────────────────────────────────────

def get_scratch_vecs(W, vocab, words):
    valid = [(w, W[vocab[w]]) for w in words if w in vocab]
    return [w for w, _ in valid], np.array([v for _, v in valid])


def get_gensim_vecs(model, words):
    valid = [(w, model.wv[w]) for w in words if w in model.wv]
    return [w for w, _ in valid], np.array([v for _, v in valid])


def plot_comparison(g_cbow, g_sg, W_cbow, W_sg, vocab, id2word):
    os.makedirs(FIGURES_DIR, exist_ok=True)

    fig, axes = plt.subplots(2, 2, figsize=(16, 14))
    fig.suptitle("Gensim vs Scratch — PCA Word Embedding Comparison",
                 fontsize=14, fontweight="bold")

    configs = [
        (axes[0][0], "CBOW — Gensim",   "gensim", g_cbow,  None,   None),
        (axes[0][1], "CBOW — Scratch",  "scratch", None,    W_cbow, vocab),
        (axes[1][0], "Skip-gram — Gensim","gensim",g_sg,   None,   None),
        (axes[1][1], "Skip-gram — Scratch","scratch",None,  W_sg,   vocab),
    ]

    # fixed color per word for consistency across plots
    colors = plt.cm.tab20(np.linspace(0, 1, len(VIZ_WORDS)))
    color_map = {w: colors[i] for i, w in enumerate(VIZ_WORDS)}

    for ax, title, src, gmodel, W, vc in configs:
        if src == "gensim":
            words, vecs = get_gensim_vecs(gmodel, VIZ_WORDS)
        else:
            words, vecs = get_scratch_vecs(W, vc, VIZ_WORDS)

        if len(vecs) < 2:
            ax.set_title(title)
            continue

        coords = PCA(n_components=2, random_state=42).fit_transform(vecs)

        for (word, (x, y)) in zip(words, coords):
            ax.scatter(x, y, color=color_map.get(word, "gray"), s=70, zorder=3)
            ax.annotate(word, (x, y), fontsize=8,
                        xytext=(4, 3), textcoords="offset points")

        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.grid(True, alpha=0.2)
        ax.set_xlabel("PC 1")
        ax.set_ylabel("PC 2")

    plt.tight_layout()
    out = os.path.join(FIGURES_DIR, "gensim_vs_scratch.png")
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"\n  comparison plot saved → {out}")


# ── Bar chart: cohesion scores ────────────────────────────────────────────────

def plot_cohesion_bar(gc, gs, sc, ss):
    os.makedirs(FIGURES_DIR, exist_ok=True)

    labels = ["CBOW\nGensim", "CBOW\nScratch", "Skip-gram\nGensim", "Skip-gram\nScratch"]
    scores = [gc, sc, gs, ss]
    colors = ["steelblue", "cornflowerblue", "darkorange", "sandybrown"]

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(labels, scores, color=colors, width=0.5, edgecolor="white")
    ax.set_ylim(0, max(scores) * 1.2)
    ax.set_ylabel("Cohesion Score", fontsize=12)
    ax.set_title("Gensim vs Scratch — Cohesion Score Comparison", fontsize=13, fontweight="bold")
    ax.grid(axis="y", alpha=0.3)

    for bar, score in zip(bars, scores):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.005,
                f"{score:.4f}", ha="center", va="bottom", fontsize=11)

    plt.tight_layout()
    out = os.path.join(FIGURES_DIR, "cohesion_comparison.png")
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  cohesion bar chart saved → {out}")


# ── Main ──────────────────────────────────────────────────────────────────────

def run():
    print("=" * 60)
    print("  GENSIM vs SCRATCH — COMPARISON")
    print("=" * 60)

    # load gensim models
    print("\n  loading gensim models...")
    g_cbow = load_gensim("cbow_d200_w5_n5")
    g_sg   = load_gensim("skipgram_d50_w3_n5")

    # load scratch models
    print("  loading scratch models...")
    W_cbow, vocab, id2word = load_scratch_model("scratch_cbow")
    W_sg,   vocab, id2word = load_scratch_model("scratch_skipgram")

    # run comparisons
    compare_neighbors(g_cbow, g_sg, W_cbow, W_sg, vocab, id2word)
    compare_analogies(g_cbow, g_sg, W_cbow, W_sg, vocab, id2word)
    gc, gs, sc, ss = compare_cohesion(g_cbow, g_sg, W_cbow, W_sg, vocab, id2word)

    # plots
    plot_comparison(g_cbow, g_sg, W_cbow, W_sg, vocab, id2word)
    plot_cohesion_bar(gc, gs, sc, ss)

    print("\n  DONE ✓")


if __name__ == "__main__":
    run()
