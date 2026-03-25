import os
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from gensim.models import Word2Vec
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

MODELS_DIR  = os.path.join(os.path.dirname(__file__), "data", "models")
FIGURES_DIR = os.path.join(os.path.dirname(__file__), "figures")

BEST_CBOW = "cbow_d200_w5_n5"
BEST_SG   = "skipgram_d50_w3_n5"

# 'exam' not in vocab and the closest available form is 'examination'
QUERY_WORDS = ["research", "student", "phd", "exam", "professor"]

# UG:B.Tech :: PG:?   |   faculty:research :: student:?   |   science:laboratory :: engineering:?
ANALOGIES = [
    ("undergraduate", "b.tech",      "postgraduate",  "UG : B.Tech :: PG : ?"),
    ("faculty",       "research",    "student",       "faculty : research :: student : ?"),
    ("science",       "laboratory",  "engineering",   "science : laboratory :: engineering : ?"),
]

# four semantically distinct groups for visualization — all words confirmed in vocab
VIZ_GROUPS = {
    "Academic Programs": ["undergraduate", "postgraduate", "degree",
                          "curriculum", "semester", "course", "academic", "admission"],
    "Research":          ["research", "laboratory", "publication", "journal",
                          "science", "technology", "engineering", "thesis"],
    "People":            ["student", "professor", "faculty", "scholar",
                          "researcher", "internship", "phd", "graduate"],
    "Institute":         ["institute", "department", "jodhpur",
                          "technology", "school", "scholarship", "iit", "indian"],
}

# Loads a trained Word2Vec model from disk
def load_model(name):
    path = os.path.join(MODELS_DIR, f"{name}.model")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Model not found: {path}\nRun train.py first.")
    return Word2Vec.load(path)

# Finds and prints the most similar words for given query words
def nearest_neighbors(model, words, topn=5):
    print("\n  Top-5 Nearest Neighbors:")
    print(f"  {'Word':<16} {'Neighbors (cosine similarity)'}")
    print(f"  {'-'*65}")
    for word in words:
        if word not in model.wv:
            print(f"  {word:<16} not in vocabulary")
            continue
        neighbors = model.wv.most_similar(word, topn=topn)
        nb_str    = ",  ".join(f"{w} ({s:.3f})" for w, s in neighbors)
        print(f"  {word:<16} {nb_str}")

# Solves analogy tasks (a : b :: c : ?) using the model
def run_analogies(model, analogies):
    print("\n  Analogy Experiments  (a : b :: c : ?):")
    print(f"  {'-'*65}")
    for a, b, c, label in analogies:
        missing = [w for w in [a, b, c] if w not in model.wv]
        if missing:
            print(f"  {label:<40} skipped — {missing} not in vocab")
            continue
        try:
            results = model.wv.most_similar(positive=[b, c], negative=[a], topn=3)
            top     = ",  ".join(f"{w} ({s:.3f})" for w, s in results)
            print(f"  {label:<40} → {top}")
        except Exception as e:
            print(f"  {label:<40} error: {e}")

# Filters only words that exist in the model vocabulary
def get_valid(model, groups):
    return {g: [w for w in words if w in model.wv] for g, words in groups.items()}

# Reduces high-dimensional vectors to 2D using PCA or t-SNE
def project(vecs, method):
    if method == "pca":
        return PCA(n_components=2, random_state=42).fit_transform(vecs)
    # t-SNE: pre-reduce with PCA for stability, clamp perplexity for small n
    n_pre  = min(10, vecs.shape[0] - 1, vecs.shape[1])
    pre    = PCA(n_components=n_pre, random_state=42).fit_transform(vecs)
    perp   = min(5, len(vecs) - 1)
    return TSNE(n_components=2, perplexity=perp,
                random_state=42, max_iter=1000).fit_transform(pre)

# Plots word embeddings in 2D space for visualization
def plot_projection(model, groups, method, ax, title):
    valid     = get_valid(model, groups)
    all_words = [w for wlist in valid.values() for w in wlist]
    all_vecs  = np.array([model.wv[w] for w in all_words])
    coords    = project(all_vecs, method)

    colors  = plt.cm.Set1(np.linspace(0, 0.8, len(valid)))
    patches = []
    idx     = 0

    for (group, words), color in zip(valid.items(), colors):
        for word in words:
            x, y = coords[idx]
            ax.scatter(x, y, color=color, s=70, zorder=3)
            ax.annotate(word, (x, y), fontsize=7.5,
                        xytext=(4, 3), textcoords="offset points")
            idx += 1
        patches.append(mpatches.Patch(color=color, label=group))

    ax.legend(handles=patches, fontsize=8, loc="best")
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.grid(True, alpha=0.2)
    ax.set_xlabel("Component 1")
    ax.set_ylabel("Component 2")

# Generates comparison plots for CBOW and Skip-gram models
def plot_all(cbow_model, sg_model):
    os.makedirs(FIGURES_DIR, exist_ok=True)

    fig, axes = plt.subplots(2, 2, figsize=(16, 14))
    fig.suptitle("Word Embedding Projections — CBOW vs Skip-gram",
                 fontsize=14, fontweight="bold", y=1.01)

    plot_projection(cbow_model, VIZ_GROUPS, "pca",  axes[0][0], "CBOW — PCA")
    plot_projection(sg_model,   VIZ_GROUPS, "pca",  axes[0][1], "Skip-gram — PCA")
    plot_projection(cbow_model, VIZ_GROUPS, "tsne", axes[1][0], "CBOW — t-SNE")
    plot_projection(sg_model,   VIZ_GROUPS, "tsne", axes[1][1], "Skip-gram — t-SNE")

    plt.tight_layout()
    out = os.path.join(FIGURES_DIR, "embedding_projections.png")
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"\n  projection plot saved → {out}")


# Runs the full pipeline: loading models, analysis, and visualization
def run():
    print("=" * 60)
    print("  TASK 3 & 4: SEMANTIC ANALYSIS + VISUALIZATION")
    print("=" * 60)

    cbow = load_model(BEST_CBOW)
    sg   = load_model(BEST_SG)

    for name, model in [(f"CBOW  ({BEST_CBOW})", cbow),
                        (f"Skip-gram  ({BEST_SG})", sg)]:
        print(f"\n{'='*55}")
        print(f"  {name}")
        print(f"{'='*55}")
        nearest_neighbors(model, QUERY_WORDS)
        run_analogies(model, ANALOGIES)

    print(f"\n{'='*55}")
    print("  TASK 4: VISUALIZATION")
    print(f"{'='*55}")
    plot_all(cbow, sg)


if __name__ == "__main__":
    run()