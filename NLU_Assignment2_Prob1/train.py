import os
import json
import time
import itertools

import numpy as np
from gensim.models import Word2Vec
import matplotlib.pyplot as plt

CORPUS_PATH = os.path.join(os.path.dirname(__file__), "data", "corpus.txt")
MODELS_DIR  = os.path.join(os.path.dirname(__file__), "data", "models")
FIGURES_DIR = os.path.join(os.path.dirname(__file__), "figures")

# Hyperparameter grid — 3 dims × 3 windows × 2 neg_samples × 2 archs = 36 experiments
DIMS     = [50, 100, 200]
WINDOWS  = [3, 5, 7]
NEG      = [5, 10]
EPOCHS   = 100     # more epochs compensates for small corpus
MIN_COUNT = 1      # include all words given small vocabulary


# Loads tokenized sentences from the saved corpus file
def load_corpus(path=CORPUS_PATH):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Corpus not found: {path}\nRun preprocess.py first.")
    with open(path, encoding="utf-8") as f:
        sentences = [line.strip().split() for line in f if line.strip()]
    print(f"  loaded {len(sentences):,} sentences from corpus")
    return sentences

# Computes how semantically cohesive the embedding space is
def cohesion_score(model):
    # average cosine similarity of each word with its top-5 neighbors
    # higher = tighter, more cohesive embedding space
    vocab  = list(model.wv.index_to_key)
    sample = vocab[:min(200, len(vocab))]
    scores = []
    for word in sample:
        try:
            neighbors = model.wv.most_similar(word, topn=5)
            scores.append(np.mean([s for _, s in neighbors]))
        except KeyError:
            continue
    return float(np.mean(scores)) if scores else 0.0

# Trains a Word2Vec model with given hyperparameters and saves it
def train(sentences, sg, dim, window, neg, name):
    os.makedirs(MODELS_DIR, exist_ok=True)
    t0    = time.time()
    model = Word2Vec(
        sentences=sentences,
        vector_size=dim,
        window=window,
        min_count=MIN_COUNT,
        sg=sg,
        negative=neg,
        epochs=EPOCHS,
        workers=4,
        seed=42,
    )
    elapsed = time.time() - t0
    model.save(os.path.join(MODELS_DIR, f"{name}.model"))
    return model, elapsed

# Runs all combinations of hyperparameters and collects results
def run_experiments(sentences):
    results = []

    for arch, sg in [("CBOW", 0), ("SkipGram", 1)]:
        print(f"\n--- {arch} ---")
        for dim, window, neg in itertools.product(DIMS, WINDOWS, NEG):
            name = f"{arch.lower()}_d{dim}_w{window}_n{neg}"
            print(f"  {name} ...", end=" ", flush=True)
            model, t = train(sentences, sg, dim, window, neg, name)
            score = cohesion_score(model)
            print(f"vocab={len(model.wv)}  score={score:.4f}  ({t:.1f}s)")
            results.append({
                "name": name, "arch": arch, "sg": sg,
                "dim": dim, "window": window, "neg": neg,
                "vocab": len(model.wv), "score": score, "time": round(t, 2),
            })

    return results

# Displays results in a clean tabular format
def print_table(results):
    print("\n" + "=" * 72)
    print(f"  {'Model':<32} {'Dim':>5} {'Win':>5} {'Neg':>5} {'Vocab':>6} {'Score':>8}")
    print("  " + "-" * 65)
    for r in results:
        print(f"  {r['name']:<32} {r['dim']:>5} {r['window']:>5} "
              f"{r['neg']:>5} {r['vocab']:>6} {r['score']:>8.4f}")
    print("=" * 72)

# Plots how different hyperparameters affect model performance
def plot_results(results, figures_dir=FIGURES_DIR):
    os.makedirs(figures_dir, exist_ok=True)

    cbow_r = [r for r in results if r["arch"] == "CBOW"]
    sg_r   = [r for r in results if r["arch"] == "SkipGram"]

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle("Word2Vec Hyperparameter Comparison (cohesion score)", fontsize=13)

    params = [
        ("dim",    "Embedding Dimension", DIMS),
        ("window", "Context Window",      WINDOWS),
        ("neg",    "Negative Samples",    NEG),
    ]

    for ax, (param, label, vals) in zip(axes, params):
        for arch, res, color in [("CBOW", cbow_r, "steelblue"), ("SkipGram", sg_r, "darkorange")]:
            # average score over all other hyperparams for this param value
            means = []
            for v in vals:
                subset = [r["score"] for r in res if r[param] == v]
                means.append(np.mean(subset))
            ax.plot(vals, means, marker="o", label=arch, color=color)
        ax.set_xlabel(label)
        ax.set_ylabel("Cohesion Score")
        ax.legend()
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    out = os.path.join(figures_dir, "hyperparameter_comparison.png")
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  plot saved → {out}")

# Executes the full pipeline: training, evaluation, and saving results
def run():
    print("=" * 50)
    print("  TASK 2: WORD2VEC MODEL TRAINING")
    print("=" * 50)

    sentences = load_corpus()
    results   = run_experiments(sentences)

    print_table(results)
    plot_results(results)

    # save results for use in tasks 3 and 4
    with open(os.path.join(MODELS_DIR, "results.json"), "w") as f:
        json.dump(results, f, indent=2)

    # report best models
    best_cbow = max((r for r in results if r["arch"] == "CBOW"),    key=lambda x: x["score"])
    best_sg   = max((r for r in results if r["arch"] == "SkipGram"), key=lambda x: x["score"])

    print(f"\n  best CBOW     : {best_cbow['name']}  (score={best_cbow['score']:.4f})")
    print(f"  best SkipGram : {best_sg['name']}  (score={best_sg['score']:.4f})")
    print(f"\n  models saved → {MODELS_DIR}/")

    # Training a 300-dim CBOW model and printing the embedding vector for a chosen word
    print("\n" + "=" * 50)
    print("=" * 50)

    model_300 = Word2Vec(
        sentences=sentences,
        vector_size=300,
        window=5,
        min_count=MIN_COUNT,
        sg=0,          # CBOW
        negative=5,
        epochs=EPOCHS,
        workers=4,
        seed=42,
    )

    word = "engineering"
    vector = model_300.wv[word]
    vec_str = ", ".join(f"{v:.4f}" for v in vector)
    print(f"\n{word} - {vec_str}")

    return results, best_cbow["name"], best_sg["name"]


if __name__ == "__main__":
    run()