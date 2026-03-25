import os
import json
import time
import numpy as np
from collections import Counter

CORPUS_PATH = os.path.join(os.path.dirname(__file__), "data", "corpus.txt")
MODELS_DIR  = os.path.join(os.path.dirname(__file__), "data", "models")

CBOW_CONFIG    = {"dim": 200, "window": 5, "neg": 5}
SKIPGRAM_CONFIG= {"dim": 50,  "window": 3, "neg": 5}

EPOCHS    = 100
MIN_COUNT = 1
LEARNING_RATE = 0.025
LR_MIN    = 0.0001   # learning rate linearly decays to this


# Vocabulary
def build_vocab(sentences, min_count=MIN_COUNT):
    freq = Counter(w for sent in sentences for w in sent)
    vocab = {w: i for i, (w, c) in
             enumerate(sorted(freq.items())) if c >= min_count}
    id2word = {i: w for w, i in vocab.items()}
    counts  = np.array([freq[id2word[i]] for i in range(len(vocab))], dtype=np.float32)
    # unigram distribution is raised to 3/4 power for negative sampling
    noise   = counts ** 0.75
    noise  /= noise.sum()
    return vocab, id2word, counts, noise


# Negative sampling 
def sample_negatives(noise, pos_ids, n_neg, table_size=1_000_000):
    # build a flat sampling table once per call (fast approximation)
    table = np.repeat(np.arange(len(noise)), (noise * table_size).astype(int))
    negs  = []
    while len(negs) < n_neg:
        idx = table[np.random.randint(0, len(table))]
        if idx not in pos_ids:
            negs.append(idx)
    return negs


# Sigmoid function
def sigmoid(x):
    return np.where(x >= 0,
                    1 / (1 + np.exp(-x)),
                    np.exp(x) / (1 + np.exp(x)))


# CBOW training step
def cbow_step(center_id, context_ids, W_in, W_out, noise, n_neg, lr):
    """
    One CBOW update: predict center word from averaged context.
    W_in  : (vocab, dim) — input  embeddings (context words)
    W_out : (vocab, dim) — output embeddings (center word)
    """
    if not context_ids:
        return 0.0

    # hidden layer = mean of context vectors
    h = W_in[context_ids].mean(axis=0)          # (dim,)

    # positive + negative samples
    pos_ids  = {center_id}
    neg_ids  = sample_negatives(noise, pos_ids, n_neg)
    all_ids  = [center_id] + neg_ids
    labels   = np.array([1] + [0] * n_neg, dtype=np.float32)

    # output scores
    scores   = W_out[all_ids] @ h               # (1+neg,)
    probs    = sigmoid(scores)                   # (1+neg,)
    errors   = probs - labels                    # (1+neg,)

    # gradients
    grad_out = np.outer(errors, h)              # (1+neg, dim)
    grad_h   = (errors[:, None] * W_out[all_ids]).sum(axis=0)  # (dim,)

    # updates
    W_out[all_ids] -= lr * grad_out
    W_in[context_ids] -= lr * grad_h / len(context_ids)

    # loss (binary cross-entropy)
    loss = -np.sum(labels * np.log(probs + 1e-10) +
                   (1 - labels) * np.log(1 - probs + 1e-10))
    return loss


# Skip-gram training step
def skipgram_step(center_id, context_ids, W_in, W_out, noise, n_neg, lr):
    """
    One Skip-gram update: predict each context word from center word.
    W_in  : (vocab, dim) — input  embeddings (center word)
    W_out : (vocab, dim) — output embeddings (context words)
    """
    total_loss = 0.0
    h = W_in[center_id]                         # (dim,)

    for ctx_id in context_ids:
        pos_ids = {ctx_id}
        neg_ids = sample_negatives(noise, pos_ids, n_neg)
        all_ids = [ctx_id] + neg_ids
        labels  = np.array([1] + [0] * n_neg, dtype=np.float32)

        scores  = W_out[all_ids] @ h
        probs   = sigmoid(scores)
        errors  = probs - labels

        grad_out = np.outer(errors, h)
        grad_h   = (errors[:, None] * W_out[all_ids]).sum(axis=0)

        W_out[all_ids] -= lr * grad_out
        W_in[center_id] -= lr * grad_h

        total_loss += -np.sum(labels * np.log(probs + 1e-10) +
                               (1 - labels) * np.log(1 - probs + 1e-10))
    return total_loss


# Generic trainer
def train_model(sentences, vocab, noise, dim, window, n_neg, epochs,
                architecture="cbow", lr=LEARNING_RATE):
    # Training CBOW or Skip-gram from scratch which returns W_in — the learned input embedding matrix (vocab x dim).
    V = len(vocab)
    np.random.seed(42)
    # Xavier initialisation
    W_in  = np.random.uniform(-0.5/dim, 0.5/dim, (V, dim)).astype(np.float32)
    W_out = np.zeros((V, dim), dtype=np.float32)

    total_words = sum(len(s) for s in sentences)
    words_seen  = 0
    t0 = time.time()

    for epoch in range(1, epochs + 1):
        epoch_loss = 0.0
        np.random.shuffle(sentences)

        for sent in sentences:
            ids = [vocab[w] for w in sent if w in vocab]
            for i, center_id in enumerate(ids):
                # dynamic window: actual window drawn from [1, window]
                win = np.random.randint(1, window + 1)
                ctx = ids[max(0, i-win): i] + ids[i+1: i+win+1]
                if not ctx:
                    continue

                # linear LR decay
                progress = words_seen / (total_words * epochs + 1)
                cur_lr   = max(LR_MIN, lr * (1 - progress))

                if architecture == "cbow":
                    epoch_loss += cbow_step(
                        center_id, ctx, W_in, W_out, noise, n_neg, cur_lr)
                else:
                    epoch_loss += skipgram_step(
                        center_id, ctx, W_in, W_out, noise, n_neg, cur_lr)

                words_seen += 1

        if epoch % 10 == 0 or epoch == 1:
            elapsed = time.time() - t0
            print(f"    epoch {epoch:>3}/{epochs}  loss={epoch_loss:.1f}  "
                  f"lr={cur_lr:.5f}  ({elapsed:.1f}s)")

    return W_in


# Cosine similarity helpers
def cosine_sim(a, b):
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na < 1e-10 or nb < 1e-10:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def most_similar(word, W, vocab, id2word, topn=5):
    if word not in vocab:
        return []
    idx  = vocab[word]
    vec  = W[idx]
    norm = np.linalg.norm(vec)
    if norm < 1e-10:
        return []
    sims = W @ vec / (np.linalg.norm(W, axis=1) + 1e-10) / (norm + 1e-10)
    sims[idx] = -1   # exclude self
    top  = np.argsort(sims)[::-1][:topn]
    return [(id2word[i], float(sims[i])) for i in top]


def cohesion_score(W, vocab, id2word, sample=200):
    words  = list(vocab.keys())[:sample]
    scores = []
    for w in words:
        nbrs = most_similar(w, W, vocab, id2word, topn=5)
        if nbrs:
            scores.append(np.mean([s for _, s in nbrs]))
    return float(np.mean(scores)) if scores else 0.0


# Save / Load
def save_scratch_model(W, vocab, id2word, name):
    os.makedirs(MODELS_DIR, exist_ok=True)
    np.save(os.path.join(MODELS_DIR, f"{name}_W.npy"), W)
    with open(os.path.join(MODELS_DIR, f"{name}_vocab.json"), "w") as f:
        json.dump({"vocab": vocab, "id2word": {str(k): v for k, v in id2word.items()}}, f)
    print(f"  saved → {name}_W.npy + {name}_vocab.json")


def load_scratch_model(name):
    W = np.load(os.path.join(MODELS_DIR, f"{name}_W.npy"))
    with open(os.path.join(MODELS_DIR, f"{name}_vocab.json")) as f:
        data = json.load(f)
    vocab   = data["vocab"]
    id2word = {int(k): v for k, v in data["id2word"].items()}
    return W, vocab, id2word


# Main 
def run():
    print("=" * 55)
    print("  WORD2VEC FROM SCRATCH")
    print("=" * 55)

    # load corpus
    if not os.path.exists(CORPUS_PATH):
        raise FileNotFoundError(f"Corpus not found: {CORPUS_PATH}\nRun preprocess.py first.")
    with open(CORPUS_PATH) as f:
        sentences = [line.strip().split() for line in f if line.strip()]
    print(f"  loaded {len(sentences):,} sentences")

    # build shared vocabulary
    vocab, id2word, counts, noise = build_vocab(sentences)
    print(f"  vocabulary size: {len(vocab):,}")

    # ── CBOW from scratch ──
    print(f"\n--- Training CBOW from scratch "
          f"(dim={CBOW_CONFIG['dim']}, window={CBOW_CONFIG['window']}, "
          f"neg={CBOW_CONFIG['neg']}, epochs={EPOCHS}) ---")
    t0 = time.time()
    W_cbow = train_model(sentences, vocab, noise,
                         dim=CBOW_CONFIG["dim"],
                         window=CBOW_CONFIG["window"],
                         n_neg=CBOW_CONFIG["neg"],
                         epochs=EPOCHS,
                         architecture="cbow")
    cbow_time = time.time() - t0
    cbow_score = cohesion_score(W_cbow, vocab, id2word)
    print(f"  CBOW scratch done — cohesion={cbow_score:.4f}  time={cbow_time:.1f}s")
    save_scratch_model(W_cbow, vocab, id2word, "scratch_cbow")

    # ── Skip-gram from scratch ──
    print(f"\n--- Training Skip-gram from scratch "
          f"(dim={SKIPGRAM_CONFIG['dim']}, window={SKIPGRAM_CONFIG['window']}, "
          f"neg={SKIPGRAM_CONFIG['neg']}, epochs={EPOCHS}) ---")
    t0 = time.time()
    W_sg = train_model(sentences, vocab, noise,
                       dim=SKIPGRAM_CONFIG["dim"],
                       window=SKIPGRAM_CONFIG["window"],
                       n_neg=SKIPGRAM_CONFIG["neg"],
                       epochs=EPOCHS,
                       architecture="skipgram")
    sg_time = time.time() - t0
    sg_score = cohesion_score(W_sg, vocab, id2word)
    print(f"  Skip-gram scratch done — cohesion={sg_score:.4f}  time={sg_time:.1f}s")
    save_scratch_model(W_sg, vocab, id2word, "scratch_skipgram")

    print("\n" + "=" * 55)
    print(f"  {'Model':<25} {'Cohesion':>10}  {'Time':>8}")
    print(f"  {'-'*45}")
    print(f"  {'CBOW (scratch)':<25} {cbow_score:>10.4f}  {cbow_time:>6.1f}s")
    print(f"  {'Skip-gram (scratch)':<25} {sg_score:>10.4f}  {sg_time:>6.1f}s")
    print("=" * 55)

    return W_cbow, W_sg, vocab, id2word


if __name__ == "__main__":
    run()
