import os
import re
import string
from collections import Counter

import nltk
from wordcloud import WordCloud
import matplotlib.pyplot as plt

nltk.download("punkt_tab", quiet=True)
nltk.download("stopwords", quiet=True)

from nltk.corpus import stopwords

RAW_DIR     = os.path.join(os.path.dirname(__file__), "data", "raw")
CORPUS_PATH = os.path.join(os.path.dirname(__file__), "data", "corpus.txt")
FIGURES_DIR = os.path.join(os.path.dirname(__file__), "figures")

STOP_WORDS = set(stopwords.words("english"))

# web UI artifacts and address fragments to exclude from tokens and word cloud
WEB_ARTIFACTS = {
    "dot", "email", "call", "website", "content", "web", "ac", "links",
    "feedback", "click", "here", "home", "about", "contact", "menu",
    "toggle", "search", "login", "intranet", "url", "http", "https",
    "com", "org", "php", "html", "en", "hi", "lg", "please", "comments",
    "nagaur", "road", "karwar", "rajasthan", "pin", "nh",  # address fragments
}


# maps formal corpus forms to assignment-required query words
# IIT Jodhpur pages use "examination" so normalizing it to "exam"
NORMALISE = {
    "examination": "exam",
    "examinations": "exam",
}

# Normalizes tokens (e.g., converts "examination" → "exam")
def normalise_tokens(tokens):
    return [NORMALISE.get(tok, tok) for tok in tokens]


# Loads all raw text files from the directory
def load_raw_texts(raw_dir=RAW_DIR):
    docs = []
    for fname in sorted(os.listdir(raw_dir)):
        if not fname.endswith(".txt"):
            continue
        with open(os.path.join(raw_dir, fname), encoding="utf-8") as f:
            text = f.read()
        docs.append((fname, text))
        print(f"  loaded: {fname}  ({len(text):,} chars)")
    return docs

# Cleans raw text by removing noise, URLs, and unwanted content
def clean_text(text):
    text = re.sub(r"^[=#\-]{3,}.*$", "", text, flags=re.MULTILINE)
    text = re.sub(r"^#\s*https?://.*$", "", text, flags=re.MULTILINE)
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"\S+@\S+\.\S+", " ", text)
    text = re.sub(r"\+?\d[\d\s\-\(\)\.]{7,}\d", " ", text)
    text = re.sub(r"&[a-zA-Z]+;|&#\d+;", " ", text)
    text = re.sub(r"[^\x00-\x7F]+", " ", text)
    text = re.sub(r"[^a-zA-Z\s\.\!\?\,\'\-]", " ", text)
    text = re.sub(r"[ \t]+", " ", text)

    # drop lines with fewer than 6 words and catches nav labels, addresses, headings
    cleaned_lines = []
    for line in text.splitlines():
        line = line.strip()
        words = line.split()
        if len(words) < 6:
            continue
        # drop lines where >35% of words are known artifacts
        artifact_ratio = sum(1 for w in words if w.lower() in WEB_ARTIFACTS) / len(words)
        if artifact_ratio > 0.35:
            continue
        cleaned_lines.append(line)

    return "\n".join(cleaned_lines).strip()


# Tokenizes a sentence and filters out unwanted tokens
def tokenize_sentence(sentence):
    tokens = nltk.word_tokenize(sentence.lower())
    cleaned = []
    for tok in tokens:
        if all(c in string.punctuation for c in tok):
            continue
        if len(tok) < 3:
            continue
        if not any(c.isalpha() for c in tok):
            continue
        if tok in WEB_ARTIFACTS:
            continue
        cleaned.append(tok)
    return cleaned

# Builds tokenized sentences and collects all tokens from documents
def build_corpus(docs):
    sentences  = []
    all_tokens = []

    print("\n--- preprocessing ---")
    for fname, text in docs:
        cleaned = clean_text(text)
        sents   = nltk.sent_tokenize(cleaned)
        count   = 0
        for s in sents:
            toks = tokenize_sentence(s)
            toks = normalise_tokens(toks)
            if len(toks) >= 4:
                sentences.append(toks)
                all_tokens.extend(toks)
                count += len(toks)
        print(f"  {fname}: {len(sents)} sents → {count} tokens")

    return sentences, all_tokens

# Prints dataset statistics like token count, vocabulary, and top words
def print_stats(docs, sentences, all_tokens):
    freq  = Counter(all_tokens)
    vocab = len(freq)

    print("\n" + "=" * 50)
    print("  DATASET STATISTICS")
    print("=" * 50)
    print(f"  Documents  : {len(docs)}")
    print(f"  Sentences  : {len(sentences):,}")
    print(f"  Tokens     : {len(all_tokens):,}")
    print(f"  Vocabulary : {vocab:,}")
    print("\n  Top 10 words (excluding stop words):")
    top = [(w, c) for w, c in freq.most_common(300)
           if w not in STOP_WORDS and w not in WEB_ARTIFACTS][:10]
    for w, c in top:
        print(f"    {w}, {c}")
    print("=" * 50)

    return freq

# Generates and saves a word cloud from word frequencies
def save_wordcloud(freq, figures_dir=FIGURES_DIR):
    os.makedirs(figures_dir, exist_ok=True)

    filtered = {
        w: c for w, c in freq.items()
        if w not in STOP_WORDS and w not in WEB_ARTIFACTS and len(w) > 2
    }

    wc = WordCloud(width=1200, height=600, background_color="white",
                   max_words=120, colormap="viridis", collocations=False)
    wc.generate_from_frequencies(filtered)

    fig, ax = plt.subplots(figsize=(14, 7))
    ax.imshow(wc, interpolation="bilinear")
    ax.axis("off")
    ax.set_title("IIT Jodhpur Corpus — Most Frequent Words", fontsize=15, fontweight="bold")
    plt.tight_layout()

    out = os.path.join(figures_dir, "wordcloud.png")
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"\n  word cloud saved → {out}")

# Saves processed sentences as a clean corpus file
def save_corpus(sentences, path=CORPUS_PATH):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for sent in sentences:
            f.write(" ".join(sent) + "\n")
    print(f"  corpus saved  → {path}  ({len(sentences):,} lines)")

# Runs the full preprocessing pipeline from raw data to final corpus
def run(raw_dir=RAW_DIR, corpus_path=CORPUS_PATH):
    print("=" * 50)
    print("  PREPROCESSING PIPELINE")
    print("=" * 50)

    docs = load_raw_texts(raw_dir)
    if not docs:
        print("  [error] no raw files found — run scraper.py first")
        return None, None

    sentences, all_tokens = build_corpus(docs)
    freq = print_stats(docs, sentences, all_tokens)
    save_wordcloud(freq)
    save_corpus(sentences, corpus_path)

    return sentences, freq


if __name__ == "__main__":
    run()