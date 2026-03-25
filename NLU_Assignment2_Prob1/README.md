# NLU Assignment 2 — Problem 1: Learning Word Embeddings from IIT Jodhpur Data

## Requirements

```bash
pip install requests beautifulsoup4 lxml nltk gensim wordcloud matplotlib scikit-learn numpy
```

---

## File Structure

```
NLU_Assignment2_Prob1/
├── scraper.py            # Scrapes IIT Jodhpur website
├── preprocess.py         # Cleans and builds corpus
├── train.py              # Trains Word2Vec models (Gensim)
├── word2vec_scratch.py   # Trains Word2Vec from scratch
├── analysis.py           # Semantic analysis + visualization
├── compare.py            # Gensim vs scratch comparison
├── data/
│   ├── raw/              # Raw scraped text files
│   ├── corpus.txt        # Cleaned tokenized corpus
│   └── models/           # Saved Word2Vec models
└── figures/              # All output plots
```

---

## How to Run

Run scripts **in order** from the project root:

### Step 1 — Scrape IIT Jodhpur Data
```bash
python scraper.py
```
Fetches English text from IIT Jodhpur pages and saves to `data/raw/`.

### Step 2 — Preprocess and Build Corpus
```bash
python preprocess.py
```
Cleans raw text, prints dataset stats, saves word cloud to `figures/` and corpus to `data/corpus.txt`.

### Step 3 — Train Word2Vec Models (Gensim)
```bash
python train.py
```
Trains 36 CBOW + Skip-gram models, saves them to `data/models/`, and prints the 300-dim embedding vector for `research`.

### Step 4 — Train Word2Vec from Scratch
```bash
python word2vec_scratch.py
```
Trains CBOW and Skip-gram from scratch using NumPy and saves weights to `data/models/`.

### Step 5 — Semantic Analysis and Visualization
```bash
python analysis.py
```
Prints nearest neighbors and analogy results, saves PCA/t-SNE plots to `figures/`.

### Step 6 — Gensim vs Scratch Comparison
```bash
python compare.py
```
Compares both implementations side-by-side. Run after Step 4.

---

## Notes
- `word2vec_scratch.py` must be run before `compare.py`
- `Exception ignored in: gensim.models.word2vec_inner.our_dot_float` warnings are harmless and do not affect results
