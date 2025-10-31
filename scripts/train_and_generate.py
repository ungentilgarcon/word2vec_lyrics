#!/usr/bin/env python3
"""Train Word2Vec on lyrics and generate a topogram-compatible CSV.

- Reads `lyrics.csv` with columns artist,title,lyrics
- Tokenizes lyrics, builds Word2Vec model (gensim)
- Exports nodes: top N frequent words
- Exports edges: for each node, K nearest neighbors with similarity weight

CSV format follows sample `topogram-sample.csv`:
- First rows: nodes (id,name,label,description,color,fillColor,weight,rawWeight,lat,lng,...)
- Following rows: edges with source,target,edgeLabel,edgeColor,edgeWeight,relationship,...

This script keeps things simple: nodes are words and edges are similarity links.
"""
import argparse
import csv
import os
import re
import unicodedata
import warnings
from collections import Counter, defaultdict
from itertools import chain

import pandas as pd
from gensim.models import Word2Vec
import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import SnowballStemmer, WordNetLemmatizer
try:
    import spacy
except Exception:
    spacy = None


def preprocess_regex(text: str):
    # Lightweight tokenizer: lowercase and extract words via regex.
    if not text:
        return []
    text = text.lower()
    words = re.findall(r"[a-z']+", text)
    words = [w for w in words if any(c.isalpha() for c in w)]
    return words


def preprocess_nltk(text: str, lang: str = "english"):
    # Use NLTK tokenizer and language-specific stopwords when available.
    if not text:
        return []
    text = text.lower()
    try:
        tokens = word_tokenize(text, language=lang)
    except Exception:
        # fallback
        tokens = re.findall(r"[a-z']+", text)
    words = [re.sub(r"[^a-z']+", "", t) for t in tokens]
    words = [w for w in words if w and any(c.isalpha() for c in w)]
    # remove stopwords if available for the language
    try:
        stops = set(stopwords.words(lang))
        words = [w for w in words if w not in stops]
    except Exception:
        pass
    return words


def _normalize_unicode(s: str) -> str:
    # remove accents, normalize to NFKD
    return ''.join(c for c in unicodedata.normalize('NFKD', s) if not unicodedata.combining(c))


def _expand_contractions(text: str) -> str:
    """Expand common English contractions. If `contractions` package is installed it will be used.

    This is a best-effort helper — for full coverage install the `contractions` package.
    """
    try:
        import contractions
        return contractions.fix(text)
    except Exception:
        # lightweight common contractions
        repl = {
            "n't": ' not',
            "'re": ' are',
            "'ve": ' have',
            "'ll": ' will',
            "'d": ' would',
            "'m": ' am',
        }
        s = text
        for k, v in repl.items():
            s = s.replace(k, v)
        # remove lone apostrophes (possessive) and normalize spaces
        s = re.sub(r"'s\b", '', s)
        s = re.sub(r"\s+", ' ', s)
        return s


def normalize_tokens(tokens, lang='english', method='none', spacy_nlp=None):
    """Normalize a list of tokens using stemming or lemmatization.

    - method: 'none'|'stem'|'lemma'
    - lang: language code for stemmer/lemmatizer where applicable
    - spacy_nlp: optional loaded spacy nlp pipeline for lemmatization
    """
    if method == 'none':
        return tokens

    # basic unicode normalization
    tokens = [_normalize_unicode(t) for t in tokens]

    if method == 'stem':
        try:
            stemmer = SnowballStemmer(lang)
        except Exception:
            stemmer = SnowballStemmer('english')
        return [stemmer.stem(t) for t in tokens]

    if method == 'lemma':
        # prefer spaCy if available and a pipeline provided
        if spacy_nlp is not None:
            doc = spacy_nlp(' '.join(tokens))
            return [tok.lemma_.lower() for tok in doc if tok.text.strip()]

        # fallback: WordNet lemmatizer (English only)
        if lang.startswith('en'):
            lemm = WordNetLemmatizer()
            return [lemm.lemmatize(t) for t in tokens]

        # other languages: fallback to stemmer
        warnings.warn(f"Lemmatization for language '{lang}' not available; falling back to stemming.")
        try:
            stemmer = SnowballStemmer(lang)
        except Exception:
            stemmer = SnowballStemmer('english')
        return [stemmer.stem(t) for t in tokens]



def main():
    p = argparse.ArgumentParser()
    p.add_argument("--lyrics", required=True, help="CSV file with columns artist,title,lyrics")
    p.add_argument("--out", default="topogram.csv", help="Output CSV for topogram")
    p.add_argument("--top-words", type=int, default=500, help="Number of top-frequency words to include as nodes")
    p.add_argument("--neighbors", type=int, default=10, help="Number of nearest neighbors per node")
    p.add_argument("--size", type=int, default=100, help="Word2Vec vector size")
    p.add_argument("--use-nltk", action="store_true", help="Use NLTK tokenizer and stopwords (will download punkt/stopwords if missing)")
    p.add_argument("--language", default="english", help="Language for NLTK tokenization/stopwords (e.g. english, french, spanish)")
    p.add_argument("--normalize", choices=["none", "stem", "lemma"], default="none", help="Normalize tokens by stemming or lemmatization")
    p.add_argument("--expand-contractions", action="store_true", help="Expand contractions before tokenization (best-effort)")
    args = p.parse_args()

    df = pd.read_csv(args.lyrics)
    texts = df['lyrics'].fillna("").astype(str).tolist()
    # choose tokenizer: NLTK or regex-based
    use_nltk = bool(args.use_nltk)
    lang = args.language or "english"
    if use_nltk:
        # ensure required NLTK data is available
        try:
            nltk.data.find('tokenizers/punkt')
        except LookupError:
            nltk.download('punkt')
        try:
            nltk.data.find(f'corpora/stopwords')
        except LookupError:
            nltk.download('stopwords')

    # prepare optional spaCy pipeline for lemmatization if requested
    spacy_nlp = None
    if args.normalize == 'lemma' and spacy is not None:
        # try a language-appropriate model first, then fall back to a multilingual or English model
        spacy_model_candidates = []
        lang_low = (args.language or 'english').lower()
        if lang_low.startswith('fr') or 'french' in lang_low:
            spacy_model_candidates.extend(['fr_core_news_sm', 'fr_core_news_md'])
        if lang_low.startswith('es') or 'spanish' in lang_low:
            spacy_model_candidates.extend(['es_core_news_sm'])
        # universal small model
        spacy_model_candidates.extend(['xx_sent_ud_sm', 'en_core_web_sm'])
        spacy_nlp = None
        for m in spacy_model_candidates:
            try:
                spacy_nlp = spacy.load(m)
                break
            except Exception:
                spacy_nlp = None

    # support per-row language if present in the lyrics CSV
    if 'language' in df.columns:
        langs = df['language'].fillna('').astype(str).tolist()
    else:
        langs = [args.language or 'english'] * len(texts)

    # support per-row year if present
    if 'year' in df.columns:
        years = df['year'].fillna('').astype(str).tolist()
    else:
        years = [''] * len(texts)

    tokenized = []
    # map token -> set(years)
    token_years = defaultdict(set)
    for t, row_lang in zip(texts, langs):
        effective_lang = row_lang if row_lang else (args.language or 'english')
        doc_text = t
        if args.expand_contractions:
            doc_text = _expand_contractions(doc_text)

        if use_nltk:
            toks = preprocess_nltk(doc_text, lang=effective_lang)
        else:
            toks = preprocess_regex(doc_text)

        # normalize tokens (stem/lemma) if requested
        toks = normalize_tokens(toks, lang=effective_lang, method=args.normalize, spacy_nlp=spacy_nlp)
        clean = [w for w in toks if w]
        tokenized.append(clean)
        # record years for tokens
        yr_raw = years[len(tokenized)-1]
        try:
            yr = int(yr_raw) if yr_raw else None
        except Exception:
            yr = None
        if yr is not None:
            for w in set(clean):
                token_years[w].add(yr)

    # Build frequency and select top words
    counter = Counter()
    for toks in tokenized:
        counter.update(toks)
    top_words = [w for w, _ in counter.most_common(args.top_words)]

    # Train Word2Vec on tokenized corpus
    total_tokens = sum(len(t) for t in tokenized)
    unique_tokens = len(set(chain.from_iterable(tokenized))) if total_tokens > 0 else 0
    # adjust min_count for very small corpora so training doesn't fail
    min_count = 2
    if total_tokens < 50 or unique_tokens < args.top_words:
        min_count = 1
    print(f"Training Word2Vec on corpus... (total_tokens={total_tokens}, unique_tokens={unique_tokens}, min_count={min_count})")
    model = Word2Vec(sentences=tokenized, vector_size=args.size, window=5, min_count=min_count, workers=2)
    os.makedirs("models", exist_ok=True)
    model.save("models/word2vec.model")

    # Prepare nodes list
    nodes = []
    id_map = {}
    for i, w in enumerate(top_words, start=1):
        id_map[w] = i
        # determine start/end years if available
        start = ''
        end = ''
        yrs = sorted(token_years.get(w, []))
        if yrs:
            start = str(yrs[0])
            end = str(yrs[-1])
        nodes.append({
            'id': i,
            'name': w,
            'label': w,
            'description': '',
            'color': '#90caf9',
            'fillColor': '#e3f2fd',
            'weight': counter[w],
            'rawWeight': counter[w],
            'lat': '',
            'lng': '',
            'start': start,
            'end': end,
            'time': '',
            'date': '',
            'source': '',
            'target': '',
            'edgeLabel': '',
            'edgeColor': '',
            'edgeWeight': '',
            'relationship': '',
            'enlightement': '',
            'emoji': '',
            'extra': ''
        })

    # Prepare edges via most_similar
    edges = []
    print("Building edges from Word2Vec similarities...")
    for w in top_words:
        if w not in model.wv:
            continue
        try:
            neighbors = model.wv.most_similar(w, topn=args.neighbors)
        except KeyError:
            continue
        for neigh, sim in neighbors:
            if neigh not in id_map:
                continue
            edges.append({
                'id': '',
                'name': '',
                'label': '',
                'description': '',
                'color': '',
                'fillColor': '',
                'weight': '',
                'rawWeight': '',
                'lat': '',
                'lng': '',
                'start': '',
                'end': '',
                'time': '',
                'date': '',
                'source': id_map[w],
                'target': id_map[neigh],
                'edgeLabel': 'sim',
                'edgeColor': '#9e9e9e',
                'edgeWeight': round(float(sim), 4),
                'relationship': 'similar',
                'enlightement': '',
                'emoji': '',
                'extra': ''
            })

    # Write CSV: nodes first, then edges (nodes rows have many fields filled; edges have source/target etc.)
    fieldnames = ['id','name','label','description','color','fillColor','weight','rawWeight','lat','lng','start','end','time','date','source','target','edgeLabel','edgeColor','edgeWeight','relationship','enlightement','emoji','extra']
    with open(args.out, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, quoting=csv.QUOTE_ALL)
        writer.writeheader()
        for n in nodes:
            writer.writerow(n)
        for e in edges:
            writer.writerow(e)

    print(f"Wrote {len(nodes)} nodes and {len(edges)} edges to {args.out}")


if __name__ == '__main__':
    main()
