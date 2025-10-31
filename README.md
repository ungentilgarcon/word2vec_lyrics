Word2Vec lyrics → Topogram CSV

This project fetches lyrics for artists, trains a Word2Vec model on the lyrics, and produces a CSV compatible with the provided `topogram-sample.csv` schema.

Quick start

1. Create & activate venv (you already created it):

```zsh
source venv/bin/activate
```

2. Install dependencies:

```zsh
pip install -r requirements.txt
python -m nltk.downloader punkt
```

3. Prepare an input CSV `data/artists_songs.csv` with columns: `artist, title` (no header required but recommended). Example in `data/example_artists_songs.csv`.

4. Fetch lyrics:

```zsh
python scripts/fetch_lyrics.py --input data/artists_songs.csv --output data/lyrics.csv
```

The script will try the lyrics.ovh API first (no auth). If the API doesn't find the lyric and you provide a `url` column in the input CSV, `fetch_lyrics.py` will attempt to scrape that URL.

5. Train and generate Topogram CSV:

```zsh
python scripts/train_and_generate.py --lyrics data/lyrics.csv --out topogram.csv --top-words 500 --neighbors 10
```

This will produce:
- `models/word2vec.model`
- `topogram.csv` — compatible with `topogram-sample.csv` (nodes then edges). Nodes are top words; edges are nearest-neighbor similarities.

Notes and cautions

- Respect site Terms-of-Service when scraping lyrics. Whenever possible, prefer licensed APIs or user-provided URLs.
- The pipeline is intentionally simple; you can extend preprocessing, tokenization, or add artist nodes linking to words.

Files created

- `scripts/fetch_lyrics.py` — fetch lyrics (API then optional scraping)
- `scripts/train_and_generate.py` — tokenize, train Word2Vec, export Topogram CSV
- `requirements.txt`

