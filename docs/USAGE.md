Word2Vec Lyrics → Topogram workflow

This repository contains scripts to fetch artist lyrics into per-song CSV files, deduplicate & audit them, train a Word2Vec model, and export a Topogram-compatible single CSV containing nodes and edges.

Overview

1. Fetch lyrics for an artist (per-song CSVs)
   - Use `scripts/fetch_author_azlyrics.py` or your preferred fetcher. The fetcher writes one CSV per song into `data/<Artist>/`.
   - CSV row format (per file): a single-row CSV with columns: `artist,title,lyrics[,year,album]`.

2. Audit deduplication and years with a manifest
   - Run `scripts/train_from_folder.py --manifest <manifest.csv> ...` to produce a manifest describing dedupe groups and any Genius-derived years.
   - Open the manifest and verify/adjust years or representative choices. The manifest fields:
     - group_id, title, artist, members (semicolon-separated file paths), representative (chosen file), years_in_files, genius_year, chosen_years
   - You can edit the manifest to note corrections for later automation (see "Overrides" below).

3. Train & export Topogram CSV
   - Run `scripts/train_from_folder.py` pointing at your artist folder.
   - The script will:
     - Read per-song CSV files
     - Deduplicate similar titles (fuzzy matching)
     - Optionally enrich missing years using the Genius API (if `--genius-token` provided)
     - Tokenize lyrics and map token→years
     - Train a Gensim Word2Vec model
     - Export a single CSV compatible with `topogram-sample.csv` containing node rows then edge rows

New: Filtering obvious/short nodes

Some words (articles, common short words) are uninteresting as nodes. The training script now supports filtering:

- `--min-token-length N` (default: 3) — drop tokens shorter than N characters
- `--extra-stopwords word1,word2,...` — comma-separated additional stopwords to remove

Light edges (minimal edge fields)

To create a lighter graph where edges only carry weight and source/target but no descriptive labels, use:

- `--light-edges` — writes empty strings for `edgeLabel`, `enlightement`, and `relationship` (so those columns exist but are empty), while keeping `edgeWeight` populated. This helps visualizers keep the graph uncluttered while preserving numeric similarity.
Topogram header compliance

This exporter is designed to respect the `topogram-sample.csv` header precisely. The output CSV will use the same column order and include the following edge-related columns even when they are intentionally left empty:

- `source` and `target`: node ids (populated for edge rows)
- `edgeLabel`, `edgeColor`: text fields (empty when `--light-edges` is used)
- `edgeWeight`: numeric similarity score (always populated for edges)
- `relationship`, `enlightement`, `emoji`, `extra`: present in the header and left empty when `--light-edges` is set

Because the header is preserved exactly, Topogram (or tools expecting that schema) will successfully import the file. If you need a slightly different column order, tell me and I can add a small transformer that will re-order or drop columns.

Example (light edges) command

```bash
python scripts/train_from_folder.py --folder data/Serge_Gainsbourg --out data/gainsbourg_topogram.csv --manifest data/gainsbourg_manifest.csv --min-token-length 3 --light-edges
```

Behavior note: `--light-edges` only blanks textual/semantic edge fields; `edgeWeight` remains a floating-point similarity value so you can size or filter edges visually while keeping the graph uncluttered.


The script also applies a built-in small set of common French and English stopwords by default. Adjust `--min-token-length` and `--extra-stopwords` to tune which words become nodes.

CLI reference and examples

Basic train + manifest (Gainsbourg example):

```bash
source venv/bin/activate
python scripts/train_from_folder.py \
  --folder data/Serge_Gainsbourg \
  --out data/gainsbourg_topogram.csv \
  --manifest data/gainsbourg_manifest.csv \
  --genius-token "$GENIUS_TOKEN" \
  --dedupe-threshold 88 \
  --min-count 1
```

Train with token filtering (remove tokens shorter than 4 chars):

```bash
python scripts/train_from_folder.py --folder data/Serge_Gainsbourg --out data/gainsbourg_topogram.csv --manifest data/gainsbourg_manifest.csv --min-token-length 4
```

Add extra stopwords (comma-separated):

```bash
python scripts/train_from_folder.py --folder data/Serge_Gainsbourg --out data/gainsbourg_topogram.csv --extra-stopwords="yeah,uh,oh" --min-token-length 3
```

Workflow recommendation

1. Fetch per-song CSVs into `data/<Artist>/`.
2. Run the training with `--manifest` and inspect `data/<Artist>_manifest.csv` to confirm dedupe groups and years.
3. If years need correction, edit the manifest or the per-song CSVs themselves. Re-run the training once satisfied.
4. Use the produced single CSV (`--out`) as input to Topogram or other graph visualizers.

Advanced: manifest-based overrides (future)

- Currently the script writes a manifest for auditing. A small enhancement is possible: support a `manifest` with an `override_year` field; the script would prefer that when present. If you'd like this, I can add it.

Notes & caveats

- The Genius year enrichment is best-effort; some songs may not have reliable release-year metadata.
- The stopword set is intentionally conservative; tune `--min-token-length` and `--extra-stopwords` for your language and goals.
- The script trains a small Word2Vec model (default size=100). Tune `size`, `window`, and `epochs` in the script if you need different vectors.

If you want, I can:
- Add manifest-based overrides (edit manifest to set final year per group and have the script read them), or
- Add an interactive review CLI to accept/override group choices before training.

