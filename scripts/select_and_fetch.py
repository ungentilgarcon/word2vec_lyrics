#!/usr/bin/env python3
"""Interactive selection window (console) to pick a song and fetch lyrics using lyrics.ovh API.

Usage:
    python scripts/select_and_fetch.py --input data/example_artists_songs.csv --out data/lyrics.csv

The script will list entries (artist - title) and let you choose one or multiple indices (comma-separated).
You can also supply --language which will be stored alongside the saved CSV (useful for downstream tokenization).
"""
import argparse
import csv
import requests
import os
from urllib.parse import quote

API_URL = "https://api.lyrics.ovh/v1/{artist}/{title}"
HEADERS = {"User-Agent": "word2vec-lyrics-bot/0.1 (+https://example.local)"}


def fetch_via_api(artist: str, title: str):
    url = API_URL.format(artist=quote(artist, safe=""), title=quote(title, safe=""))
    try:
        r = requests.get(url, headers=HEADERS, timeout=10)
        if r.status_code == 200:
            j = r.json()
            if "lyrics" in j and j["lyrics"]:
                return j["lyrics"].strip()
    except Exception:
        return None
    return None


def read_input(path):
    rows = []
    with open(path, newline='', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for r in reader:
            rows.append(r)
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--input', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--language', default='english', help='Language hint for tokenization')
    args = p.parse_args()

    rows = read_input(args.input)
    if not rows:
        print('No rows found in input')
        return

    print('Select one or more songs by index (comma separated).')
    for i, r in enumerate(rows, start=1):
        artist = r.get('artist') or r.get('Artist') or ''
        title = r.get('title') or r.get('Title') or ''
        print(f"[{i}] {artist} - {title}")

    sel = input('Enter indices (e.g. 1,3): ').strip()
    if not sel:
        print('No selection, aborting')
        return
    indices = []
    try:
        for part in sel.split(','):
            idx = int(part.strip())
            if 1 <= idx <= len(rows):
                indices.append(idx-1)
    except ValueError:
        print('Invalid selection')
        return

    out_rows = []
    for idx in indices:
        r = rows[idx]
        artist = r.get('artist') or r.get('Artist') or ''
        title = r.get('title') or r.get('Title') or ''
        print(f'Fetching: {artist} - {title}')
        lyrics = fetch_via_api(artist, title)
        if not lyrics:
            print('No lyrics found via API')
            lyrics = ''
        out_rows.append({'artist': artist, 'title': title, 'lyrics': lyrics, 'language': args.language})

    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
    with open(args.out, 'w', newline='', encoding='utf-8') as f:
        fieldnames = ['artist', 'title', 'lyrics', 'language']
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in out_rows:
            writer.writerow(r)

    print(f'Wrote {len(out_rows)} rows to {args.out}')


if __name__ == '__main__':
    main()
