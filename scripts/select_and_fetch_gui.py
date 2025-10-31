#!/usr/bin/env python3
"""Tkinter GUI with two autocomplete textfields: artist and title.

This GUI supports:
- large seed lists (CSV) for artist -> title suggestions
- optional fuzzy matching (rapidfuzz) for tolerant suggestions
- a --seed CLI argument to auto-load a CSV at startup
- threaded CSV loading with an indeterminate progress indicator and periodic row count
"""

import argparse
import csv
import os
import requests
from urllib.parse import quote
import threading
import time
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import tkinter.scrolledtext as scrolledtext

try:
	from rapidfuzz import process as rf_process
	from rapidfuzz import fuzz as rf_fuzz
except Exception:
	rf_process = None
	rf_fuzz = None


API_URL = "https://api.lyrics.ovh/v1/{artist}/{title}"
HEADERS = {"User-Agent": "word2vec-lyrics-gui/0.1"}


# Populate supported languages from NLTK stopwords if available, otherwise fallback
try:
	import nltk
	try:
		nltk.data.find('corpora/stopwords')
	except LookupError:
		nltk.download('stopwords')
	SUPPORTED_LANGS = sorted(nltk.corpus.stopwords.fileids())
	if not SUPPORTED_LANGS:
		raise RuntimeError('no stopwords languages found')
except Exception:
	SUPPORTED_LANGS = ['english', 'french', 'spanish', 'german', 'italian', 'portuguese']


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


class AutocompleteEntry(ttk.Entry):
	"""A ttk.Entry with an efficient dropdown for autocompletion suitable for large suggestion lists.

	Uses a bisect-based prefix search on a cached, case-folded sorted list. The dropdown is
	shown in a small undecorated Toplevel which hosts a Listbox. When fuzzy matching is
	enabled, rapidfuzz is used to produce top matches.
	"""

	def __init__(self, master=None, suggestions_provider=lambda: [], width=40, max_suggestions=50, fuzzy_enabled_getter=lambda: False, **kwargs):
		super().__init__(master, width=width, **kwargs)
		self.suggestions_provider = suggestions_provider
		self.var = tk.StringVar()
		self.config(textvariable=self.var)
		self.var.trace_add('write', self._on_change)
		self._popup = None
		self._listbox = None
		self._last_suggestions = []
		self._cache_orig = []
		self._cache_lower = []
		self.max_suggestions = max_suggestions
		self.fuzzy_enabled_getter = fuzzy_enabled_getter
		self.bind('<Down>', self._on_down)
		self.bind('<Return>', self._on_return)

	def _refresh_cache(self):
		items = list(self.suggestions_provider() or [])
		# sort case-insensitively and prepare lower-case mirror for bisect
		items = sorted(items, key=lambda s: s.lower())
		self._cache_orig = items
		self._cache_lower = [s.lower() for s in items]

	def _prefix_search(self, prefix: str):
		if not self._cache_orig:
			self._refresh_cache()
		p = prefix.lower()
		from bisect import bisect_left
		i = bisect_left(self._cache_lower, p)
		results = []
		n = len(self._cache_lower)
		while i < n and len(results) < self.max_suggestions:
			if self._cache_lower[i].startswith(p):
				results.append(self._cache_orig[i])
				i += 1
			else:
				break
		return results

	def _fuzzy_search(self, q: str):
		# If rapidfuzz is available, use it to find best matches
		if rf_process is None:
			# fallback to prefix search
			return self._prefix_search(q)
		# ensure cache exists
		if not self._cache_orig:
			self._refresh_cache()
		choices = self._cache_orig
		# rapidfuzz returns tuples (choice, score, idx) when using extract
		results = rf_process.extract(q, choices, scorer=rf_fuzz.WRatio, limit=self.max_suggestions)
		# filter by minimal similarity threshold (e.g., 30)
		out = [match[0] for match in results if match[1] >= 30]
		return out

	def _on_change(self, *args):
		text = self.var.get()
		if not text:
			self._hide_popup()
			return
		# choose fuzzy vs prefix based on external getter
		if self.fuzzy_enabled_getter():
			suggestions = self._fuzzy_search(text)
		else:
			suggestions = self._prefix_search(text)
		self._show_suggestions(suggestions)

	def _show_suggestions(self, suggestions):
		if not suggestions:
			self._hide_popup()
			return
		if self._popup is None or not tk.Toplevel.winfo_exists(self._popup):
			self._popup = tk.Toplevel(self)
			self._popup.wm_overrideredirect(True)
			self._listbox = tk.Listbox(self._popup, height=min(10, self.max_suggestions))
			self._listbox.pack(side='left', fill='both', expand=True)
			self._listbox.bind('<<ListboxSelect>>', self._on_select)
			self._listbox.bind('<Return>', self._on_return)
		self._listbox.delete(0, tk.END)
		for s in suggestions:
			self._listbox.insert(tk.END, s)
		self._last_suggestions = suggestions
		# position popup under the entry using absolute screen coords
		x = self.winfo_rootx()
		y = self.winfo_rooty() + self.winfo_height()
		self._popup.geometry(f'+{x}+{y}')
		self._popup.deiconify()

	def _hide_popup(self):
		if self._popup and tk.Toplevel.winfo_exists(self._popup):
			try:
				self._popup.withdraw()
			except Exception:
				pass

	def _on_select(self, event=None):
		if not self._listbox:
			return
		sel = self._listbox.curselection()
		if not sel:
			return
		value = self._listbox.get(sel[0])
		self.var.set(value)
		self._hide_popup()
		self.event_generate('<<Autocompleted>>')

	def _on_down(self, event):
		if self._listbox and self._last_suggestions:
			self._listbox.focus_set()
			self._listbox.selection_set(0)
			return 'break'

	def _on_return(self, event):
		# if popup visible, choose first
		if self._listbox and self._last_suggestions:
			self.var.set(self._last_suggestions[0])
			self._hide_popup()
			self.event_generate('<<Autocompleted>>')
			return 'break'


class App(tk.Tk):
	def __init__(self, seed_path=None, fuzzy_default=False):
		super().__init__()
		self.title('Select songs and languages')
		self.geometry('1000x650')
		self.artist_to_titles = {}  # artist -> sorted list of titles
		self.fuzzy_enabled = tk.BooleanVar(value=fuzzy_default)
		self.create_widgets()
		if seed_path:
			# load in background
			self._load_csv_threaded(seed_path)

	def create_widgets(self):
		top = ttk.Frame(self)
		top.pack(fill='x', padx=8, pady=8)

		ttk.Button(top, text='Open CSV (optional)', command=self._open_csv_dialog).pack(side='left')

		lbl_artist = ttk.Label(top, text='Artist:')
		lbl_artist.pack(side='left', padx=(12, 4))

		self.artist_entry = AutocompleteEntry(top, suggestions_provider=self._artist_suggestions, width=40, fuzzy_enabled_getter=lambda: self.fuzzy_enabled.get())
		self.artist_entry.pack(side='left')
		self.artist_entry.bind('<<Autocompleted>>', self.on_artist_selected)

		lbl_title = ttk.Label(top, text='Title:')
		lbl_title.pack(side='left', padx=(12, 4))

		self.title_entry = AutocompleteEntry(top, suggestions_provider=self._title_suggestions, width=40, fuzzy_enabled_getter=lambda: self.fuzzy_enabled.get())
		self.title_entry.pack(side='left')

		ttk.Label(top, text='Language:').pack(side='left', padx=(12, 4))
		self.lang_var = tk.StringVar(value=SUPPORTED_LANGS[0])
		ttk.OptionMenu(top, self.lang_var, self.lang_var.get(), *SUPPORTED_LANGS).pack(side='left')

		ttk.Checkbutton(top, text='Fuzzy matching', variable=self.fuzzy_enabled).pack(side='left', padx=(8, 4))

		btn_fetch = ttk.Button(top, text='Fetch Lyrics', command=self.fetch_lyrics)
		btn_fetch.pack(side='left', padx=8)

		btn_save = ttk.Button(top, text='Save Lyrics', command=self.save_lyrics)
		btn_save.pack(side='left')

		# Lyrics text area
		self.text = scrolledtext.ScrolledText(self, wrap='word', height=30)
		self.text.pack(fill='both', expand=True, padx=8, pady=(8, 8))

	def _artist_suggestions(self):
		return sorted(self.artist_to_titles.keys())

	def _title_suggestions(self):
		artist = self.artist_entry.var.get().strip()
		if not artist:
			return []
		titles = self.artist_to_titles.get(artist, [])
		# titles may already be a sorted list after loading CSV
		if isinstance(titles, (list, tuple)):
			return list(titles)
		return sorted(titles)

	def _open_csv_dialog(self):
		path = filedialog.askopenfilename(filetypes=[('CSV files', '*.csv'), ('All files', '*.*')])
		if not path:
			return
		self._load_csv_threaded(path)

	def _load_csv_threaded(self, path):
		# show progress dialog and start thread
		dlg = self._show_progress_dialog(f'Loading CSV: {os.path.basename(path)}')

		def worker():
			count = 0
			try:
				with open(path, newline='', encoding='utf-8') as f:
					reader = csv.DictReader(f)
					for r in reader:
						artist = (r.get('artist') or r.get('Artist') or '').strip()
						title = (r.get('title') or r.get('Title') or '').strip()
						if not artist or not title:
							continue
						self.artist_to_titles.setdefault(artist, set()).add(title)
						count += 1
						if count % 200 == 0:
							dlg['update_count'](count)
				# convert title sets to sorted lists for faster suggestion iteration
				for a in list(self.artist_to_titles.keys()):
					self.artist_to_titles[a] = sorted(self.artist_to_titles[a], key=lambda s: s.lower())
				# refresh autocomplete caches on main thread
				self.after(0, lambda: self._refresh_all_caches())
				dlg['update_count'](count)
			except Exception as e:
				self.after(0, lambda: messagebox.showerror('Error', f'Failed to load CSV: {e}'))
			finally:
				time.sleep(0.3)
				self.after(0, dlg['close'])

		t = threading.Thread(target=worker, daemon=True)
		t.start()

	def _refresh_all_caches(self):
		try:
			self.artist_entry._refresh_cache()
		except Exception:
			pass
		try:
			self.title_entry._refresh_cache()
		except Exception:
			pass

	def _show_progress_dialog(self, title='Working'):
		win = tk.Toplevel(self)
		win.title(title)
		win.geometry('400x80')
		win.transient(self)
		win.grab_set()
		ttk.Label(win, text=title).pack(pady=(8, 4))
		progress = ttk.Progressbar(win, mode='indeterminate')
		progress.pack(fill='x', padx=12)
		lbl = ttk.Label(win, text='0 rows loaded')
		lbl.pack(pady=(6, 8))
		progress.start(10)

		def update_count(c):
			lbl.config(text=f'{c} rows loaded')

		def close():
			try:
				progress.stop()
			except Exception:
				pass
			try:
				win.grab_release()
			except Exception:
				pass
			win.destroy()

		return {'update_count': update_count, 'close': close}

	def on_artist_selected(self, event=None):
		# when user selects an artist via autocomplete, update title suggestions and focus title
		self.title_entry.var.set('')
		self.title_entry._hide_popup()
		# refresh title suggestions cache (they depend on selected artist)
		try:
			self.title_entry._refresh_cache()
		except Exception:
			pass
		self.title_entry.focus_set()

	def fetch_lyrics(self):
		artist = self.artist_entry.var.get().strip()
		title = self.title_entry.var.get().strip()
		if not artist or not title:
			messagebox.showinfo('Missing', 'Please enter both artist and title')
			return
		self.text.delete('1.0', tk.END)
		self.text.insert(tk.END, f'Fetching lyrics for: {artist} - {title}\n\n')
		self.update()
		lyrics = fetch_via_api(artist, title)
		if not lyrics:
			self.text.insert(tk.END, 'No lyrics found via lyrics.ovh API.')
		else:
			self.text.delete('1.0', tk.END)
			self.text.insert(tk.END, lyrics)

	def save_lyrics(self):
		txt = self.text.get('1.0', tk.END).strip()
		if not txt:
			messagebox.showinfo('Empty', 'No lyrics to save')
			return
		path = filedialog.asksaveasfilename(defaultextension='.txt', filetypes=[('Text files', '*.txt'), ('All files', '*.*')])
		if not path:
			return
		try:
			os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
			with open(path, 'w', encoding='utf-8') as f:
				f.write(txt)
			messagebox.showinfo('Saved', f'Wrote lyrics to {path}')
		except Exception as e:
			messagebox.showerror('Error', f'Failed to save: {e}')


def main():
	p = argparse.ArgumentParser()
	p.add_argument('--seed', help='Path to seed CSV to preload artist/title suggestions', default=None)
	p.add_argument('--fuzzy', action='store_true', help='Enable fuzzy matching by default')
	args = p.parse_args()

	app = App(seed_path=args.seed, fuzzy_default=args.fuzzy)
	app.mainloop()


if __name__ == '__main__':
	main()
