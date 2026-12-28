# Medical Information Search — Custom Theme Pack

Drop-in clinical visual overhaul for **Medical-Information-Search** (`https://github.com/HamadAkanan/Medical-Information-Search`).
Includes three switchable medical palettes (**Berry & Plum** default, **Cardiology Crimson**, **Orchid & Rose**), custom SVG medical search logos, browser favicon, and a built-in **Full Screen** toggle—without touching your Flask routes, search engine, or JavaScript logic.

## What's Inside

| File | Where It Goes in GitHub | Purpose |
| :--- | :--- | :--- |
| `static/logo.svg` | `static/logo.svg` | Berry & Plum medical cross + magnifier + ECG logo |
| `static/logo-crimson.svg` | `static/logo-crimson.svg` | Cardiology Crimson alternate logo (auto-swaps) |
| `static/logo-orchid.svg` | `static/logo-orchid.svg` | Orchid & Rose alternate logo (auto-swaps) |
| `static/logo-white.svg` | `static/logo-white.svg` | White monochrome mark for slides/video overlays |
| `static/favicon.svg` | `static/favicon.svg` | Custom browser tab icon |
| `static/theme.css` | `static/theme.css` | CSS layer overriding the original teal/mint theme |
| `static/theme-switcher.js` | `static/theme-switcher.js` | Live 3-palette switcher (`localStorage`) + Full Screen button |
| `apply_theme.py` | Repo root | Automatically patches `templates/index.html` safely (with `.bak` backup) |
| `run_colab_fullscreen.py` | Repo root *(optional)* | Cleaner Colab launcher with a big full-tab button |
| `templates/index_patch_snippets.html` | Reference only | Exact copy-paste HTML snippets if editing manually |

---

## Step 1 — Upload the Files to GitHub

1. Unzip `medical_search_theme_pack.zip`.
2. In your GitHub repo (`https://github.com/HamadAkanan/Medical-Information-Search`):
   - Open `static/` → **Add file → Upload files** → upload all **7 files** inside `static/` and click **Commit changes**.
   - Back at the repo root → upload `apply_theme.py` and (optionally) `run_colab_fullscreen.py` → click **Commit changes**.

---

## Step 2 — Connect the Theme in `templates/index.html`

Choose **either** method:

### Option A — Automatic (fastest, in Colab or local terminal)
```bash
!git pull
!python apply_theme.py
```
This creates a backup at `templates/index.html.bak` and inserts the favicon, fonts, `theme.css`, `logo.svg`, palette dots, Full Screen button, and `theme-switcher.js` safely.
*(Want to undo? Run `python apply_theme.py --revert`.)*

If you ran this in Colab and want to push the updated `templates/index.html` back to GitHub, download `templates/index.html` from Colab's left **Files** panel and replace it on GitHub (or use Option B directly in GitHub's web editor).

### Option B — Manual (right on GitHub's web editor)
Open `templates/index.html` on GitHub → click the **pencil icon** → paste the 4 small blocks from `templates/index_patch_snippets.html` → **Commit changes**.

---

## Step 3 — Display Full Screen in Google Colab

Run this cell after cloning / pulling your updated repo:

```python
%cd /content/Medical-Information-Search
!git pull
from run_colab_fullscreen import launch
launch(port=5000)
```
*(Your existing `from run_colab import launch; launch(port=5000)` still works too!)*

1. Click **Open Full-Screen Tab** so the interface opens outside Colab's small inline iframe.
2. Press **`Ctrl + Shift + R`** once so your browser drops the cached old CSS.
3. Click the **Full Screen** button in the top-right header bar (or press **`F11`** on Windows / **`Ctrl + Cmd + F`** on Mac) and zoom to **110%** for crisp video recording.
4. Click the colored dots in the header to toggle live between **Berry & Plum**, **Cardiology Crimson**, and **Orchid & Rose** (the logo badge switches color automatically).
