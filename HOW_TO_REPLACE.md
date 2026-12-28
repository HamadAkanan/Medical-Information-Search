# How to Replace Your GitHub Files (Exact Drop-In Match)

Built directly from your real `templates/index.html` and `static/style.css`.
No patching script needed—just **replace** those files on GitHub and keep `static/app.js` untouched.

## Upload Locations on GitHub

Repo: `https://github.com/HamadAkanan/Medical-Information-Search`

1. **`templates/`** → replace `index.html` with `templates/index.html` from this ZIP.
2. **`static/`** → replace `style.css` and add `favicon.svg`, `logo.svg`, `logo-crimson.svg`, `logo-orchid.svg`, `logo-white.svg`, and `theme-switcher.js`.
   - **Keep `static/app.js` untouched.**
3. **Repo root** → `run_colab_fullscreen.py` (optional if already uploaded). You can delete the old unused `medical_search_theme_pack/` folder if it is in your repo.

## Refresh in Google Colab

**Important:** Restart the Colab session after `!git pull` so Flask stops serving the old template/CSS from memory.

```python
%cd /content/Medical-Information-Search
!git pull
```
Click **Runtime → Restart session**, then run:
```python
%cd /content/Medical-Information-Search
from run_colab_fullscreen import launch
launch(port=5000)
```
Click **Open Full-Screen Tab**, then press **F11** (Windows) / **Ctrl + Cmd + F** (Mac) or click the header **Full** button.
