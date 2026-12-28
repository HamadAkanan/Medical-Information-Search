#!/usr/bin/env python3
"""
Safely apply (or revert) the custom medical theme in templates/index.html.

Usage:
    python apply_theme.py                 # Patches templates/index.html (creates .bak backup)
    python apply_theme.py --revert        # Restores templates/index.html.bak
    python apply_theme.py --path path.html
"""

import argparse
import re
import shutil
import sys
from pathlib import Path

HEAD_SNIPPET = """  <!-- Medical Information Search custom theme assets -->
  <link rel="icon" type="image/svg+xml" href="{{ url_for('static', filename='favicon.svg') }}">
  <link rel="preconnect" href="https://fonts.googleapis.com">
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
  <link href="https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;500&family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap" rel="stylesheet">
  <link rel="stylesheet" href="{{ url_for('static', filename='theme.css') }}">"""

LOGO_SNIPPET = """<img src="{{ url_for('static', filename='logo.svg') }}" data-logo-dir="{{ url_for('static', filename='') }}" alt="Medical Information Search logo" class="brand-logo-img">"""

TOOLS_SNIPPET = """<div class="header-tools" aria-label="Appearance and display controls">
      <div class="theme-pills" role="group" aria-label="Switch color theme">
        <button type="button" class="theme-dot is-current" data-set-theme="berry" title="Berry &amp; Plum" aria-label="Berry and Plum theme" aria-pressed="true"></button>
        <button type="button" class="theme-dot" data-set-theme="crimson" title="Cardiology Crimson" aria-label="Cardiology Crimson theme" aria-pressed="false"></button>
        <button type="button" class="theme-dot" data-set-theme="orchid" title="Orchid &amp; Rose" aria-label="Orchid and Rose theme" aria-pressed="false"></button>
      </div>
      <span class="header-divider" aria-hidden="true"></span>
      <button type="button" class="fullscreen-btn" data-toggle-fullscreen title="Enter full screen (F11)" aria-pressed="false">
        <span aria-hidden="true">&#x26F6;</span>
        <span class="fs-label">Full Screen</span>
      </button>
    </div>"""

SCRIPT_SNIPPET = """  <script src="{{ url_for('static', filename='theme-switcher.js') }}" defer></script>"""


def patch_html(html: str):
    """Apply all theme edits idempotently and return (updated_html, log_messages)."""
    logs = []

    # 1. Head links (favicon, fonts, theme.css)
    if "filename='theme.css'" in html or 'filename="theme.css"' in html:
        logs.append("[skip] theme.css link already present in <head>.")
    else:
        style_pat = re.compile(r'(<link[^>]*style\.css[^>]*>)', re.IGNORECASE)
        if style_pat.search(html):
            html = style_pat.sub(lambda m: m.group(1) + "\n" + HEAD_SNIPPET, html, count=1)
            logs.append("[ok]   Inserted favicon, fonts, and theme.css right after style.css.")
        elif re.search(r'</head>', html, re.IGNORECASE):
            html = re.sub(r'</head>', HEAD_SNIPPET + "\n</head>", html, count=1, flags=re.IGNORECASE)
            logs.append("[ok]   Inserted favicon, fonts, and theme.css before </head>.")
        else:
            logs.append("[warn] Could not find style.css or </head>. Add snippet #1 manually.")

    # 2. Brand logo SVG before first <h1> inside <header>
    if "brand-logo-img" in html or "filename='logo.svg'" in html:
        logs.append("[skip] Brand logo already present.")
    else:
        brand_h1_pat = re.compile(r'(<header\b[^>]*>.*?)(<h1\b)', re.IGNORECASE | re.DOTALL)
        if brand_h1_pat.search(html):
            html = brand_h1_pat.sub(lambda m: m.group(1) + LOGO_SNIPPET + "\n      " + m.group(2), html, count=1)
            logs.append("[ok]   Inserted logo.svg before <h1> inside <header>.")
        else:
            logs.append("[warn] Could not locate <h1> inside <header>. Add snippet #2 manually.")

    # 3. Header theme dots + fullscreen button
    if "header-tools" in html or "data-set-theme" in html:
        logs.append("[skip] Theme switcher controls already present.")
    else:
        if re.search(r'</header>', html, re.IGNORECASE):
            html = re.sub(r'</header>', "    " + TOOLS_SNIPPET + "\n  </header>", html, count=1, flags=re.IGNORECASE)
            logs.append("[ok]   Inserted theme switcher & Full Screen button before </header>.")
        else:
            logs.append("[warn] Could not find </header>. Add snippet #3 manually.")

    # 4. External theme-switcher.js script before </body>
    if "theme-switcher.js" in html:
        logs.append("[skip] theme-switcher.js script already present.")
    else:
        if re.search(r'</body>', html, re.IGNORECASE):
            html = re.sub(r'</body>', SCRIPT_SNIPPET + "\n</body>", html, count=1, flags=re.IGNORECASE)
            logs.append("[ok]   Inserted theme-switcher.js right before </body>.")
        else:
            logs.append("[warn] Could not find </body>. Add snippet #4 manually.")

    return html, logs


def main():
    parser = argparse.ArgumentParser(description="Patch templates/index.html with the Medical Information Search theme.")
    parser.add_argument("--path", default="templates/index.html", help="Path to index.html (default: templates/index.html)")
    parser.add_argument("--revert", action="store_true", help="Restore the original index.html from its .bak backup")
    args = parser.parse_args()

    target = Path(args.path)
    backup = target.with_suffix(target.suffix + ".bak")

    if args.revert:
        if not backup.exists():
            print(f"No backup found at {backup}. Nothing to revert.")
            sys.exit(1)
        shutil.copy2(backup, target)
        print(f"Restored {target} from {backup}.")
        return

    if not target.exists():
        print(f"File not found: {target}. Run this script from the root of your repository.")
        sys.exit(1)

    if not backup.exists():
        shutil.copy2(target, backup)
        print(f"[ok]   Created backup at {backup}")

    original = target.read_text(encoding="utf-8")
    updated, logs = patch_html(original)
    for line in logs:
        print(line)

    if updated != original:
        target.write_text(updated, encoding="utf-8")
        print(f"\nDone! Updated {target}. Refresh your Flask tab with Ctrl+Shift+R.")
    else:
        print("\nNo changes needed — theme is already installed.")


if __name__ == "__main__":
    main()
