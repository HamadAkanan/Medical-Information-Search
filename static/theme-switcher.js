/* Medical Information Search — Live Theme Switcher & Fullscreen Toggle */
(function () {
  const STORAGE_KEY = "mis-theme";
  const VALID_THEMES = ["berry", "crimson", "orchid"];
  const LOGO_FILES = {
    berry: "logo.svg",
    crimson: "logo-crimson.svg",
    orchid: "logo-orchid.svg",
  };

  const root = document.documentElement;

  function applyTheme(theme) {
    const selected = VALID_THEMES.includes(theme) ? theme : "berry";
    if (selected === "berry") {
      root.removeAttribute("data-theme");
    } else {
      root.setAttribute("data-theme", selected);
    }

    try {
      localStorage.setItem(STORAGE_KEY, selected);
    } catch (_) {
      // Ignore storage errors inside restricted iframes
    }

    document.querySelectorAll("[data-set-theme]").forEach(function (btn) {
      const isCurrent = btn.dataset.setTheme === selected;
      btn.classList.toggle("is-current", isCurrent);
      btn.setAttribute("aria-pressed", isCurrent ? "true" : "false");
    });

    // Dynamically swap the header SVG logo badge when data-logo-dir is provided
    const logoImg = document.querySelector(".brand-logo-img[data-logo-dir]");
    if (logoImg) {
      const base = logoImg.dataset.logoDir.replace(/\/+$/, "");
      logoImg.src = base + "/" + LOGO_FILES[selected];
    }
  }

  function initThemeControls() {
    let saved = "berry";
    try {
      saved = localStorage.getItem(STORAGE_KEY) || "berry";
    } catch (_) {
      saved = "berry";
    }
    applyTheme(saved);

    document.querySelectorAll("[data-set-theme]").forEach(function (btn) {
      btn.addEventListener("click", function () {
        applyTheme(btn.dataset.setTheme);
      });
    });

    // Optional browser Fullscreen toggle for demo recordings
    const fsBtn = document.querySelector("[data-toggle-fullscreen]");
    if (fsBtn) {
      const label = fsBtn.querySelector(".fs-label");

      function updateFsLabel() {
        const active = Boolean(document.fullscreenElement);
        fsBtn.setAttribute("aria-pressed", active ? "true" : "false");
        fsBtn.title = active ? "Exit full screen (Esc)" : "Enter full screen (F11)";
        if (label) label.textContent = active ? "Exit Full" : "Full Screen";
      }

      fsBtn.addEventListener("click", function () {
        if (!document.fullscreenElement) {
          root.requestFullscreen?.().catch(function () {
            // Silently ignore if iframe policy blocks fullscreen; use F11 in a new tab
          });
        } else {
          document.exitFullscreen?.();
        }
      });

      document.addEventListener("fullscreenchange", updateFsLabel);
      updateFsLabel();
    }
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", initThemeControls);
  } else {
    initThemeControls();
  }
})();
