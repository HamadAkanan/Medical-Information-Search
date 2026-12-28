"""
Optional Google Colab full-screen launcher for Medical-Information-Search.

Avoids duplicate-port crashes on re-run, skips the cramped inline iframe by
default, and prints a clear clickable button that opens the app in its own
dedicated browser tab ready for F11 / Full Screen recording.

Usage inside a Colab cell:
    from run_colab_fullscreen import launch
    launch(port=5000)                    # Full-tab button only (recommended)
    launch(port=5000, show_iframe=True)  # Also show inline Colab preview
"""

import socket
import threading
import time
from app import app


def _port_in_use(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.3)
        return s.connect_ex(("127.0.0.1", port)) == 0


def _start_server(port: int) -> None:
    if _port_in_use(port):
        print(f"Flask server is already running on port {port} — reusing existing server.")
        return

    def _run():
        app.run(host="0.0.0.0", port=port, debug=False, use_reloader=False, threaded=True)

    threading.Thread(target=_run, daemon=True).start()
    for _ in range(25):
        if _port_in_use(port):
            break
        time.sleep(0.2)


def launch(port: int = 5000, show_iframe: bool = False) -> None:
    _start_server(port)

    try:
        from google.colab import output
        from IPython.display import display, HTML

        try:
            proxy_url = output.eval_js(f"google.colab.kernel.proxyPort({port})")
            display(HTML(f"""
            <div style="font-family:system-ui,sans-serif;padding:14px 18px;border-radius:12px;
                        background:linear-gradient(135deg,#3c0f33,#7c1d59);color:#fff;margin:8px 0;">
              <div style="font-size:15px;font-weight:700;margin-bottom:6px;">
                Medical Information Search is running on port {port}
              </div>
              <a href="{proxy_url}" target="_blank" rel="noopener noreferrer"
                 style="display:inline-block;padding:8px 16px;background:#fff;color:#6b1b4e;
                        font-weight:700;text-decoration:none;border-radius:8px;margin-right:10px;">
                Open Full-Screen Tab &#x2197;
              </a>
              <span style="font-size:13px;opacity:0.9;">
                Tip: click the button above, then press <b>F11</b> (or the header <b>Full Screen</b> button).
              </span>
            </div>
            """))
        except Exception:
            output.serve_kernel_port_as_window(port)

        if show_iframe:
            output.serve_kernel_port_as_iframe(port, height=820)

    except ImportError:
        print(f"Running locally — open http://127.0.0.1:{port} in your browser.")


if __name__ == "__main__":
    launch()
