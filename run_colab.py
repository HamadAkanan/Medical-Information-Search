"""
Google Colab Launcher for the MedQuAD Medical Information Search Web App.
Starts Flask on a background thread and opens it using Colab's native port proxy
(no ngrok tokens, no localtunnel passwords).
"""
import os
import threading
import time
import urllib.request

from app import app


def _start_flask(port: int) -> None:
    app.run(host="0.0.0.0", port=port, debug=False, use_reloader=False)


def _wait_for_server(port: int, timeout: float = 15.0) -> bool:
    deadline = time.time() + timeout
    url = f"http://127.0.0.1:{port}/api/summary"
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=2) as resp:
                if resp.status == 200:
                    return True
        except Exception:
            time.sleep(0.3)
    return False


def launch(port: int = 5000, inline_iframe: bool = True, height: int = 780) -> None:
    """Launch the Flask app inside Google Colab (or print local URL outside Colab)."""
    thread = threading.Thread(target=_start_flask, args=(port,), daemon=True)
    thread.start()

    ready = _wait_for_server(port)
    if not ready:
        print(f"Server is still starting on port {port}. Wait a moment and refresh.")

    try:
        from google.colab import output  # type: ignore

        print("=" * 62)
        print("Medical Information Search Engine is LIVE on Google Colab!")
        print("Click the link below to open in a full browser tab (recommended):")
        print("=" * 62)
        output.serve_kernel_port_as_window(port)
        if inline_iframe:
            print("\nInline preview (resize browser window to test responsive layout):")
            output.serve_kernel_port_as_iframe(port, height=height)
    except ImportError:
        print(f"Running outside Google Colab -> open http://127.0.0.1:{port} in your browser.")


if __name__ == "__main__":
    launch(port=int(os.environ.get("PORT", 5000)))
