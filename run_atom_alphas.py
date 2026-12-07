"""Entry point for ATOM Alphas: starts the local studio server (port 8010) and opens Chrome."""

import argparse
import os
import shutil
import subprocess
import sys
import threading
import time
import urllib.request
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import uvicorn

from alpha_harness.config import DATA_DIR

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8010


def _open_window(url: str) -> None:
    deadline = time.monotonic() + 25.0
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(f"{url}/api/health", timeout=1.0) as r:
                if r.status == 200:
                    break
        except Exception:
            time.sleep(0.3)

    candidates = [
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
        shutil.which("chrome"),
        shutil.which("msedge"),
    ]
    for exe in candidates:
        if exe and os.path.exists(exe):
            subprocess.Popen([exe, f"--app={url}"], close_fds=True)
            return
    webbrowser.open(url)


def _server_running(url: str) -> bool:
    try:
        with urllib.request.urlopen(f"{url}/api/health", timeout=0.8) as r:
            return r.status == 200
    except Exception:
        return False


def main() -> None:
    parser = argparse.ArgumentParser(description="ATOM Alphas standalone local studio")
    parser.add_argument("--host", default=DEFAULT_HOST)
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    log_path = DATA_DIR / "atom.log"
    if sys.stdout is None or sys.stderr is None:
        log_f = open(log_path, "a", encoding="utf-8", buffering=1)
        if sys.stdout is None:
            sys.stdout = log_f
        if sys.stderr is None:
            sys.stderr = log_f

    url = f"http://{args.host}:{args.port}"
    if _server_running(url):
        if not args.no_browser:
            _open_window(url)
        return

    from alpha_harness.main import app

    server = uvicorn.Server(
        uvicorn.Config(
            app,
            host=args.host,
            port=args.port,
            log_level="info",
            log_config=None if os.name == "nt" else uvicorn.config.LOGGING_CONFIG,
        )
    )
    app.state.server = server

    if not args.no_browser:
        threading.Thread(target=_open_window, args=(url,), daemon=True).start()

    server.run()


if __name__ == "__main__":
    main()
