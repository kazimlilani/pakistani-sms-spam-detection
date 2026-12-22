"""Start the Flask dashboard and open the local URL.

Usage:
    .venv\\Scripts\\python.exe run_server.py
    .venv\\Scripts\\python.exe run_server.py --host 0.0.0.0 --port 5000
    .venv\\Scripts\\python.exe run_server.py --no-browser

The page is served at http://127.0.0.1:5000/ by default.  There is also a
separate OPEN_DASHBOARD.url shortcut in this folder for the local URL.
"""

from __future__ import annotations

import argparse
import os
import sys
import threading
import webbrowser

# Ensure imports work even when this file is launched from another folder.
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from spam_app.api import create_app  # noqa: E402  (path setup must run first)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the SMS spam checker dashboard.")
    parser.add_argument("--host", default=os.environ.get("SPAM_HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("SPAM_PORT", "5000")))
    parser.add_argument("--no-browser", action="store_true", help="Do not open a browser tab.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    app = create_app()
    browser_host = "127.0.0.1" if args.host in {"0.0.0.0", "::"} else args.host
    url = f"http://{browser_host}:{args.port}/"

    print("=" * 68)
    print("Pakistani SMS Spam Detection - Python backend")
    print("=" * 68)
    print(f"Dashboard URL: {url}")
    print("Press Ctrl+C to stop the server.")
    print("The first prediction may train and save the models automatically.")
    print()

    if not args.no_browser:
        threading.Timer(1.2, lambda: webbrowser.open(url)).start()

    app.run(host=args.host, port=args.port, debug=False, use_reloader=False, threaded=True)


if __name__ == "__main__":
    main()
