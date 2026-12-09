"""Запуск сервісу: python -m faceinsight [--open]. Зазвичай його запускає FaceInsight.pyw (ярлик)."""
from __future__ import annotations

import argparse
import sys

from . import config


def main():
    parser = argparse.ArgumentParser(prog="faceinsight")
    parser.add_argument("--port", type=int, default=config.PORT)
    parser.add_argument("--open", action="store_true", help="відкрити вікно програми після старту")
    args = parser.parse_args()
    if sys.stdout is None or sys.stderr is None:  # pythonw: немає консолі - пишемо в лог
        log = open(config.LOGS_DIR / "service.log", "a", encoding="utf-8", buffering=1)
        sys.stdout = sys.stderr = log
    import uvicorn

    from .api.app import app

    if args.open:
        import threading
        import webbrowser
        threading.Timer(1.5, lambda: webbrowser.open(f"http://{config.HOST}:{args.port}/")).start()
    uvicorn.run(app, host=config.HOST, port=args.port, log_level="warning", ws_max_size=32 * 1024 * 1024)


if __name__ == "__main__":
    main()
