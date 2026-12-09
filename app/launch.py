"""Ярлик FaceInsight: підняти сервіс, якщо він ще не працює, і відкрити вікно програми.

Користувачу нічого не треба запускати чи налаштовувати:
- сервіс стартує прихованим (pythonw) і сам закривається, коли вікно закрите й роботи немає;
- вікно - Edge (є в кожній Windows) або Chrome у режимі застосунку: без адресного рядка й вкладок,
  зі своїм профілем, де камера й мікрофон для програми дозволені заздалегідь;
- поки сервіс піднімається, видно маленьку заставку, а не «нічого не сталось».
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
import webbrowser
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from faceinsight import config  # noqa: E402  (легкий модуль: лише шляхи)

URL = f"http://{config.HOST}:{config.PORT}/"
PROFILE = Path(os.environ.get("LOCALAPPDATA", config.DATA_DIR)) / "FaceInsight" / "window"
NO_WINDOW = 0x08000000 | 0x00000008 | 0x00000200   # CREATE_NO_WINDOW | DETACHED_PROCESS | NEW_PROCESS_GROUP
BROWSERS = (
    r"%ProgramFiles(x86)%\Microsoft\Edge\Application\msedge.exe",
    r"%ProgramFiles%\Microsoft\Edge\Application\msedge.exe",
    r"%LOCALAPPDATA%\Microsoft\Edge\Application\msedge.exe",
    r"%ProgramFiles%\Google\Chrome\Application\chrome.exe",
    r"%ProgramFiles(x86)%\Google\Chrome\Application\chrome.exe",
    r"%LOCALAPPDATA%\Google\Chrome\Application\chrome.exe",
)


def service_state() -> str:
    """ready - наш сервіс відповідає; busy - порт зайняв хтось інший; off - нікого."""
    try:
        with urllib.request.urlopen(URL + "api/status", timeout=0.8) as response:
            return "ready" if "version" in json.loads(response.read().decode("utf-8")) else "busy"
    except (OSError, ValueError):
        try:
            urllib.request.urlopen(URL, timeout=0.8)
            return "busy"
        except urllib.error.HTTPError:
            return "busy"
        except OSError:
            return "off"


def start_service():
    pythonw = Path(sys.executable).with_name("pythonw.exe")
    executable = str(pythonw if pythonw.exists() else sys.executable)
    subprocess.Popen([executable, str(HERE / "run.py")], cwd=str(config.ROOT), creationflags=NO_WINDOW,
                     stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, close_fds=True)


def prepare_profile():
    """Свій профіль вікна: камера й мікрофон для програми дозволені одразу (запит лише на вибір вікна дзвінка)."""
    preferences = PROFILE / "Default" / "Preferences"
    if preferences.exists():
        return
    preferences.parent.mkdir(parents=True, exist_ok=True)
    allow = {f"{URL.rstrip('/')},*": {"setting": 1}}
    preferences.write_text(json.dumps({
        "profile": {"content_settings": {"exceptions": {"media_stream_camera": allow, "media_stream_mic": allow}},
                    "default_content_setting_values": {"notifications": 2}},
        "browser": {"has_seen_welcome_page": True, "check_default_browser": False},
        "translate": {"enabled": False},
    }), encoding="utf-8")


def open_window() -> bool:
    for pattern in BROWSERS:
        browser = Path(os.path.expandvars(pattern))
        if browser.is_file():
            subprocess.Popen([str(browser), f"--app={URL}", f"--user-data-dir={PROFILE}", "--no-first-run",
                              "--no-default-browser-check", "--disable-features=Translate", "--lang=uk",
                              "--window-size=1440,920"], creationflags=NO_WINDOW, close_fds=True)
            return True
    return webbrowser.open(URL)


def wait_with_splash(timeout: float = 40.0) -> bool:
    """Чекаємо сервіс; якщо довше миті - показуємо заставку, щоб було видно, що програма запускається."""
    started = time.time()
    deadline = started + timeout
    while time.time() - started < 0.8:
        if service_state() == "ready":
            return True
        time.sleep(0.15)
    try:
        import tkinter as tk
        root = tk.Tk()
    except Exception:  # noqa: BLE001 - без заставки теж запускаємось, просто мовчки чекаємо
        while time.time() < deadline:
            if service_state() == "ready":
                return True
            time.sleep(0.3)
        return False
    root.overrideredirect(True)
    root.configure(bg="#0a0e17")
    width, height = 340, 120
    root.geometry(f"{width}x{height}+{(root.winfo_screenwidth() - width) // 2}+{(root.winfo_screenheight() - height) // 2}")
    root.attributes("-topmost", True)
    tk.Label(root, text="FaceInsight", fg="#e8edf7", bg="#0a0e17", font=("Segoe UI Semibold", 16)).pack(pady=(26, 4))
    status = tk.Label(root, text="запускаю…", fg="#8b97b0", bg="#0a0e17", font=("Segoe UI", 10))
    status.pack()
    result = {"ready": False}

    def poll():
        if service_state() == "ready":
            result["ready"] = True
            root.destroy()
        elif time.time() > deadline:
            root.destroy()
        else:
            root.after(250, poll)

    root.after(100, poll)
    root.mainloop()
    return result["ready"]


def message(text: str):
    try:
        import ctypes
        ctypes.windll.user32.MessageBoxW(None, text, "FaceInsight", 0x30)
    except (AttributeError, OSError):
        print(text)


def main():
    state = service_state()
    if state == "busy":
        message(f"Порт {config.PORT} зайняв інший застосунок. Закрийте його або задайте FACEINSIGHT_PORT.")
        return
    if state == "off":
        start_service()
        if not wait_with_splash():
            message(f"Сервіс FaceInsight не запустився. Подробиці - у {config.LOGS_DIR / 'service.log'}")
            return
    prepare_profile()
    open_window()


if __name__ == "__main__":
    main()
