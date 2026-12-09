"""Події для інтерфейсу (Server-Sent Events): стан сесій і задач приходить сам, без опитування.

Публікують фонові потоки (аналіз файлу, мова, 3D), слухають асинхронні SSE-з'єднання вікна програми.
"""
from __future__ import annotations

import asyncio
import json
import threading
import time

_subscribers: list = []          # (loop, queue)
_lock = threading.Lock()
last_client_seen = time.time()   # для автозакриття сервісу, коли вікна програми немає


def publish(event_type: str, /, **data):
    message = json.dumps({"type": event_type, **data}, ensure_ascii=False, default=str)
    with _lock:
        targets = list(_subscribers)
    for loop, queue in targets:
        try:
            loop.call_soon_threadsafe(queue.put_nowait, message)
        except RuntimeError:  # цикл уже закрито - підписник зник
            pass


def subscribe():
    loop = asyncio.get_running_loop()
    queue: asyncio.Queue = asyncio.Queue(maxsize=500)
    with _lock:
        _subscribers.append((loop, queue))
    return queue


def unsubscribe(queue):
    with _lock:
        for item in list(_subscribers):
            if item[1] is queue:
                _subscribers.remove(item)


def clients() -> int:
    with _lock:
        return len(_subscribers)
