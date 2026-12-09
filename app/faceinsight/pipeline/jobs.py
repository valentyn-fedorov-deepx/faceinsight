"""Черга фонових задач: аналіз відеофайлів і збірка 3D-аватарів. Переживає перезапуск програми.

Дві черги, кожна з одним виконавцем: «аналіз» (CPU) і «3D» (GPU) - паралельні збірки на одній GPU
лише заважають одна одній, а аналіз файлу не повинен чекати на годинну збірку аватара.
"""
from __future__ import annotations

import json
import queue
import threading
import time
import traceback

from .. import bus
from ..db import db

LANES = {"file": "analysis", "avatar": "gpu"}


class Job:
    def __init__(self, row: dict):
        self.id = row["id"]
        self.session_id = row["session_id"]
        self.participant_id = row.get("participant_id")
        self.kind = row["kind"]
        self.payload = json.loads(row.get("payload") or "{}")
        self.cancelled = False

    def progress(self, value: float, message: str = "", **extra):
        db.update_job(self.id, progress=round(float(value), 4), message=message)
        bus.publish("job", id=self.id, session=self.session_id, participant=self.participant_id, kind=self.kind,
                    status="running", progress=round(float(value), 4), message=message, **extra)


class Runner:
    def __init__(self):
        self.queues = {lane: queue.Queue() for lane in set(LANES.values())}
        self.handlers: dict = {}
        self.current: dict = {}
        for lane, jobs in self.queues.items():
            threading.Thread(target=self._worker, args=(lane, jobs), daemon=True, name=f"jobs-{lane}").start()

    def register(self, kind: str, handler):
        self.handlers[kind] = handler

    def submit(self, session_id: str, kind: str, participant_id: str | None = None, payload: dict | None = None) -> str:
        job_id = db.add_job(session_id, kind, participant_id, payload)
        self.queues[LANES[kind]].put(job_id)
        bus.publish("job", id=job_id, session=session_id, participant=participant_id, kind=kind,
                    status="queued", progress=0.0, message="у черзі")
        return job_id

    def resume(self):
        """Незавершені на момент закриття задачі - знову в чергу (обірвані почнуться спочатку)."""
        for row in db.jobs():
            if row["status"] in ("queued", "running") and row["kind"] in LANES:
                db.update_job(row["id"], status="queued", progress=0.0, message="у черзі (після перезапуску)")
                self.queues[LANES[row["kind"]]].put(row["id"])

    def cancel(self, job_id: str):
        job = self.current.get(job_id)
        if job:
            job.cancelled = True
        else:
            db.update_job(job_id, status="cancelled", message="скасовано", finished_at=time.time())

    def busy(self) -> bool:
        return bool(self.current) or any(not q.empty() for q in self.queues.values())

    def _worker(self, lane: str, jobs: queue.Queue):
        while True:
            job_id = jobs.get()
            try:
                self._run(job_id)
            except Exception:  # noqa: BLE001 - виконавець черги не має вмирати від однієї задачі
                traceback.print_exc()

    def _run(self, job_id: str):
        row = db.one("SELECT * FROM jobs WHERE id=?", (job_id,))
        if not row or row["status"] not in ("queued",):
            return
        job = Job(row)
        handler = self.handlers.get(job.kind)
        if handler is None:
            db.update_job(job.id, status="failed", message=f"невідома задача {job.kind}")
            return
        self.current[job.id] = job
        db.update_job(job.id, status="running", started_at=time.time(), message="")
        bus.publish("job", id=job.id, session=job.session_id, participant=job.participant_id, kind=job.kind,
                    status="running", progress=0.0, message="")
        try:
            result = handler(job) or {}
            status = "cancelled" if job.cancelled else result.get("status", "done")
            message = result.get("message", "скасовано" if job.cancelled else "готово")
        except Exception as error:  # noqa: BLE001 - у стан задачі, щоб людина бачила, що сталось
            traceback.print_exc()
            status, message = "failed", str(error)
        finally:
            self.current.pop(job.id, None)
        db.update_job(job.id, status=status, message=message, finished_at=time.time(),
                      progress=1.0 if status == "done" else None)
        bus.publish("job", id=job.id, session=job.session_id, participant=job.participant_id, kind=job.kind,
                    status=status, progress=1.0 if status == "done" else 0.0, message=message)
        if status == "failed" and job.kind == "file":
            db.update_session(job.session_id, status="failed")
            bus.publish("session", session=job.session_id, status="failed", message=message)


runner = Runner()
