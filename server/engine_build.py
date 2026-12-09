"""Збірка 3D-аватара на замовлення програми FaceInsight (Windows): запускається всередині WSL.

Синхронно проходить увесь конвеєр (кадри -> маски -> трекінг FLAME -> навчання -> метрики -> 3D-сцена)
і пише етапи в data/avatar_jobs.json, звідки їх читає програма. Код повернення 0 - сцена готова.

python engine_build.py <субʼєкт> <відео.mp4> --fps 4 --test 12 --iters 14000
"""
import argparse
import sys
import time
from pathlib import Path

import avatar_jobs


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("subject")
    parser.add_argument("video", type=Path)
    parser.add_argument("--fps", type=float, default=4.0)
    parser.add_argument("--test", type=int, default=None)
    parser.add_argument("--iters", type=int, default=None)
    parser.add_argument("--dfov", type=float, default=58.0)
    args = parser.parse_args()
    job_id = args.subject
    avatar_jobs.update(job_id, завдання=job_id, субєкт=args.subject, стан="у черзі", запис=str(args.video),
                       створено=time.time(), частота=args.fps, тест=args.test, ітерацій=args.iters, джерело="програма")
    log_path = avatar_jobs.ROOT / "data" / f"avatar_{args.subject}.log"
    avatar_jobs._pipeline(job_id, args.subject, args.video, args.dfov, args.fps, log_path, args.test, args.iters)
    return 0 if avatar_jobs.jobs().get(job_id, {}).get("стан") == "готово" else 1


if __name__ == "__main__":
    sys.exit(main())
