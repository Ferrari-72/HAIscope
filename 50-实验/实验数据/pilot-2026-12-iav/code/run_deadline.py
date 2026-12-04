"""Enforce the launch and absolute stop times of an existing queue."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time

import psutil


def event(kind, **data):
    print(json.dumps({"time": datetime.now(timezone.utc).isoformat(), "event": kind, **data}), flush=True)


def pause_until(when):
    while (remaining := (when - datetime.now(timezone.utc)).total_seconds()) > 0:
        time.sleep(min(remaining, 10))


def worker_commands(queue):
    jobs = json.loads(queue.read_text(encoding="utf-8-sig"))
    return {tuple(job["argv"]) for job in jobs}


def current_process(pid, created, argv):
    try:
        process = psutil.Process(pid)
        if process.create_time() == created and process.cmdline() == argv:
            return process
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        pass
    return None


def worker_handles(commands, parent_pid, parent_created):
    workers = {}
    for child, parent in psutil._psplatform.ppid_map().items():
        if parent != parent_pid:
            continue
        try:
            proc = psutil.Process(child)
            created, argv = proc.create_time(), proc.cmdline()
            if created >= parent_created and tuple(argv) in commands:
                workers[child] = (created, argv)
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    return workers


def stop_process(pid, created, argv):
    process = current_process(pid, created, argv)
    if process is None:
        return False
    try:
        process.kill()
        process.wait(timeout=10)
        return True
    except psutil.NoSuchProcess:
        return False


def enforce(pid, queue, no_new, hard_stop):
    supervisor = psutil.Process(pid)
    created = supervisor.create_time()
    command = supervisor.cmdline()
    scripts = {"code/run_watchdog.py", "run_watchdog.py"}
    try:
        queue_arg = command[command.index("--jobs") + 1]
    except (ValueError, IndexError) as error:
        raise ValueError("Supervisor has no verified --jobs argument") from error
    supervisor_cwd = Path(supervisor.cwd())
    if not any(arg in scripts for arg in command) or (supervisor_cwd / queue_arg).resolve() != queue:
        raise ValueError("Supervisor command does not identify the specified batch queue")
    commands = worker_commands(queue)
    event("armed", supervisor=pid, supervisor_created=datetime.fromtimestamp(created, timezone.utc).isoformat(),
          no_new=no_new.isoformat(), hard_stop=hard_stop.isoformat(), queue=str(queue))

    pause_until(no_new)
    survivors = worker_handles(commands, pid, created)
    stopped = stop_process(pid, created, command)
    survivors.update(worker_handles(commands, pid, created))
    event("no_new", supervisor=pid, stopped=stopped, retained_workers=sorted(survivors))

    pause_until(hard_stop)
    terminated = []
    for worker, (identity, arguments) in survivors.items():
        if stop_process(worker, identity, arguments):
            terminated.append(worker)
    event("hard_stop", stopped_workers=sorted(terminated))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pid", type=int, required=True)
    parser.add_argument("--queue", type=Path, required=True)
    parser.add_argument("--no-new", type=datetime.fromisoformat, required=True)
    parser.add_argument("--hard-stop", type=datetime.fromisoformat, required=True)
    args = parser.parse_args()
    if args.no_new.utcoffset() is None or args.hard_stop.utcoffset() is None or args.no_new >= args.hard_stop:
        parser.error("use two ordered absolute timestamps with UTC offsets")
    enforce(args.pid, args.queue.resolve(), args.no_new, args.hard_stop)


if __name__ == "__main__":
    main()
