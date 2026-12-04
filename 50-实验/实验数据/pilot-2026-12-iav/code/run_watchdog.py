"""Watch a queued API job by model and cache scope, or log a throughput checkpoint."""

import argparse
from collections import defaultdict, deque
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from threading import Lock
import time


QUIET_SECONDS = 300
MAX_STALLS = 3
POLL_SECONDS = 10
BILLING_EXIT = 12
RETRYABLE = re.compile(r"APITimeoutError|APIConnectionError|Error code: (?:429|5\d\d)\b")
BILLING = re.compile(r"Error code: 402\b|(?:code[\"']?\s*:\s*)30001\b")
_EVENT_LOCK = Lock()


def ledger_rows(path):
    with path.open("rb") as ledger:
        for line in ledger:
            if not line.endswith(b"\n"):
                break
            yield json.loads(line)


def matches(row, filters):
    scope = row.get("cache_scope")
    if scope and isinstance(scope, str):
        try:
            scope = json.loads(scope)
        except ValueError:
            return False
    return isinstance(scope, list) and any(
        row["model"] == model
        and len(scope) >= len(prefix)
        and all(e is None or a == e for a, e in zip(scope, prefix))
        for model, prefix in filters
    )


def matching_hashes(path, model, prefix, *, progress=None):
    filters = [(entry["model"], entry["scope_prefix"]) for entry in progress] if progress else [(model, prefix)]
    return {row["request_hash"] for row in ledger_rows(path) if matches(row, filters)}


def matching_rows(path, progress):
    for row in ledger_rows(path):
        scope = row.get("cache_scope")
        for entry in progress:
            if row["model"] != entry["model"]:
                continue
            if "scope_text_prefix" in entry:
                if isinstance(scope, str) and scope.startswith(entry["scope_text_prefix"]):
                    yield row
                    break
            elif matches(row, [(entry["model"], entry["scope_prefix"])]):
                yield row
                break


def event(kind, **details):
    line = json.dumps({"time": datetime.now(timezone.utc).isoformat(), "event": kind, **details}) + "\n"
    with _EVENT_LOCK:
        sys.stdout.write(line)
        sys.stdout.flush()


def monitor(job, prefix, log_directory, adopted=None):
    cwd = Path(job["cwd"])
    ledger = cwd / job["ledger_path"]
    log_directory = log_directory.resolve()
    log_directory.mkdir(parents=True, exist_ok=True)
    filters = job.get("progress") or [{"model": job["model"], "scope_prefix": prefix}]

    def progress_snapshot():
        return {
            row["request_hash"]: datetime.fromisoformat(row["timestamp"])
            for row in matching_rows(ledger, filters)
        }

    handles = progress_snapshot()
    stalls = attempt = 0
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    while stalls < MAX_STALLS:
        attempt += 1
        adopted_worker = adopted is not None
        if adopted_worker:
            child, out_path, err_path = adopted
            adopted = None
            event("adopted", job=job["job_id"], pid=child.pid, existing=len(handles),
                  stdout=str(out_path), stderr=str(err_path))
        else:
            if "preflight_argv" in job:
                while True:
                    check = subprocess.run(job["preflight_argv"], cwd=cwd, creationflags=flags)
                    event("launch_preflight", job=job["job_id"], status=check.returncode)
                    if check.returncode == 0:
                        break
                    if check.returncode == BILLING_EXIT:
                        return BILLING_EXIT
                    if check.returncode != 75:
                        return check.returncode
                    time.sleep(30)
            stem = log_directory / f"{job['job_id']}.watch-{attempt}"
            out_path = Path(str(stem) + ".stdout.log")
            err_path = Path(str(stem) + ".stderr.log")
            with out_path.open("xb") as out, err_path.open("xb") as err:
                child = subprocess.Popen(
                    job["argv"], cwd=cwd, stdout=out, stderr=err, creationflags=flags,
                    env=os.environ | job.get("env", {}),
                )
            event("started", job=job["job_id"], pid=child.pid, attempt=attempt,
                  existing=len(handles), stdout=str(out_path), stderr=str(err_path))
        started_at = datetime.now(timezone.utc)
        if adopted_worker and hasattr(child, "started_at"):
            started_at = child.started_at
        last_progress = max([started_at, *handles.values()])
        last = time.monotonic() - max(0, (datetime.now(timezone.utc) - last_progress).total_seconds())
        progressed = False
        killed = False
        while True:
            current = progress_snapshot()
            new = current.keys() - handles.keys()
            if new:
                handles.update((key, current[key]) for key in new)
                last_progress = max(last_progress, *(current[key] for key in new))
                last = time.monotonic() - max(0, (datetime.now(timezone.utc) - last_progress).total_seconds())
                progressed = True
                event("progress", pid=child.pid, added=len(new), total=len(handles))
            status = child.poll()
            if status is not None:
                break
            if time.monotonic() - last >= QUIET_SECONDS:
                child.kill()
                status = child.wait()
                killed = True
                break
            time.sleep(POLL_SECONDS)

        err_text = err_path.read_text(encoding="utf-8", errors="replace") if err_path.is_file() else ""
        event("terminal", pid=child.pid, status=status, stalled=killed, total=len(handles),
              last_progress_at=last_progress.isoformat())
        if status == 0 or (adopted_worker and not killed):
            verify = subprocess.run(job["verify_argv"], cwd=cwd, creationflags=flags)
            event("verified", status=verify.returncode)
            if status == 0 or verify.returncode == 0:
                return verify.returncode
        if BILLING.search(err_text):
            event("blocked", reason="provider_402")
            return BILLING_EXIT
        if not killed and not RETRYABLE.search(err_text):
            event("blocked", reason="nonretryable_exit")
            return 2
        if "Error code: 429" in err_text:
            env_key = "HAISCOPE_BATCH_CONCURRENCY"
            minimum = job.get("minimum_concurrency", 4)
            if "--concurrency" in job["argv"]:
                pos = job["argv"].index("--concurrency") + 1
                value = max(minimum, int(job["argv"][pos]) // 2)
                job["argv"][pos] = str(value)
                event("rate_limit_backoff", job=job["job_id"], concurrency=value)
            elif job.get("halve_batch_environment") and env_key in job.get("env", {}):
                value = max(minimum, int(job["env"][env_key]) // 2)
                job["env"][env_key] = str(value)
                event("rate_limit_backoff", job=job["job_id"], concurrency=value)
        stalls = 1 if progressed else stalls + 1
    event("blocked", reason="three_attempts_without_progress", job=job["job_id"])
    return 2


def supervise_queue(job_path, log_directory, slots, adoption=None):
    jobs = json.loads(job_path.read_text(encoding="utf-8-sig"))
    if not isinstance(jobs, list) or not jobs or len({job["job_id"] for job in jobs}) != len(jobs):
        raise ValueError("Queue must contain distinct job IDs")
    pending = defaultdict(deque)
    by_id = {job["job_id"]: job for job in jobs}
    for job in jobs:
        if not job.get("model") or not job.get("progress"):
            raise ValueError(f"{job['job_id']}: queue requires model and progress filters")
        pending[job["model"]].append(job)
    running = {}
    cap = {}
    failed = False
    with ThreadPoolExecutor(max_workers=slots * len(pending)) as pool:
        if adoption:
            import psutil

            specs = json.loads(adoption.read_text(encoding="utf-8-sig"))
            for spec in specs:
                job = by_id[spec["job_id"]]
                try:
                    child = AttachedProcess(spec, expected=job["argv"][1:])
                except psutil.NoSuchProcess:
                    continue
                pending[job["model"]].remove(job)
                adopted = (child, Path(spec["stdout"]), Path(spec["stderr"]))
                running[pool.submit(monitor, job, None, log_directory, adopted)] = job
            for queue in pending.values():
                for job in list(queue):
                    output = Path(job["cwd"]) / job["expected_path"]
                    if output.is_file():
                        verified = subprocess.run(job["verify_argv"], cwd=job["cwd"],
                                                  creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                        if verified.returncode == 0:
                            queue.remove(job)
                            event("queue_job_terminal", job=job["job_id"], status=0, resumed=True)
        while running or any(pending.values()):
            for model, queue in pending.items():
                while queue and sum(job["model"] == model for job in running.values()) < slots:
                    job = queue.popleft()
                    if "--concurrency" in job["argv"] and model in cap:
                        pos = job["argv"].index("--concurrency") + 1
                        job["argv"][pos] = str(min(int(job["argv"][pos]), cap[model]))
                    running[pool.submit(monitor, job, None, log_directory)] = job
            finished, _ = wait(running, return_when=FIRST_COMPLETED)
            for future in finished:
                job = running.pop(future)
                status = future.result()
                failed |= status != 0
                event("queue_job_terminal", job=job["job_id"], status=status)
                if "--concurrency" in job["argv"]:
                    level = int(job["argv"][job["argv"].index("--concurrency") + 1])
                    model = job["model"]
                    cap[model] = min(cap.get(model, level), level)
                if status == BILLING_EXIT:
                    for queue in pending.values():
                        queue.clear()
                    event("queue_stopped", reason="provider_402")
    return 2 if failed else 0


class AttachedProcess:
    def __init__(self, spec, version=None, agent=None, rep=None, *, expected=None):
        import psutil

        self.psutil = psutil
        self.pid = spec["pid"]
        self.process = psutil.Process(self.pid)
        self.started_at = datetime.fromtimestamp(self.process.create_time(), timezone.utc)
        args = self.process.cmdline()
        if expected is None:
            expected = ["code/run_base_grid.py", "run", "--version", version, "--agent", agent, "--rep", str(rep)]
        if not any(args[i:i+len(expected)] == expected for i in range(len(args))):
            raise ValueError(f"PID {self.pid} command does not match {version}/{agent}/rep{rep}")

    def poll(self):
        try:
            status = self.process.wait(timeout=0)
            return 1 if status is None else status
        except self.psutil.TimeoutExpired:
            return None
        except self.psutil.NoSuchProcess:
            return 1

    def kill(self):
        self.process.kill()

    def wait(self):
        return self.process.wait()


def run_grid(args):
    from run_base_grid import AGENTS, PILOT, VERSIONS, active_models, load_items, scan_grid, summarize
    import psutil

    order = (
        ("G", 0), ("G-1", 0), ("G-1", 1), ("G", 1),
        ("G-2", 0), ("G-3", 0), ("G-2", 1), ("G-3", 1),
    )
    initial = json.loads(args.adopt.read_text(encoding="utf-8-sig"))
    specs = {(spec["version"], spec["agent"], spec["rep"]): spec for spec in initial}
    items = load_items()
    completed = scan_grid(items)
    models = active_models()
    wanted = {(version, agent, rep) for version in VERSIONS for agent in AGENTS for rep in (0, 1)}
    pending = {agent: [(v, agent, r) for v, r in order if (v, agent, r) not in completed] for agent in AGENTS}
    running = {}
    reported = set()

    def submit(pool, key, adopted=None):
        version, agent, rep = key
        cell_args = ["--version", version, "--agent", agent, "--rep", str(rep)]
        command = [sys.executable, "-B", "-X", "utf8", "-u", "code/run_base_grid.py"]
        concurrency = args.a_concurrency if agent == "A" else args.b_concurrency
        job = {
            "job_id": f"socialtc-{version}-{agent}-rep{rep}-base",
            "cwd": str(PILOT), "ledger_path": "runs/ledger.jsonl", "model": models[agent],
            "argv": [*command, "run", *cell_args, "--concurrency", str(concurrency)],
            "verify_argv": [*command, "verify", *cell_args],
            "env": {"HAISCOPE_ANNOTATION_PROFILE": (
                os.environ.get("HAISCOPE_ANNOTATION_PROFILE", "baseline") if agent == "A" else "baseline"
            )},
        }
        prefix = ["annotate", "socialtc", version, None, rep, "base"]
        running[pool.submit(monitor, job, prefix, args.log_directory, adopted)] = key

    with ThreadPoolExecutor(max_workers=6) as pool:
        for key, spec in specs.items():
            if key not in wanted:
                raise ValueError(f"Invalid adopted cell: {key}")
            if key in completed:
                continue
            try:
                child = AttachedProcess(spec, *key)
            except psutil.NoSuchProcess:
                continue
            pending[key[1]].remove(key)
            submit(pool, key, (child, Path(spec["stdout"]), Path(spec["stderr"])))
        while any(pending.values()) or running:
            for agent, limit in (("A", args.a_slots), ("B", args.b_slots)):
                while pending[agent] and sum(key[1] == agent for key in running.values()) < limit:
                    submit(pool, pending[agent].pop(0))
            finished, _ = wait(running, return_when=FIRST_COMPLETED)
            for future in finished:
                key = running.pop(future)
                status = future.result()
                event("grid_cell_terminal", cell=list(key), status=status)
                if status == BILLING_EXIT:
                    for queue in pending.values():
                        queue.clear()
                    event("grid_queue_stopped", reason="provider_402")
            completed = scan_grid(items)
            ready = {v for v in VERSIONS if all((v, a, r) in completed for a in AGENTS for r in (0, 1))}
            if "G" in ready and ready - {"G"} - reported:
                summarize(items, completed)
                reported.update(ready - {"G"})
    return 0 if len(completed) == len(wanted) else 2


def checkpoint(ledger, start, minutes, job=None):
    end = start + timedelta(minutes=minutes)
    while (remaining := (end - datetime.now(timezone.utc)).total_seconds()) > 0:
        time.sleep(min(POLL_SECONDS, remaining))
    filters = [(entry["model"], entry["scope_prefix"]) for entry in job["progress"]] if job else None
    rows = [
        row for row in ledger_rows(ledger)
        if start <= datetime.fromisoformat(row["timestamp"]) < end and (filters is None or matches(row, filters))
    ]
    count = len(rows)
    event("checkpoint", start=start.isoformat(), end=end.isoformat(),
          new_rows=count, calls_per_minute=count / minutes,
          input_tokens=sum(row["prompt_tokens"] or 0 for row in rows),
          cached_input_tokens=sum(row["cached_tokens"] or 0 for row in rows))
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    watch = commands.add_parser("watch")
    watch.add_argument("--job", type=Path, required=True)
    watch.add_argument("--scope-prefix", type=json.loads,
                       help="JSON cache-scope prefix, with null matching any value at that position")
    watch.add_argument("--log-directory", type=Path, required=True)
    watch.add_argument("--adopt", type=Path, help="JSON descriptor of the existing worker and its logs")
    sample = commands.add_parser("checkpoint")
    sample.add_argument("--ledger", type=Path, required=True)
    sample.add_argument("--start", type=datetime.fromisoformat, required=True)
    sample.add_argument("--minutes", type=int, choices=(5, 10, 30), required=True)
    sample.add_argument("--job", type=Path, help="count only requests matching this job's progress filters")
    grid = commands.add_parser("grid")
    grid.add_argument("--adopt", type=Path, required=True)
    grid.add_argument("--log-directory", type=Path, required=True)
    grid.add_argument("--a-slots", type=int, choices=(1, 2, 3), default=3)
    grid.add_argument("--b-slots", type=int, choices=(1, 2, 3), default=2)
    grid.add_argument("--a-concurrency", type=int, choices=(8, 16, 32, 64), default=8)
    grid.add_argument("--b-concurrency", type=int, choices=(8, 16, 32, 64), default=16)
    batch = commands.add_parser("batch")
    batch.add_argument("--jobs", type=Path, required=True)
    batch.add_argument("--log-directory", type=Path, required=True)
    batch.add_argument("--slots", type=int, choices=(1, 2, 3), default=3)
    batch.add_argument("--adopt", type=Path)
    args = parser.parse_args()
    if args.command == "grid":
        return run_grid(args)
    if args.command == "batch":
        return supervise_queue(args.jobs, args.log_directory, args.slots, args.adopt)
    if args.command == "checkpoint":
        if args.start.utcoffset() is None:
            parser.error("--start requires a UTC offset")
        job = json.loads(args.job.read_text(encoding="utf-8-sig")) if args.job else None
        return checkpoint(args.ledger, args.start, args.minutes, job)
    job = json.loads(args.job.read_text(encoding="utf-8-sig"))
    if not job.get("progress") and (not isinstance(args.scope_prefix, list) or not args.scope_prefix):
        parser.error("--scope-prefix requires a nonempty JSON array unless the job specifies progress filters")
    adopted = None
    if args.adopt:
        import psutil
        spec = json.loads(args.adopt.read_text(encoding="utf-8-sig"))
        out_path, err_path = Path(spec["stdout"]), Path(spec["stderr"])
        try:
            child = AttachedProcess(spec, expected=spec["expected_argv"])
        except psutil.NoSuchProcess:
            if "--concurrency" in job["argv"] and err_path.is_file() and "Error code: 429" in err_path.read_text(encoding="utf-8"):
                pos = job["argv"].index("--concurrency") + 1
                job["argv"][pos] = str(max(job.get("minimum_concurrency", 4), int(job["argv"][pos]) // 2))
        else:
            adopted = (child, out_path, err_path)
    return monitor(job, args.scope_prefix, args.log_directory, adopted)


if __name__ == "__main__":
    raise SystemExit(main())
