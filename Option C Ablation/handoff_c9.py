"""Attach the expanded follow-up queue to a running, pre-C9.5 supervisor on WSL."""
import json
import os
from pathlib import Path
import signal
import time

from filelock import FileLock, Timeout
import followup_queue as queue
from overnight import awake, now, read, write

HERE = queue.HERE
LOGS = HERE / "logs"
STATUS = LOGS / "followup.json"


def supervisor_identity(pid):
    """Identify this directory's plain full-queue process, including its Linux start time."""
    proc = Path("/proc") / str(pid)
    try:
        args = (proc / "cmdline").read_bytes().rstrip(b"\0").split(b"\0")
        if (proc / "cwd").resolve() != HERE or args[1:] != [b"-B", b"-u", b"followup_queue.py"]:
            return None
        return (proc / "stat").read_text().rsplit(")", 1)[1].split()[19]
    except (OSError, IndexError):
        return None


def register(state, pid, digest):
    if (state["pid"] != pid or state["status"] != "running" or state["seed"] != 7
            or state["parent_sha256"] != digest or state["cases"]["C9"]["status"] != "running"
            or state["cases"]["phase3"]["status"] != "queued"
            or tuple(state["cases"]) != tuple(c for c in queue.ORDER if c != "C9.5")):
        raise ValueError("Expected the previous queue to be training C9")
    cases = {**state["cases"], "C9.5": dict(status="queued", after="C9")}
    return dict(state, cases={c: cases[c] for c in queue.ORDER},
                handoff_pid=os.getpid(), updated=now())


def take_over():
    state = read(STATUS)
    pid = state["pid"]
    identity = supervisor_identity(pid)
    if not identity:
        raise ValueError("Active supervisor identity does not match this project")
    _, digest = queue.preflight(False)
    queue.study.verify_baseline(False, digest)
    spec = queue.study.ensemble_spec(False, digest)
    work = queue.study.folder("C9", False)
    worker = read(work / "status.json")
    if worker["status"] != "training" or worker["pid"] != state["cases"]["C9"]["pid"]:
        raise ValueError("C9 worker does not match the live queue")
    new = register(state, pid, digest)
    write(LOGS / "followup-before-c95.json", json.dumps(state, indent=2) + "\n")
    write(STATUS, json.dumps(new, indent=2) + "\n")
    print(now(), "C9.5 queued after C9, before Phase 3", spec, flush=True)

    # The C9 trainer holds its own lock until the last checkpoint, evaluation and report
    # have been written. Let the existing supervisor handle any C9 retry.
    while supervisor_identity(pid) == identity:
        try:
            with FileLock(work / ".lock", timeout=2):
                done = read(work / "status.json")
                if (done["status"] == "complete" and done["completed_epoch"] == 500
                        and not Path(f"/proc/{done['pid']}").exists()
                        and queue.verified("C9", False, digest)):
                    # Only retire the old dispatcher. It has the obsolete Phase 3 plan
                    # in memory. Never signal its process group or a training worker.
                    if supervisor_identity(pid) == identity and read(STATUS)["pid"] == pid:
                        print(now(), "C9 verified. Replacing previous dispatcher", pid, flush=True)
                        try:
                            os.kill(pid, signal.SIGTERM)
                        except ProcessLookupError:
                            pass
                    break
        except Timeout:
            continue
        time.sleep(.1)

    # Exclusive ownership of the GPU queue is always obtained before any launch.
    with FileLock(LOGS / "overnight.lock", timeout=60), awake(True):
        if not queue.verified("C9", False, digest):
            raise RuntimeError("C9 incomplete. Use followup.sh to recover the full queue.")
        print(now(), "Resuming with C9.5 and Phase 3", flush=True)
        return queue.queue()


if __name__ == "__main__":
    with FileLock(LOGS / "handoff-c9.lock", timeout=0):
        raise SystemExit(take_over())
