"""Sends each training run to the results page of the class (replaces Weights & Biases).

Used by main.py. Nothing to install, no account: only the class code, asked once and remembered in
.effdl.json next to this file. The group is the name of the machine of the first run (or --group).

If the server cannot be reached, the training goes on: the run is always written to runs/<id>.json.
"""
import json
import os
import shlex
import socket
import subprocess
import sys
import time
import urllib.request
import uuid

HERE = os.path.dirname(os.path.abspath(__file__))
SERVER = os.environ.get("EFFDL_SUIVI", "https://roustam.tail998fff.ts.net:10000")
IDENTITY = os.path.join(HERE, ".effdl.json")


def identity(group=None, code=None):
    """Group and class code: from the arguments, else the environment, else .effdl.json. Remembered for next time.
    Without any group name, the group is the name of the machine of the first run."""
    saved = {}
    if os.path.isfile(IDENTITY):
        with open(IDENTITY) as f:
            saved = json.load(f)
    group = group or os.environ.get("EFFDL_GROUP") or saved.get("group") or socket.gethostname().split(".")[0].lower()
    code = code or os.environ.get("EFFDL_CODE") or saved.get("code")
    if not code:
        sys.exit("First run: give the class code, it is remembered afterwards:\n"
                 "  python3.11 main.py --code CLASS_CODE")
    if (group, code) != (saved.get("group"), saved.get("code")):
        with open(IDENTITY, "w") as f:
            json.dump({"group": group, "code": code}, f)
    return group, code


def _post(path, payload, timeout=5):
    data = payload if isinstance(payload, bytes) else json.dumps(payload).encode()
    kind = "application/octet-stream" if isinstance(payload, bytes) else "application/json"
    req = urllib.request.Request(SERVER + path, data=data, headers={"Content-Type": kind})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def _code_changes():
    """What was changed in the code since the last commit (so that a run can be reproduced)."""
    try:
        return subprocess.run(["git", "diff", "HEAD", "--", "*.py"], cwd=HERE, capture_output=True, text=True, timeout=10).stdout
    except Exception:
        return ""


class Run:
    """One training run: start(), then epoch() after each epoch, then finish()."""

    def __init__(self, group, code, config, params, mac, note=""):
        self.record = dict(group=group, config=config, params=params, mac=mac, note=note,
                           cmd="python3.11 " + shlex.join(a for a in sys.argv if a != code).replace(" --code", ""),
                           machine=socket.gethostname().split(".")[0], epochs=[])
        self.id, self.key, self.t0 = uuid.uuid4().hex[:8], None, time.time()
        self.pending = []  # epochs that the server has not received yet: sent again with the next one
        try:
            answer = _post("/api/debut", dict(self.record, code=code, diff=_code_changes()))
            self.id, self.key = answer["id"], answer["cle"]
            print(f"Run {self.id}, group {group}: {SERVER}/resultats")
        except urllib.error.HTTPError as e:
            try:
                reason = json.loads(e.read()).get("erreur", "")
            except ValueError:
                reason = f"HTTP {e.code}"
            sys.exit(f"The results server refused the run: {reason}\n"
                     f"Check the class code (python3.11 main.py --code ...), or give a group name with --group.")
        except Exception as e:
            print(f"Results server unreachable ({type(e).__name__}): the run {self.id} stays local, in runs/.")
        os.makedirs(os.path.join(HERE, "runs"), exist_ok=True)
        self._save()

    def _save(self):
        with open(os.path.join(HERE, "runs", self.id + ".json"), "w") as f:
            json.dump(self.record, f)

    def _send(self, path, payload, timeout=5):
        if self.key is None:
            return
        try:
            return _post(path, payload, timeout)
        except Exception as e:
            print(f"(results server: {type(e).__name__}, not sent for now)")

    def epoch(self, epoch, **metrics):
        metrics = dict(metrics, epoch=epoch, seconds=round(time.time() - self.t0, 1))
        self.record["epochs"].append(metrics)
        self._save()
        self.pending.append(metrics)
        self._flush()

    def _flush(self):
        while self.pending and self._send("/api/epoque", dict(self.pending[0], id=self.id, cle=self.key)):
            self.pending.pop(0)

    def finish(self, final_accuracy, onnx_file=None):
        self.record["final_accuracy"] = final_accuracy
        self._save()
        self._flush()
        self._send("/api/fin", dict(id=self.id, cle=self.key, final_accuracy=final_accuracy))
        if onnx_file and self.key:
            with open(onnx_file, "rb") as f:
                self._send(f"/api/onnx?id={self.id}&cle={self.key}", f.read(), timeout=120)
