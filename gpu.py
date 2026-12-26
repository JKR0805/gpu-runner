#!/usr/bin/env python3
"""Run a project's script on a Colab GPU or a free Kaggle CPU machine and bring the results back.

Runs inside WSL (use gpu.cmd from Windows). Standard library only.

    gpu.cmd run --gpu L4 --hours 1 --max-units 4 -- python train.py --epochs 3
    gpu.cmd status
    gpu.cmd fetch SESSION      (recover results from a session that is still up)
    gpu.cmd stop SESSION

    gpu.cmd kaggle --hours 2 -- python prepare.py    (CPU only, 30 GB RAM, no Colab units)
    gpu.cmd fetch kaggle:NAME                        (collect a Kaggle run later)

`run` and `kaggle` only print a preview unless --yes is given.
"""

import argparse
import csv
import datetime as dt
import fnmatch
import hashlib
import json
import os
import re
import signal
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path

COLAB = os.environ.get("COLAB_BIN") or str(Path.home() / ".local/bin/colab")
KAGGLE = os.environ.get("KAGGLE_BIN") or str(Path.home() / ".local/bin/kaggle")
LOG = Path(__file__).resolve().parent / "usage_log.csv"
RESULTS = "colab_runs"
KAGGLE_RESULTS = "kaggle_runs"
KAGGLE_MAX_H = 12  # Kaggle's limit for a CPU session
KAGGLE_DATA = "-files"  # dataset name suffix: a notebook and a dataset cannot share a title

# Units/hour. GPUs: third-party, March 2026. CPU: measured here 2026-12-18. Used for previews only:
# the cap is enforced against the live rate once the VM exists.
RATES = {"T4": 1.19, "L4": 1.71, "A100": 5.40, "A100-80": 7.52, "G4": 8.71,
         "H100": None, "CPU": 0.08}

OVERHEAD_H = 0.5  # time allowed for setup, upload and download on top of --hours
PART = 32 * 1024 * 1024  # the CLI holds each transfer in memory, so split files

SKIP_DIRS = {".git", ".venv", "venv", "node_modules", "__pycache__", RESULTS, KAGGLE_RESULTS,
             ".mypy_cache", ".pytest_cache", ".ruff_cache", ".ipynb_checkpoints"}
SECRETS = [".env", ".env.*", "*.pem", "*.key", "*.p12", "id_rsa*", "id_ed25519*",
           "credentials*.json", "client_secret*.json", "service-account*.json",
           ".netrc", ".npmrc", ".pypirc", "kaggle.json", "secrets.*"]
SECRETS_OK = {".env.example", ".env.sample", ".env.template"}

# Detached process on the VM: releases the VM even if this computer is gone.
DEADMAN = r'''
import os, subprocess, sys
addr = os.environ.get("TBE_RUNTIME_ADDR")
if addr:
    subprocess.Popen([sys.executable, "-c",
        "import time,urllib.request as u\n"
        "time.sleep(%d)\n"
        "while True:\n"
        "    try: u.urlopen(u.Request('http://%s/unassign', data=b'', method='POST'), timeout=30)\n"
        "    except Exception: pass\n"
        "    time.sleep(60)\n" % (__SECS__, addr)],
        start_new_session=True, stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    print("DEADMAN_ARMED")
else:
    print("DEADMAN_UNAVAILABLE")
'''

# Runs on the VM. Always writes _manifest.json last, so results can be collected
# even if the connection dropped while the job was running.
DRIVER = r'''
import codecs, glob, hashlib, json, os, shutil, signal, subprocess, sys, tarfile, threading, traceback
cfg = json.loads(__CFG__)
root = cfg.get("root", "/content")
job = root + "/job"
out = os.path.join(job, cfg["out"])
open(root + "/_started", "w").close()
rc, timed_out = 1, False

def stream(cmd, limit):
    """Run cmd in the job folder, echo and log its output, kill it at the limit."""
    global timed_out
    env = dict(os.environ, PYTHONUNBUFFERED="1")
    p = subprocess.Popen(cmd, cwd=job, env=env, stdin=subprocess.DEVNULL,
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         start_new_session=True)
    done = threading.Event()
    def kill(sig):
        try: os.killpg(p.pid, sig)
        except ProcessLookupError: pass
    def watchdog():
        global timed_out
        if not done.wait(limit):
            timed_out = True
            kill(signal.SIGTERM)
            if not done.wait(20):
                kill(signal.SIGKILL)
    threading.Thread(target=watchdog, daemon=True).start()
    dec = codecs.getincrementaldecoder("utf-8")("replace")
    try:
        with open(os.path.join(out, "run.log"), "ab") as log:
            while True:
                b = os.read(p.stdout.fileno(), 65536)
                if not b: break
                log.write(b); log.flush()
                sys.stdout.write(dec.decode(b)); sys.stdout.flush()
        return p.wait()
    finally:
        done.set()
        kill(signal.SIGKILL)

try:
    import time
    t0 = time.time()
    os.makedirs(out, exist_ok=True)
    with open(root + "/_in.tar.gz", "wb") as w:
        for part in sorted(glob.glob(root + "/_in.part*")):
            with open(part, "rb") as r: shutil.copyfileobj(r, w)
            os.remove(part)
    with tarfile.open(root + "/_in.tar.gz") as t: t.extractall(job, filter="data")
    os.remove(root + "/_in.tar.gz")
    rc = 0
    if cfg["requirements"]:
        print("[gpu] installing", cfg["requirements"], flush=True)
        rc = stream([sys.executable, "-m", "pip", "install", "-q", "-r", cfg["requirements"]], cfg["limit"])
    if rc == 0 and not timed_out:
        print("[gpu] running", cfg["cmd"], flush=True)
        rc = stream(cfg["cmd"], max(1, cfg["limit"] - (time.time() - t0)))
except BaseException:
    rc = rc or 1
    traceback.print_exc()
finally:
    if timed_out: rc = 124
    parts = []
    try:
        with tarfile.open(root + "/_out.tar.gz", "w:gz", compresslevel=1) as t:
            if os.path.isdir(out): t.add(out, arcname=".")
        with open(root + "/_out.tar.gz", "rb") as r:
            while True:
                b = r.read(cfg["part"])
                if not b: break
                n = "_out.part%05d" % len(parts)
                with open(root + "/" + n, "wb") as w: w.write(b)
                parts.append({"name": n, "sha256": hashlib.sha256(b).hexdigest()})
    except BaseException:
        rc = rc or 1
        traceback.print_exc()
    with open(root + "/_manifest.tmp", "w") as f:
        json.dump({"rc": rc, "timed_out": timed_out, "parts": parts}, f)
    os.replace(root + "/_manifest.tmp", root + "/_manifest.json")
    print("[gpu] job finished, exit code", rc, flush=True)
'''

# Wrapped around DRIVER for Kaggle. The job runs outside /kaggle/working, so only
# the packed results and the manifest are saved. Always exits 0: the job's own exit
# code is in the manifest.
KAGGLE_BEFORE = r'''
import glob, os, shutil
_root = __ROOT__
os.makedirs(_root, exist_ok=True)
_found = glob.glob(__INPUT__ + "/**/bundle.bin", recursive=True)
if len(_found) != 1:
    raise SystemExit("expected one bundle.bin in the input, found %d" % len(_found))
shutil.copy(_found[0], _root + "/_in.part00000")
'''
KAGGLE_AFTER = r'''
for _f in sorted(glob.glob(_root + "/_out.part*")) + [_root + "/_manifest.json"]:
    shutil.move(_f, __OUTPUT__)
'''


def say(msg):
    print(f"[gpu] {msg}", flush=True)


def die(msg, code=2):
    say(f"ERROR: {msg}")
    sys.exit(code)


def colab(*args, stdin=None, capture=True, timeout=None):
    try:
        return subprocess.run(
            [COLAB, *args], text=True, timeout=timeout,
            stdin=subprocess.DEVNULL if stdin is None else None, input=stdin,
            stdout=subprocess.PIPE if capture else None,
            stderr=subprocess.STDOUT if capture else None)
    except subprocess.TimeoutExpired:
        return subprocess.CompletedProcess(args, 1, "timed out", "")


def usage():
    """(balance, units/hour, active sessions), or None if it cannot be read."""
    r = colab("usage", timeout=90)
    nums = [re.search(p, r.stdout or "") for p in
            (r"Current balance: (-?[\d.]+)", r"Usage rate: ([\d.]+)", r"Active assignments: (\d+)")]
    if r.returncode or not all(nums):
        return None
    return tuple(float(m.group(1)) for m in nums)


def is_secret(name):
    return name not in SECRETS_OK and any(fnmatch.fnmatch(name.lower(), p) for p in SECRETS)


def collect(project, includes, excludes, out):
    """Files to upload: what git would track if this is a repo, else everything."""
    def walk(top):
        for d, dirs, files in os.walk(top):
            dirs[:] = [x for x in dirs if x not in SKIP_DIRS]
            for f in files:
                yield (Path(d) / f).relative_to(project)

    git = subprocess.run(["git", "-C", str(project), "ls-files", "-coz", "--exclude-standard"],
                         capture_output=True)
    if git.returncode == 0:
        found = {Path(os.fsdecode(p)) for p in git.stdout.split(b"\0") if p}
    else:
        found = set(walk(project))
    for inc in includes:
        p = (project / inc).resolve()
        if not p.is_relative_to(project) or not p.exists():
            die(f"--include {inc}: not found inside the project")
        found |= set(walk(p)) if p.is_dir() else {p.relative_to(project)}

    files, secrets = [], []
    for rel in sorted(found):
        if not (project / rel).is_file() or set(rel.parts[:-1]) & SKIP_DIRS:
            continue
        if rel.is_relative_to(out) or any(
                fnmatch.fnmatch(rel.as_posix(), e) or rel.is_relative_to(e.rstrip("/")) for e in excludes):
            continue
        (secrets if is_secret(rel.name) else files).append(rel)
    return files, secrets


def download(session, remote, local):
    r = colab("download", "-s", session, f"content/{remote}", str(local), timeout=900)
    return r.returncode == 0, r.stdout or ""


def get_manifest(session):
    """(manifest or None, True if the session no longer exists)"""
    with tempfile.TemporaryDirectory() as tmp:
        ok, text = download(session, "_manifest.json", Path(tmp) / "m")
        if ok:
            return json.loads((Path(tmp) / "m").read_text()), False
        return None, f"Session '{session}' not found" in text


def fetch_results(session, manifest, dest):
    """Download, verify and unpack the results. True on success."""
    with tempfile.TemporaryDirectory() as tmp:
        whole = Path(tmp) / "out.tar.gz"
        with open(whole, "wb") as w:
            for i, part in enumerate(manifest["parts"], 1):
                say(f"downloading results {i}/{len(manifest['parts'])}")
                for attempt in range(3):
                    f = Path(tmp) / "part"
                    ok, text = download(session, part["name"], f)
                    if ok and hashlib.sha256(f.read_bytes()).hexdigest() == part["sha256"]:
                        break
                    time.sleep(3 * attempt)
                else:
                    say(f"could not download {part['name']}: {text.strip()[-300:]}")
                    return False
                w.write(f.read_bytes())
        if not manifest["parts"]:
            return False
        dest.mkdir(parents=True, exist_ok=True)
        with tarfile.open(whole) as t:
            t.extractall(dest, filter="data")
    return True


def release(session, before_active):
    """Stop the VM and check it is really gone."""
    for attempt in range(3):
        r = colab("stop", "-s", session, timeout=120)
        if r.returncode == 0 or "not found" in (r.stdout or ""):
            break
        time.sleep(5)
    after = usage()
    if after and after[2] <= before_active:
        say("GPU released.")
    else:
        say(f"WARNING: could not confirm '{session}' was released. "
            "Check `gpu.cmd status` and Colab's 'Manage sessions' page now.")
    return after


def prepare(a):
    """Check the arguments `run` and `kaggle` share and list the files to upload."""
    project = Path(a.project).resolve()
    command = a.command[1:] if a.command[:1] == ["--"] else a.command
    if not command:
        die("give the command to run after --, e.g. -- python train.py")
    if not project.is_dir():
        die(f"no such folder: {project}")
    if not 0 < a.hours <= 11:
        die("--hours must be between 0 and 11 (sessions last at most about 12 hours)")
    out = Path(a.out)
    if out.is_absolute() or ".." in out.parts or out == Path("."):
        die("--out must be a folder inside the project, e.g. out")

    req = a.requirements
    if req and not (project / req).is_file():
        die(f"requirements file not found: {req}")
    files, secrets = collect(project, a.include, a.exclude, out)
    if req and Path(req) not in files:
        files.append(Path(req))
    size = sum((project / f).stat().st_size for f in files) / 1e6
    return project, command, out, req, files, secrets, size


def show_upload(project, command, files, secrets, size):
    say(f"project   {project}")
    say(f"command   {' '.join(command)}")
    say(f"upload    {len(files)} files, {size:.1f} MB (before compression)")
    for s in secrets:
        say(f"          left out, looks like a secret: {s}")


def check_upload(a, project, files, size):
    if size > a.max_upload_mb:
        big = sorted(files, key=lambda f: -(project / f).stat().st_size)[:5]
        die(f"upload is over {a.max_upload_mb} MB. Largest: {', '.join(map(str, big))}. "
            "Use --exclude, download the data on the VM, or raise --max-upload-mb.")
    if not files:
        die("nothing to upload")


def session_name(project):
    slug = re.sub(r"[^a-z0-9]+", "-", project.name.lower()).strip("-")[:24].strip("-") or "job"
    return f"{slug}-{dt.datetime.now():%m%d-%H%M%S}"


def make_bundle(path, project, files):
    with tarfile.open(path, "w:gz", compresslevel=3) as t:
        for f in files:
            t.add(project / f, arcname=f.as_posix(), recursive=False)


def outcome(manifest):
    return ("interrupted or failed" if manifest is None else
            "time limit" if manifest["timed_out"] else
            "ok" if manifest["rc"] == 0 else f"exit {manifest['rc']}")


def log_run(start, project, session, gpu, hours, rate, est, before, after, status, command):
    new = not LOG.exists()
    with open(LOG, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["started", "project", "session", "gpu", "hours", "units_per_hour",
                        "units_estimated", "balance_before", "balance_after", "status", "command"])
        w.writerow([dt.datetime.fromtimestamp(start).isoformat(timespec="seconds"), project.name,
                    session, gpu, f"{hours:.3f}", rate, f"{est:.2f}", before, after, status,
                    " ".join(command)])


def cmd_run(a):
    project, command, out, req, files, secrets, size = prepare(a)
    worst_h = a.hours + OVERHEAD_H
    rate = RATES[a.gpu]
    before = usage()

    show_upload(project, command, files, secrets, size)
    say(f"GPU       {a.gpu}, job limit {a.hours:g} h, VM limit {worst_h:g} h")
    say("cost      " + (f"at most about {rate * worst_h:.1f} units" if rate else "rate unknown")
        + f", cap {a.max_units:g}")
    say(f"balance   {before[0]:.1f} units, {before[2]:.0f} session(s) already running" if before
        else "balance   could not be read")

    if rate and rate * worst_h > a.max_units:
        die(f"the worst case exceeds --max-units {a.max_units:g}. Lower --hours or raise the cap.")
    check_upload(a, project, files, size)
    if not a.yes:
        say("Preview only, nothing was started. Add --yes to run it.")
        return 0
    if before is None:
        die("not signed in, or Colab is unreachable. See README.md, 'Sign in'.")
    if a.gpu != "CPU" and before[0] < (rate or 0) * worst_h:
        die(f"balance {before[0]:.1f} does not cover the worst case")

    session = session_name(project)
    dest = project / RESULTS / session
    manifest, saved, keep, live, after = None, False, False, None, None
    start = time.time()

    def interrupted(sig, _):
        raise KeyboardInterrupt
    for s in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(s, interrupted)

    try:
        say(f"starting session {session}")
        gpu = [] if a.gpu == "CPU" else ["--gpu", a.gpu.removesuffix("-80")]
        if a.gpu == "A100-80":
            gpu.append("--high-mem")
        r = colab("new", "-s", session, *gpu)
        if r.returncode:
            die(f"Colab did not start the VM:\n{(r.stdout or '').strip()}", 3)

        secs = int(worst_h * 3600)
        r = colab("exec", "-s", session, "--timeout", "120",
                  stdin=DEADMAN.replace("__SECS__", str(secs)))
        if "DEADMAN_ARMED" in (r.stdout or ""):
            say(f"the VM will release itself after {worst_h:g} h")
        else:
            say("WARNING: the VM's own shut-off timer is not active. Keep this computer awake.")

        if a.gpu != "CPU":
            for _ in range(6):
                u = usage()
                if u and u[1] > before[1]:
                    live = u[1] - before[1]
                    break
                time.sleep(5)
            used = live or rate
            if not used:
                die("could not read this GPU's hourly rate, so the cap cannot be enforced", 3)
            say(f"rate      {used:.2f} units/h" + ("" if live else " (estimate, live rate not reported)"))
            if used * worst_h > a.max_units:
                die(f"at this rate the worst case is {used * worst_h:.1f} units, over the cap", 3)

        with tempfile.TemporaryDirectory() as tmp:
            bundle = Path(tmp) / "in.tar.gz"
            make_bundle(bundle, project, files)
            total = -(-bundle.stat().st_size // PART)
            with open(bundle, "rb") as r_:
                for i in range(total):
                    say(f"uploading {i + 1}/{total}")
                    part = Path(tmp) / "part"
                    part.write_bytes(r_.read(PART))
                    for attempt in range(3):
                        r = colab("upload", "-s", session, str(part), f"content/_in.part{i:05d}", timeout=900)
                        if r.returncode == 0:
                            break
                        time.sleep(3)
                    else:
                        die(f"upload failed: {(r.stdout or '').strip()[-300:]}", 3)

        limit = int(a.hours * 3600)
        cfg = json.dumps({"cmd": command, "requirements": req, "out": out.as_posix(),
                          "limit": limit, "part": PART})
        deadline = time.time() + limit + 600
        colab("exec", "-s", session, "--timeout", "0",
              stdin=DRIVER.replace("__CFG__", repr(cfg)), capture=False, timeout=limit + 600)

        # Normally the manifest is there at once. If the connection dropped, the
        # job is still running on the VM: wait for it.
        manifest, gone = get_manifest(session)
        if not manifest and not gone:
            with tempfile.TemporaryDirectory() as tmp:
                started, _ = download(session, "_started", Path(tmp) / "s")
            if not started:
                die("the job never started on the VM", 3)
            say("connection lost; the job is still on the VM, waiting for it to finish")
            while not manifest and not gone and time.time() < deadline:
                time.sleep(30)
                manifest, gone = get_manifest(session)
        if not manifest:
            die("no results: the VM or its kernel went away", 3)

        saved = fetch_results(session, manifest, dest)
        keep = not saved
    except KeyboardInterrupt:
        say("interrupted")
    finally:
        for s in (signal.SIGTERM, signal.SIGHUP, signal.SIGINT):
            signal.signal(s, signal.SIG_IGN)
        if keep:
            say(f"WARNING: results were NOT downloaded, so the GPU is STILL RUNNING and using units. "
                f"Try: gpu.cmd fetch {session}   then: gpu.cmd stop {session}")
        else:
            after = release(session, before[2])
        hours = (time.time() - start) / 3600
        status = outcome(manifest)
        est = (live or rate or 0) * hours
        log_run(start, project, session, a.gpu, hours, live or rate or "", est, before[0],
                after[0] if after else "", status, command)
        say(f"{status}: {hours * 60:.1f} min, about {est:.2f} units")
    if saved:
        say(f"results in {dest}")
    return manifest["rc"] if manifest and saved else 3


def kaggle(*args, timeout=120):
    try:
        return subprocess.run([KAGGLE, *args], text=True, timeout=timeout, stdin=subprocess.DEVNULL,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    except subprocess.TimeoutExpired:
        return subprocess.CompletedProcess(args, 1, "timed out")


def kaggle_user():
    """The signed-in username, or None."""
    if not Path(KAGGLE).exists():
        return None
    r = kaggle("config", "view")
    m = re.search(r"username: (\S+)", r.stdout or "")
    return m.group(1) if r.returncode == 0 and m and m.group(1) != "None" else None


def need_kaggle_user():
    user = kaggle_user()
    if not user:
        die("not signed in to Kaggle, or it is unreachable. See README.md, 'Kaggle sign in'.")
    return user


def kaggle_state(ref):
    """QUEUED, RUNNING, COMPLETE, ERROR, CANCEL_..., or None if it cannot be read."""
    r = kaggle("kernels", "status", ref)
    m = re.search(r'has status "(?:\w+\.)?(\w+)"', r.stdout or "")
    return m.group(1).upper() if m else None


def kaggle_clean(ref):
    """Delete the private notebook and dataset that one run created."""
    for kind, target in (("kernels", ref), ("datasets", ref + KAGGLE_DATA)):
        r = kaggle(kind, "delete", target, "--yes")
        if r.returncode:
            say(f"WARNING: could not delete the private Kaggle {kind[:-1]} {target}: "
                f"{(r.stdout or '').strip()[-200:]}")


def kaggle_collect(ref, dest):
    """Download and verify a finished run. Returns its manifest, or None."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for attempt in range(3):
            time.sleep(5 * attempt)
            r = kaggle("kernels", "output", ref, "-p", str(tmp), "-o", "--page-size", "200", timeout=3600)
            try:
                manifest = json.loads((tmp / "_manifest.json").read_text())
                good = r.returncode == 0 and manifest["parts"] and all(
                    hashlib.sha256((tmp / p["name"]).read_bytes()).hexdigest() == p["sha256"]
                    for p in manifest["parts"])
            except (OSError, ValueError):
                good = False
            if good:
                break
        else:
            say(f"could not download the results: {(r.stdout or '').strip()[-300:]}")
            for log in tmp.glob("*.log"):
                say(f"end of Kaggle's log:\n{log.read_text(errors='replace')[-1500:]}")
            return None
        whole = tmp / "out.tar.gz"
        with open(whole, "wb") as w:
            for p in manifest["parts"]:
                w.write((tmp / p["name"]).read_bytes())
        dest.mkdir(parents=True, exist_ok=True)
        with tarfile.open(whole) as t:
            t.extractall(dest, filter="data")
    return manifest


def kaggle_script(cfg, root="/tmp/gpu_job", inp="/kaggle/input", outp="/kaggle/working"):
    before = KAGGLE_BEFORE.replace("__ROOT__", repr(root)).replace("__INPUT__", repr(inp))
    return (before + DRIVER.replace("__CFG__", repr(json.dumps(dict(cfg, root=root))))
            + KAGGLE_AFTER.replace("__OUTPUT__", repr(outp)))


def kaggle_start(name, ref, project, files, cfg, vm_secs):
    """Upload the project as a private dataset and start the private notebook."""
    with tempfile.TemporaryDirectory() as tmp:
        data, code = Path(tmp) / "data", Path(tmp) / "code"
        data.mkdir()
        code.mkdir()
        # Not named .tar.gz, so Kaggle does not unpack it.
        make_bundle(data / "bundle.bin", project, files)
        (data / "dataset-metadata.json").write_text(json.dumps(
            {"title": name + KAGGLE_DATA, "id": ref + KAGGLE_DATA, "licenses": [{"name": "other"}]}))
        say("uploading to a private Kaggle dataset")
        r = kaggle("datasets", "create", "-p", str(data), "-q", timeout=3600)
        if r.returncode or "is being created" not in (r.stdout or ""):
            die(f"upload failed: {(r.stdout or '').strip()[-500:]}", 3)
        deadline = time.time() + 900
        while (kaggle("datasets", "status", ref + KAGGLE_DATA).stdout or "").strip().lower() != "ready":
            if time.time() > deadline:
                die("Kaggle did not finish processing the upload", 3)
            time.sleep(5)

        (code / "driver.py").write_text(kaggle_script(cfg))
        (code / "kernel-metadata.json").write_text(json.dumps({
            "id": ref, "title": name, "code_file": "driver.py", "language": "python",
            "kernel_type": "script", "is_private": True, "enable_gpu": False,
            "enable_tpu": False, "enable_internet": True, "dataset_sources": [ref + KAGGLE_DATA]}))
        r = kaggle("kernels", "push", "-p", str(code), "-t", str(vm_secs), timeout=300)
        text = r.stdout or ""
        if r.returncode or "successfully pushed" not in text or "not valid dataset" in text:
            die(f"Kaggle did not start the job: {text.strip()[-500:]}", 3)


def cmd_kaggle(a):
    project, command, out, req, files, secrets, size = prepare(a)
    show_upload(project, command, files, secrets, size)
    vm_h = min(a.hours + OVERHEAD_H, KAGGLE_MAX_H)
    say(f"machine   Kaggle CPU: 4 cores, 30 GB RAM, no GPU. Job limit {a.hours:g} h, session limit {vm_h:g} h")
    say("cost      0 Colab units. The files go to Kaggle as a private dataset, deleted afterwards")
    check_upload(a, project, files, size)
    user = kaggle_user()
    say(f"account   {user or 'not signed in to Kaggle'}")
    if not a.yes:
        say("Preview only, nothing was started. Add --yes to run it.")
        return 0
    if not user:
        need_kaggle_user()

    name = session_name(project)
    ref = f"{user}/{name}"
    dest = project / KAGGLE_RESULTS / name
    limit = int(a.hours * 3600)
    cfg = {"cmd": command, "requirements": req, "out": out.as_posix(), "limit": limit, "part": PART}
    start, manifest, pushed, state = time.time(), None, False, None

    def interrupted(sig, _):
        raise KeyboardInterrupt
    for s in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(s, interrupted)
    try:
        say(f"starting kaggle:{name}")
        kaggle_start(name, ref, project, files, cfg, int(vm_h * 3600))
        pushed = True
        say(f"running at https://www.kaggle.com/code/{ref}")
        # Time in Kaggle's queue comes on top of the session limit.
        deadline = time.time() + vm_h * 3600 + 3600
        shown = None
        while time.time() < deadline:
            state = kaggle_state(ref)
            if state and state != shown:
                say(f"Kaggle says: {state.lower()}")
                shown = state
            if state and (state in ("COMPLETE", "ERROR") or state.startswith("CANCEL")):
                break
            time.sleep(20)
        else:
            say("gave up waiting for Kaggle")
        if state == "COMPLETE":
            manifest = kaggle_collect(ref, dest)
        elif state == "ERROR":
            say(f"Kaggle reported an error. Its log:\n{(kaggle('kernels', 'logs', ref).stdout or '')[-1500:]}")
    except KeyboardInterrupt:
        say("interrupted")
    finally:
        for s in (signal.SIGTERM, signal.SIGHUP, signal.SIGINT):
            signal.signal(s, signal.SIG_IGN)
        if manifest:
            kaggle_clean(ref)
        else:
            say(f"Nothing was deleted on Kaggle. Private copies named {name} may remain there: "
                "https://www.kaggle.com/work")
            if state == "COMPLETE":
                say(f"The job finished. Try again with: gpu.cmd fetch kaggle:{name}")
            elif pushed and state != "ERROR" and not (state or "").startswith("CANCEL"):
                say(f"The job may still be running. Collect it later with: gpu.cmd fetch kaggle:{name}")
                say(f"To cancel it, open https://www.kaggle.com/code/{ref}")
        hours = (time.time() - start) / 3600
        status = outcome(manifest)
        log_run(start, project, f"kaggle:{name}", "KAGGLE-CPU", hours, 0, 0, "", "", status, command)
        say(f"{status}: {hours * 60:.1f} min, no Colab units used")
    if manifest:
        say(f"results in {dest}")
    return manifest["rc"] if manifest else 3


def kaggle_fetch(a):
    name = a.session.removeprefix("kaggle:")
    if not re.fullmatch(r"[a-z0-9-]+-\d{4}-\d{6}", name):
        die("that is not a run started by this helper")
    ref = f"{need_kaggle_user()}/{name}"
    state = kaggle_state(ref)
    if state != "COMPLETE":
        die(f"no finished results there (Kaggle says: {(state or 'cannot be read').lower()})")
    dest = Path(a.project).resolve() / KAGGLE_RESULTS / name
    manifest = kaggle_collect(ref, dest)
    if not manifest:
        die("download failed, nothing was deleted on Kaggle")
    kaggle_clean(ref)
    say(f"{outcome(manifest)}: results in {dest}")
    return 0


def cmd_fetch(a):
    if a.session.startswith("kaggle:"):
        return kaggle_fetch(a)
    manifest, gone = get_manifest(a.session)
    if not manifest:
        die("that session no longer exists" if gone else "no finished results there yet")
    dest = Path(a.project).resolve() / RESULTS / a.session
    if not fetch_results(a.session, manifest, dest):
        die("download failed, the session was left running")
    say(f"results in {dest}")
    say(f"the session is still using units. Stop it with: gpu.cmd stop {a.session}")
    return 0


def cmd_stop(a):
    if a.session.startswith("kaggle:"):
        die("Kaggle's CLI cannot stop a run. Open the notebook on https://www.kaggle.com/work and cancel it there.")
    r = colab("stop", "-s", a.session, timeout=120)
    print((r.stdout or "").strip())
    return r.returncode or cmd_status(a)


def cmd_status(_):
    u = usage()
    if u is None:  # `colab sessions` can say "none" when sign-in fails, so do not trust it here
        die("not signed in, or Colab is unreachable. See README.md, 'Sign in'.")
    say(f"balance {u[0]:.2f} units, using {u[1]:.2f}/h, {u[2]:.0f} active session(s)")
    if u[2]:
        print((colab("sessions", timeout=90).stdout or "").strip())
    say(f"Kaggle: {'signed in' if kaggle_user() else 'not signed in'}")
    return 0


def add_shared(r):
    r.add_argument("--project", default=".", help="project folder (default: current)")
    r.add_argument("--out", default="out", help="folder the job writes results to (default: out)")
    r.add_argument("--requirements", help="requirements file to install on the remote machine")
    r.add_argument("--include", action="append", default=[], help="also upload this git-ignored path")
    r.add_argument("--exclude", action="append", default=[], help="do not upload this path or pattern")
    r.add_argument("--max-upload-mb", type=float, default=200)
    r.add_argument("--yes", action="store_true", help="actually start the run")
    r.add_argument("command", nargs=argparse.REMAINDER, help="-- command to run")


def main():
    p = argparse.ArgumentParser(prog="gpu", description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="action", required=True)
    r = sub.add_parser("run", help="run a command on a Colab GPU")
    r.add_argument("--gpu", required=True, type=str.upper, choices=list(RATES))
    r.add_argument("--hours", required=True, type=float, help="kill the job after this long")
    r.add_argument("--max-units", required=True, type=float, help="refuse if the worst case exceeds this")
    add_shared(r)
    r.set_defaults(fn=cmd_run)
    k = sub.add_parser("kaggle", help="run a command on a free Kaggle CPU machine (30 GB RAM)")
    k.add_argument("--hours", required=True, type=float, help="kill the job after this long")
    add_shared(k)
    k.set_defaults(fn=cmd_kaggle)
    f = sub.add_parser("fetch", help="download results from a Colab session that is still up, or a kaggle:NAME run")
    f.add_argument("session")
    f.add_argument("--project", default=".")
    f.set_defaults(fn=cmd_fetch)
    s = sub.add_parser("stop", help="stop a session")
    s.add_argument("session")
    s.set_defaults(fn=cmd_stop)
    sub.add_parser("status", help="balance and running sessions").set_defaults(fn=cmd_status)
    a = p.parse_args()
    on_kaggle = a.action == "kaggle" or getattr(a, "session", "").startswith("kaggle:")
    if not on_kaggle and not Path(COLAB).exists():
        die(f"Colab CLI not found at {COLAB}")
    sys.exit(a.fn(a))


if __name__ == "__main__":
    main()
