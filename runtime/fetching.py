"""Getting a model onto the runtime when a node uses one the runtime has no copy of.

ComfyUI lists the models of the runtime, of Drive's models folder (through the read-only view)
and of the ledger. When a node uses one with no copy on the runtime, the model helper (helper.py,
as root) fetches it there, trying in turn:
    model_source "drive": the Drive API in parallel ranges, a parallel copy from the Drive mount, the ledger's URL
    model_source "url":   the ledger's URL, then the two ways from Drive
If none works, a model on Drive is read from the view as it is.

Also here: copying to Drive the models that appeared on the runtime, and the Drive API token
the notebook's process hands to the helper.
"""

import calendar
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import threading
import time
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlencode
import urllib.request

from . import app_tree, drive, filesystem, ledger, paths
from .messages import t

CHUNK = 64 * 1024 * 1024
WORKERS = 8
SPARE = 1024 ** 3  # Free space left on the runtime's disk after a fetch.
DRIVE_SCOPE = "https://www.googleapis.com/auth/drive.readonly"
DRIVE_TOKEN_SECONDS = 40 * 60  # How often the notebook's process hands over a fresh Drive API token.


class Report:
    """How a fetch or a copy is going, for the notices at the bottom right of ComfyUI's page."""

    def __init__(self, notify, name):
        self.notify, self.name = notify or (lambda data: None), name
        self.lock = threading.Lock()
        self.source, self.done, self.total = "", 0, 0
        self.started = self.last = time.monotonic()

    def send(self, state, message="", force=False):
        now = time.monotonic()
        if not force and now - self.last < 0.5:
            return
        self.last = now
        speed = self.done / max(now - self.started, 0.001)
        self.notify({"state": state, "name": self.name, "source": self.source, "received": self.done,
                     "total": self.total, "speed": speed, "message": message})

    def start(self, source, total):
        with self.lock:
            self.source, self.done, self.total = source, 0, total
            self.started = time.monotonic()
        self.send("running", force=True)

    def advance(self, amount):
        with self.lock:
            self.done += amount
        self.send("running")


class Stopped(Exception):
    """ComfyUI interrupted the run, so the fetch was given up."""


def parallel_fill(fd, total, read_range, report, interrupted, workers):
    """Write total bytes to the open file fd in CHUNK pieces, workers at a time.
    read_range(start, end) yields the bytes of that range in order."""
    from concurrent.futures import ThreadPoolExecutor, FIRST_EXCEPTION, wait
    stop = threading.Event()
    if total:
        os.ftruncate(fd, total)

    def one(start):
        end = min(start + CHUNK, total)
        position = start
        for block in read_range(start, end):
            if stop.is_set():
                raise Stopped()
            if position + len(block) > end:
                raise ledger.Failure(t("fetch.size_mismatch"))
            os.pwrite(fd, block, position)
            position += len(block)
            report.advance(len(block))
        if position != end:
            raise ledger.Failure(t("fetch.size_mismatch"))

    with ThreadPoolExecutor(workers) as pool:
        pending = {pool.submit(one, start) for start in range(0, total, CHUNK)}
        while pending:
            finished, pending = wait(pending, timeout=0.5, return_when=FIRST_EXCEPTION)
            for future in finished:
                if future.exception():
                    stop.set()
                    for other in pending:
                        other.cancel()
                    raise future.exception()
            if interrupted():
                stop.set()
                for other in pending:
                    other.cancel()
                raise Stopped()


def valid_token(token):
    return isinstance(token, str) and bool(re.fullmatch(r"[A-Za-z0-9._~+/=-]{20,4096}", token))


class DriveApi:
    """Reads Drive files through the Drive API with the token the notebook's process left in token_file.
    Without one it tries the Google credentials of this machine, and after a failure not for a while."""

    BASE = "https://www.googleapis.com/drive/v3/files"

    def __init__(self, mydrive, token_file=None, system_python=None):
        self.mydrive = Path(mydrive) if mydrive else None
        self.token_file = Path(token_file) if token_file else None
        self.system_python = system_python
        self.token, self.expires, self.failed_until = "", 0.0, 0.0
        self.rejected = ""  # A token left in token_file that Google refused.
        self.ids = {}
        self.lock = threading.Lock()

    def sent_token(self, now):
        if not self.token_file:
            return ""
        try:
            data = json.loads(self.token_file.read_text())
            token, expiry = data["token"], float(data["expiry"])
        except (OSError, ValueError, KeyError, TypeError):
            return ""
        if expiry < now + 60 or token == self.rejected or not valid_token(token):
            return ""
        return token

    def access_token(self):
        with self.lock:
            now = time.time()
            sent = self.sent_token(now)
            if sent:
                return sent
            if self.token and now < self.expires - 300:
                return self.token
            if now < self.failed_until:
                raise ledger.Failure(t("fetch.no_drive_token"))
            attempts = []
            if self.system_python:
                attempts.append([self.system_python, "-c", TOKEN_SCRIPT])
            gcloud = shutil.which("gcloud") or next(
                (p for p in ("/tools/google-cloud-sdk/bin/gcloud",) if os.access(p, os.X_OK)), "")
            if gcloud:
                attempts.append([gcloud, "auth", "print-access-token"])
            for command in attempts:
                try:
                    out = subprocess.run(command, capture_output=True, text=True, timeout=60).stdout.strip()
                except (OSError, subprocess.TimeoutExpired):
                    continue
                if not out:
                    continue
                try:
                    data = json.loads(out.splitlines()[-1])
                    token, expiry = data["token"], float(data.get("expiry") or 0)
                except (ValueError, KeyError, TypeError):
                    token, expiry = out.splitlines()[-1], 0
                if valid_token(token):
                    self.token = token
                    self.expires = expiry if expiry > now else now + 1800
                    return token
            self.failed_until = now + 600
            raise ledger.Failure(t("fetch.no_drive_token"))

    def give_up(self, token):
        with self.lock:
            if token == self.sent_token(time.time()):
                self.rejected = token  # The next token the notebook leaves is tried again.
            else:
                self.token, self.failed_until = "", time.time() + 600

    def call(self, url, headers=None, timeout=60):
        request = urllib.request.Request(url, headers={"User-Agent": "ComfyUI-Colab-Fetcher/1", **(headers or {})})
        token = self.access_token()
        request.add_unredirected_header("Authorization", "Bearer " + token)  # Not taken along a redirect.
        try:
            return OPENER.open(request, timeout=timeout)
        except HTTPError as error:
            if error.code == 401:
                self.give_up(token)
            raise

    def lookup(self, path):
        """The Drive file id and size of a path in the mounted Drive."""
        if not self.mydrive:
            raise ledger.Failure(t("fetch.drive_not_found"))
        relative = Path(path).relative_to(self.mydrive)
        parent = "root"
        found = None
        for depth, part in enumerate(relative.parts):
            key = (parent, part)
            last = depth == len(relative.parts) - 1
            if key in self.ids and not last:
                parent = self.ids[key]
                continue
            name = part.replace("\\", "\\\\").replace("'", "\\'")
            query = urlencode({"q": f"name = '{name}' and '{parent}' in parents and trashed = false",
                               "fields": "files(id,size,mimeType)", "pageSize": "10"})
            with self.call(self.BASE + "?" + query) as response:
                files = json.loads(response.read()).get("files") or []
            wanted = [f for f in files if (f.get("mimeType") == "application/vnd.google-apps.folder") != last]
            if not wanted:
                raise ledger.Failure(t("fetch.drive_not_found"))
            found = wanted[0]
            parent = self.ids[key] = found["id"]
        return found["id"], int(found.get("size") or 0)

    def read_range(self, file_id):
        url = f"{self.BASE}/{quote(file_id)}?alt=media"

        def read(start, end):
            with self.call(url, {"Range": f"bytes={start}-{end - 1}"}, timeout=120) as response:
                if response.status != 206 and not (start == 0 and response.status == 200):
                    raise ledger.Failure(t("fetch.range"))
                while True:
                    block = response.read(4 * 1024 * 1024)
                    if not block:
                        return
                    yield block
        return read


# The Google credentials of this machine, for when the notebook left no token.
TOKEN_SCRIPT = ("import json, google.auth\nfrom google.auth.transport.requests import Request\n"
                f"c, _ = google.auth.default(scopes=[{DRIVE_SCOPE!r}])\n"
                "c.refresh(Request())\n"
                "print(json.dumps({'token': c.token, 'expiry': c.expiry.timestamp() if c.expiry else 0}))\n")


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


# No proxy settings or .netrc from the environment; redirects are followed by hand where needed.
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect())


class Fetcher:
    """Brings models the runtime has no copy of onto it. Root's: the model helper uses it."""

    def __init__(self, config, notify=None, owner=None):
        self.runtime = paths.BASE / "models"
        self.tree = ledger.AppTree(self.runtime, owner)
        self.drive = drive.drive_root(config) / "models"
        self.ledger = ledger.for_config(config)
        self.mode = config.get("model_source", "drive")
        self.notify = notify
        self.use_api = bool(config.get("drive_api"))
        self.api = DriveApi(paths.DRIVE_MOUNT / "MyDrive", paths.PRIVATE / "drive-token.json",
                            sys.executable if self.use_api else None)

    def drive_file(self, key):
        """The model of key on Drive, or None."""
        if not ledger.valid_key(key):
            return None
        path = self.drive / key
        return path if path.is_file() else None

    def ensure_local(self, key, interrupted=lambda: False):
        """Have the model of key on the runtime and return its path there, or None to read it from Drive.
        Failure when it is not on Drive and cannot be had from anywhere."""
        drive_path = self.drive_file(key)
        target = self.runtime / key
        if self.tree.is_file(key):
            return target
        entry = self.ledger.entries().get(key)
        report = Report(self.notify, key)
        drive_size = drive_path.stat().st_size if drive_path else 0
        size = drive_size or int((entry or {}).get("size") or 0)
        parts, _ = ledger.AppTree.split(key)
        free = self.tree.free(parts)
        if size and size + SPARE > free:
            reason = t("fetch.no_space", need=ledger.size_text(size), free=ledger.size_text(free))
            return self._give_up(report, key, reason, drive_path)
        lock = paths.PRIVATE / "fetch" / (hashlib.sha1(key.encode()).hexdigest()[:16] + ".lock")
        with ledger.locked(lock):
            if self.tree.is_file(key):  # Fetched by another call while this one waited.
                return target
            # The ledger's URL is used for a model also on Drive only when the sizes agree.
            url_ok = bool(entry and entry.get("url")) and (not drive_path or int(entry.get("size") or 0) == drive_size)
            drive_sources = (["drive_api"] if self.use_api else []) + ["drive_copy"] if drive_path else []
            url_sources = ["url"] if url_ok else []
            sources = url_sources + drive_sources if self.mode == "url" else drive_sources + url_sources
            reason = t("fetch.no_source")
            for source in sources:
                new = self.tree.create(key)
                try:
                    getattr(self, "_from_" + source)(entry, drive_path, new.fd, report, interrupted)
                    try:
                        new.commit()
                    except FileExistsError:
                        if not self.tree.is_file(key):
                            raise ledger.Failure(t("ledger.unsafe_place", place=key)) from None
                    report.send("done", force=True)
                    return target
                except Stopped:
                    report.send("cancelled", force=True)
                    raise
                except (ledger.Failure, OSError, HTTPError, URLError, ValueError) as error:
                    reason = str(error) or type(error).__name__
                    print(f"fetch {key}: {source}: {reason}", flush=True)
                finally:
                    new.discard()
            return self._give_up(report, key, reason, drive_path)

    def _give_up(self, report, key, reason, drive_path):
        if drive_path:
            report.send("fallback", t("fetch.direct", reason=reason), force=True)
            return None
        message = t("fetch.all_failed", name=key, reason=reason)
        report.send("failed", message, force=True)
        raise ledger.Failure(message)

    def _from_url(self, entry, drive_path, fd, report, interrupted):
        from . import downloads
        url = entry["url"]
        tokens = downloads.saved_tokens()
        response = downloads.open_download(url, tokens.get(downloads.model_token_name(url), ""))
        expected = int(entry.get("size") or 0)
        digest = hashlib.sha256()
        written = 0
        with response:
            length = response.headers.get("Content-Length", "")
            report.start("url", int(length) if length.isdigit() else expected)
            for block in iter(lambda: response.read(4 * 1024 * 1024), b""):
                if interrupted():
                    raise Stopped()
                ledger.write_all(fd, block)
                written += len(block)
                digest.update(block)
                report.advance(len(block))
        if expected and written != expected:
            raise ledger.Failure(t("fetch.size_mismatch"))
        if entry.get("sha256") and digest.hexdigest() != entry["sha256"]:
            raise ledger.Failure(t("fetch.hash_mismatch"))

    def _from_drive_api(self, entry, drive_path, fd, report, interrupted):
        file_id, size = self.api.lookup(drive_path)
        if size != drive_path.stat().st_size:
            raise ledger.Failure(t("fetch.size_mismatch"))
        report.start("drive_api", size)
        parallel_fill(fd, size, self.api.read_range(file_id), report, interrupted, WORKERS)

    def _from_drive_copy(self, entry, drive_path, fd, report, interrupted):
        size = drive_path.stat().st_size
        report.start("drive_copy", size)
        source = os.open(drive_path, os.O_RDONLY)
        try:
            def read(start, end):
                position = start
                while position < end:
                    block = os.pread(source, min(8 * 1024 * 1024, end - position), position)
                    if not block:
                        return
                    position += len(block)
                    yield block
            parallel_fill(fd, size, read, report, interrupted, 4)
        finally:
            os.close(source)


class _Counted:
    """A file that tells report how much has been written to it."""

    def __init__(self, file, report):
        self.file, self.report = file, report

    def write(self, data):
        self.file.write(data)
        self.report.advance(len(data))
        return len(data)

    def flush(self):
        self.file.flush()


def copy_to_drive(config, key, size, report=None):
    """Copy a model of the runtime to the same place in Drive's models folder, reading it as the
    application user and no more than size bytes. False if Drive has that name already."""
    destination = drive.drive_root(config) / "models"
    target = filesystem.contained_path(destination, key)
    if target.exists():
        return False
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(".comfy-" + os.urandom(8).hex() + ".part")
    try:
        if report:
            report.start("to_drive", size)
        with temporary.open("wb") as file:
            app_tree.app_action("get", "models/" + key, stdout=_Counted(file, report) if report else file, limit=size)
        if target.exists():
            return False
        os.replace(temporary, target)
        return True
    finally:
        temporary.unlink(missing_ok=True)


def new_runtime_models(config, settled):
    """Models on the runtime that Drive does not have and that are to go there: neither in the
    ledger nor kept on the runtime, and unchanged since settled() said so. [(key, size)]"""
    destination = drive.drive_root(config) / "models"
    known = set(ledger.for_config(config).all()) | ledger.kept_on_runtime()
    found = []
    for file in filesystem.regular_files(paths.BASE / "models"):
        key = file.relative_to(paths.BASE / "models").as_posix()
        if key in known:
            continue
        try:
            if filesystem.contained_path(destination, key).exists():
                continue
        except ValueError:
            continue
        st = file.stat()
        if settled(key, st):
            found.append((key, st.st_size))
    return found


def hand_over_drive_token(credentials=None):
    """Leave a fresh Drive API token where the model helper reads it. In the notebook's process:
    the credentials are those google.colab.auth gave this kernel. False if there are none."""
    try:
        if credentials is None:
            import google.auth
            credentials, _ = google.auth.default(scopes=[DRIVE_SCOPE])
        from google.auth.transport.requests import Request
        credentials.refresh(Request())
    except Exception:
        return False
    token = credentials.token
    # google-auth keeps the expiry as a naive time in UTC.
    expiry = calendar.timegm(credentials.expiry.utctimetuple()) if credentials.expiry else time.time() + 1800
    if not valid_token(token):
        return False
    filesystem.private_write(paths.PRIVATE / "drive-token.json", json.dumps({"token": token, "expiry": expiry}))
    return True
