"""The model helper: root's process for the work on models that ComfyUI and the proxy ask for.

ComfyUI runs as the application user, who can neither write to Drive nor read the download
tokens, so that work happens here. Requests come over a Unix socket as one line of JSON; the
answers go back as lines of JSON, the last one holding "end". Who asks is checked by its uid:
    the application user (ComfyUI)  fetch: bring a model onto the runtime (fetching.py)
    root (the proxy)                download, folders, ledger, ledger-remove, notices
The helper also copies to Drive the models that appear on the runtime (Manager's downloads,
say), keeps ComfyUI's copy of the ledger current, and keeps the notices the page shows at its
bottom right. A request ends when the one who sent it closes the connection.
"""

import json
import os
import socket
import socketserver
import struct
import threading
import time

from . import downloads, drive, fetching, ledger, paths
from .messages import t

REQUEST_LIMIT = 64 * 1024
NOTICES_KEPT = 200
BACKUP_SECONDS = 30
SETTLED_SECONDS = 60


def socket_path():
    return paths.SHARED / "helper.sock"


class Gone(Exception):
    """The one who asked closed the connection."""


class Notices:
    """The latest notices about fetches and copies, numbered, for the page to ask for those after one it has."""

    def __init__(self):
        self.lock = threading.Lock()
        self.kept = []
        self.number = 0

    def __call__(self, data):
        with self.lock:
            self.number += 1
            self.kept = (self.kept + [{"id": self.number, **data}])[-NOTICES_KEPT:]

    def after(self, number):
        with self.lock:
            return {"last": self.number, "notices": [n for n in self.kept if n["id"] > number]}


class Helper:
    def __init__(self, config):
        self.config = config
        self.notices = Notices()
        self.fetcher = fetching.Fetcher(config, notify=self.notices, owner=ledger.app_owner())
        self.ledger = ledger.for_config(config)
        self.download_lock = threading.Lock()
        owner = ledger.app_owner()
        self.app_uid = owner[0] if owner else None

    # ---- requests ----

    def operations(self, uid):
        if uid == os.geteuid():
            return {"download": self.download, "folders": self.folders, "ledger": self.ledger_listing,
                    "ledger-remove": self.ledger_remove, "notices": self.notices_after, "fetch": self.fetch}
        if uid == self.app_uid:
            return {"fetch": self.fetch}
        return {}

    def fetch(self, request, send, closed):
        key = request.get("key")
        if not ledger.valid_key(key):
            raise ValueError("key")
        try:
            found = self.fetcher.ensure_local(key, interrupted=closed.is_set)
        except fetching.Stopped:
            send({"event": "end", "result": "cancelled"})
            return
        except ledger.Failure as failure:
            send({"event": "end", "result": "failed", "message": str(failure)})
            return
        send({"event": "end", "result": "ok" if found else "fallback"})

    def download(self, request, send, closed):
        where = request.get("where")
        values = {name: request.get(name, "") for name in ("url", "folder", "filename")}
        if where not in downloads.WHERE or not all(isinstance(v, str) and len(v) < 4096 for v in values.values()):
            raise ValueError("request")

        def sink(data):
            if closed.is_set():
                raise Gone()
            send({"event": "progress", "data": data})

        if not self.download_lock.acquire(blocking=False):
            send({"event": "end", "state": "failed", "message": t("helper.busy"), "busy": True})
            return
        progress = downloads.Progress(sink)
        try:
            try:
                key, message = downloads.download(self.config, values["url"], values["folder"], values["filename"],
                                                  where, downloads.saved_tokens(), progress, copy_now=False)
            except Gone:
                return
            except (ValueError, RuntimeError, OSError, ledger.Failure) as failure:
                self.finish(send, progress, "failed", str(failure))
                return
            self.finish(send, progress, "done", message + " " + t("helper.reload"))
        finally:
            self.download_lock.release()
        if where == "drive":
            threading.Thread(target=self.copy, args=(key,), name="drive-copy", daemon=True).start()

    @staticmethod
    def finish(send, progress, state, message):
        try:
            progress.send(state, message, force=True)
        except Gone:
            return
        send({"event": "end", "state": state, "message": message, "path": progress.saved})

    def folders(self, request, send, closed):
        send({"event": "end", "folders": downloads.model_folders(self.config), "drive": True})

    def ledger_listing(self, request, send, closed):
        entries = self.ledger.entries()
        send({"event": "end", "models": [{"key": key, "page": entry.get("page", ""), "size": entry.get("size", 0)}
                                         for key, entry in sorted(entries.items())]})

    def ledger_remove(self, request, send, closed):
        key = request.get("key")
        if not isinstance(key, str) or key not in self.ledger.entries():
            send({"event": "end", "result": "missing"})
            return
        self.ledger.remove(key)
        send({"event": "end", "result": "ok"})

    def notices_after(self, request, send, closed):
        number = request.get("after", 0)
        send({"event": "end", **self.notices.after(number if isinstance(number, int) else 0)})

    # ---- in the background ----

    def report(self, key):
        return fetching.Report(self.notices, key)

    def copy(self, key):
        """Copy a model just downloaded for Drive, and say how it went at the bottom right of the page."""
        try:
            size = self.fetcher.tree.stat(key).st_size
            with ledger.locked(paths.PRIVATE / "model-backup.lock"):
                copied = fetching.copy_to_drive(self.config, key, size, self.report(key))
        except Exception as failure:
            print(f"Drive copy {key}: {type(failure).__name__}: {failure}", flush=True)
            self.notices({"state": "backup_failed", "name": key, "message": t("helper.backup_failed", name=key)})
            return
        if copied:
            self.notices({"state": "backed_up", "name": key, "message": t("helper.backed_up", name=key)})
        else:
            self.notices({"state": "backup_failed", "name": key, "message": t("helper.drive_exists", name=key)})

    def background(self):
        """Keep ComfyUI's copy of the ledger current, and copy to Drive what appeared on the runtime once it is fully written."""
        seen = {}
        published = None

        def settled(key, st):
            # Written in full: the same size and time twice in a row, and not changed for a minute.
            now = (st.st_size, st.st_mtime)
            if seen.get(key) != now or time.time() - st.st_mtime < SETTLED_SECONDS:
                seen[key] = now
                return False
            return True

        while True:
            try:
                current = self.ledger.path.stat().st_mtime if self.ledger.path.exists() else None
                if current != published or not self.ledger.mirror.exists():
                    self.ledger.publish()
                    published = current
            except Exception as failure:
                print(f"ledger: {type(failure).__name__}: {failure}", flush=True)
            try:
                for key in drive.save_new_cache_models(self.config, settled=settled, report=self.report):
                    self.notices({"state": "backed_up", "name": key, "message": t("helper.backed_up", name=key)})
            except Exception as failure:
                print(f"Drive copy: {type(failure).__name__}: {failure}", flush=True)
            time.sleep(BACKUP_SECONDS)


def serve(config):
    """Run the model helper until stopped."""
    helper = Helper(config)

    class Handler(socketserver.StreamRequestHandler):
        def handle(self):
            uid = struct.unpack("3i", self.request.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, struct.calcsize("3i")))[1]
            operations = helper.operations(uid)
            try:
                request = json.loads(self.rfile.readline(REQUEST_LIMIT))
                operation = operations[request["op"]]
            except (ValueError, KeyError, TypeError):
                return
            lock = threading.Lock()
            closed = threading.Event()

            def send(data):
                if closed.is_set():
                    raise Gone()
                try:
                    with lock:
                        self.wfile.write((json.dumps(data, ensure_ascii=False) + "\n").encode())
                        self.wfile.flush()
                except OSError:
                    closed.set()
                    raise Gone() from None

            def watch():
                # Nothing more comes after the request: anything read means the other end closed.
                try:
                    self.request.recv(1)
                except OSError:
                    pass
                closed.set()

            threading.Thread(target=watch, daemon=True).start()
            try:
                operation(request, send, closed)
            except Gone:
                pass
            except Exception as failure:
                print(f"{request.get('op')}: {type(failure).__name__}: {failure}", flush=True)
                try:
                    send({"event": "end", "result": "error", "state": "failed", "message": str(failure)})
                except Gone:
                    pass

    class Server(socketserver.ThreadingUnixStreamServer):
        daemon_threads = True

    place = socket_path()
    place.unlink(missing_ok=True)
    server = Server(str(place), Handler)
    os.chmod(place, 0o666)  # Anyone may connect; who it is decides what it may ask.
    threading.Thread(target=helper.background, name="background", daemon=True).start()
    print(f"listening on {place}", flush=True)
    server.serve_forever()


def connect_socket():
    """A socket for the helper's. An OSError where the system has no Unix sockets, as when nothing listens."""
    if not hasattr(socket, "AF_UNIX"):
        raise OSError("no Unix sockets here")
    return socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)


def ask(request, timeout=30):
    """Send the helper a request as root and yield the answers until the last. For the proxy."""
    connection = connect_socket()
    connection.settimeout(timeout)
    try:
        connection.connect(str(socket_path()))
        connection.sendall((json.dumps(request) + "\n").encode())
        buffer = b""
        while True:
            chunk = connection.recv(65536)
            if not chunk:
                return
            buffer += chunk
            while b"\n" in buffer:
                line, buffer = buffer.split(b"\n", 1)
                answer = json.loads(line)
                yield answer
                if answer.get("event") == "end":
                    return
    finally:
        connection.close()


class Call:
    """A request to the helper that runs on: read its answers with events(), stop it with close()."""

    def __init__(self, request):
        self.connection = connect_socket()
        self.connection.settimeout(10)
        try:
            self.connection.connect(str(socket_path()))
            self.connection.sendall((json.dumps(request) + "\n").encode())
        except OSError:
            self.connection.close()
            raise
        self.connection.settimeout(None)

    def events(self):
        buffer = b""
        try:
            while True:
                try:
                    chunk = self.connection.recv(65536)
                except OSError:
                    return
                if not chunk:
                    return
                buffer += chunk
                while b"\n" in buffer:
                    line, buffer = buffer.split(b"\n", 1)
                    answer = json.loads(line)
                    yield answer
                    if answer.get("event") == "end":
                        return
        finally:
            self.close()

    def close(self):
        try:
            self.connection.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        self.connection.close()


def first_answer(request, timeout=30):
    """The helper's last answer to a request that ends at once. None if it gave none."""
    last = None
    for answer in ask(request, timeout):
        last = answer
    return last if last and last.get("event") == "end" else None
