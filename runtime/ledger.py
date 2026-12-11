"""The model ledger, and writing into the runtime's models folder without following links.

The ledger records where a model downloaded here was saved and where it came from. It lives in
the Drive folder (model-sources.json), so a model recorded there is listed by ComfyUI on every
new runtime and fetched again when a node uses it. Its format is shared with the command line
version of this tool.
"""

import contextlib
import json
import os
from pathlib import Path
import secrets
import stat
import time

from . import drive, paths
from .messages import t

VERSION = 1


class Failure(Exception):
    """A failure with a reason to show."""


def size_text(n):
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} TB"


def valid_key(key):
    """A ledger key is a path inside models: folder/file name, no hidden or escaping parts."""
    if not isinstance(key, str) or "\\" in key or "\x00" in key or ":" in key:
        return False
    parts = key.split("/")
    return len(parts) >= 2 and all(p and p not in {".", ".."} and not p.startswith(".") for p in parts)


def read_ledger(path):
    """The models of a ledger, removed ones included: {key: entry}. Empty if it cannot be read."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return {}
    models = data.get("models") if isinstance(data, dict) else None
    if not isinstance(models, dict):
        return {}
    return {k: v for k, v in models.items() if valid_key(k) and isinstance(v, dict)}


def write_ledger(path, models, mode=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name("." + path.name + "." + secrets.token_hex(4) + ".tmp")
    try:
        temporary.write_text(json.dumps({"version": VERSION, "models": models}, ensure_ascii=False, indent=1,
                                        sort_keys=True), encoding="utf-8")
        if mode is not None:
            temporary.chmod(mode)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def merge_models(base, other):
    """Two ledgers as one: of the same key, the entry changed last. A removal is an entry too."""
    merged = dict(base)
    for key, entry in other.items():
        mine = merged.get(key)
        if mine is None or float(entry.get("updated", 0)) > float(mine.get("updated", 0)):
            merged[key] = entry
    return merged


@contextlib.contextmanager
def locked(lock_path):
    """Exclusive while held, across processes. The lock stays on the runtime's disk even for a ledger on Drive."""
    if not lock_path:
        yield
        return
    Path(lock_path).parent.mkdir(parents=True, exist_ok=True)
    with open(lock_path, "w") as lock:
        try:
            import fcntl
        except ImportError:  # Not Linux: the tests on other systems run one process at a time.
            yield
            return
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


class Ledger:
    """The ledger at path. With mirror, every change also rewrites a copy the application user can read."""

    def __init__(self, path, lock_path=None, mirror=None):
        self.path = Path(path) if path else None
        self.lock_path = lock_path
        self.mirror = Path(mirror) if mirror else None
        self._cache = (0.0, None, {})  # When read, the file's time then, and what it held.

    def all(self):
        """Every entry, removed ones included. ComfyUI lists models often: read again after 2 seconds at most."""
        if not self.path:
            return {}
        read_at, mtime, models = self._cache
        now = time.monotonic()
        if now - read_at < 2:
            return models
        try:
            current = self.path.stat().st_mtime
        except OSError:
            current = None
        if current != mtime or current is None:
            models = read_ledger(self.path) if current is not None else {}
        self._cache = (now, current, models)
        return models

    def entries(self):
        return {k: v for k, v in self.all().items() if not v.get("removed")}

    def change(self, update):
        if not self.path:
            return
        with locked(self.lock_path):
            models = read_ledger(self.path)
            update(models)
            write_ledger(self.path, models)
            if self.mirror:
                write_ledger(self.mirror, models, mode=0o644)
        self._cache = (0.0, None, {})

    def publish(self):
        """Rewrite the copy the application user reads from the ledger itself."""
        if self.path and self.mirror:
            with locked(self.lock_path):
                write_ledger(self.mirror, read_ledger(self.path), mode=0o644)

    def record(self, key, url, page, sha256, size):
        def update(models):
            models[key] = {"url": url, "page": page, "sha256": sha256, "size": size, "updated": time.time()}
        self.change(update)

    def remove(self, key):
        def update(models):
            entry = dict(models.get(key) or {})
            entry.update(removed=True, updated=time.time())
            models[key] = entry
        self.change(update)


def for_config(config):
    """The ledger of the Drive folder setup chose, with its copy for ComfyUI."""
    return Ledger(drive.drive_root(config) / paths.LEDGER_NAME, paths.PRIVATE / "ledger.lock",
                  paths.SHARED / paths.LEDGER_NAME)


def app_owner():
    """(uid, gid) of the application user, who is given what root creates in its tree. None without one."""
    from . import commands
    if not commands.drops_privileges():
        return None
    import pwd
    account = pwd.getpwnam(commands.APP_USER)
    return account.pw_uid, account.pw_gid


class NewFile:
    """A file AppTree.create is writing. commit gives it its name."""

    def __init__(self, dirfd, temporary, name, fd, folder=None):
        self.dirfd, self.temporary, self.name, self.fd, self.folder = dirfd, temporary, name, fd, folder

    def commit(self):
        """FileExistsError if the name is taken: nothing is replaced."""
        os.fsync(self.fd)
        if self.dirfd is None:  # Without directory descriptors: tests on other systems.
            os.link(self.folder / self.temporary, self.folder / self.name)
        else:
            os.link(self.temporary, self.name, src_dir_fd=self.dirfd, dst_dir_fd=self.dirfd, follow_symlinks=False)
        self.discard()

    def discard(self):
        if self.fd is not None:
            os.close(self.fd)
            self.fd = None
        if self.dirfd is not None:
            try:
                os.unlink(self.temporary, dir_fd=self.dirfd)
            except FileNotFoundError:
                pass
            os.close(self.dirfd)
            self.dirfd = None
        elif self.folder is not None:
            (self.folder / self.temporary).unlink(missing_ok=True)
            self.folder = None


class AppTree:
    """Creates files in the runtime's models folder as root, never following a link.

    The folder is the application user's, who may have replaced a folder inside it with a link.
    Each folder is opened in turn with O_NOFOLLOW and everything happens inside the one opened;
    what root creates is handed to owner. Root never reads the application user's files here:
    that goes through app_tree.app_action."""

    SECURE = hasattr(os, "O_NOFOLLOW") and hasattr(os, "O_DIRECTORY") and os.open in os.supports_dir_fd

    def __init__(self, root, owner=None):
        self.root = Path(root)
        self.owner = owner

    @staticmethod
    def split(key):
        if not valid_key(key):
            raise Failure(t("ledger.unsafe_place", place=key))
        parts = key.split("/")
        return parts[:-1], parts[-1]

    def folder(self, parts, create=False):
        """A descriptor of the folder parts lead to. Missing folders are made only with create."""
        if not self.SECURE:
            folder = self.root.joinpath(*parts)
            if create:
                folder.mkdir(parents=True, exist_ok=True)
            elif not folder.is_dir():
                raise FileNotFoundError(folder)
            return folder
        flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
        try:
            fd = os.open(self.root, flags)
        except OSError:
            raise Failure(t("ledger.unsafe_place", place="/".join(parts) or ".")) from None
        try:
            for part in parts:
                try:
                    child = os.open(part, flags, dir_fd=fd)
                except FileNotFoundError:
                    if not create:
                        raise
                    try:
                        os.mkdir(part, 0o755, dir_fd=fd)
                        made = True
                    except FileExistsError:
                        made = False
                    child = os.open(part, flags, dir_fd=fd)
                    if made and self.owner:
                        os.fchown(child, *self.owner)
                except OSError as error:
                    if isinstance(error, FileNotFoundError):
                        raise
                    raise Failure(t("ledger.unsafe_place", place="/".join(parts))) from None
                os.close(fd)
                fd = child
            return fd
        except BaseException:
            os.close(fd)
            raise

    def stat(self, key):
        """stat of the key without following a link. None if it is not there or cannot be reached."""
        parts, name = self.split(key)
        try:
            folder = self.folder(parts)
        except (OSError, Failure):
            return None
        try:
            if not self.SECURE:
                return os.stat(folder / name, follow_symlinks=False)
            return os.stat(name, dir_fd=folder, follow_symlinks=False)
        except OSError:
            return None
        finally:
            if self.SECURE:
                os.close(folder)

    def is_file(self, key):
        found = self.stat(key)
        return bool(found and stat.S_ISREG(found.st_mode))

    def exists(self, key):
        return self.stat(key) is not None

    def free(self, parts):
        if not self.SECURE:
            import shutil
            return shutil.disk_usage(self.folder(parts, create=True)).free
        fd = self.folder(parts, create=True)
        try:
            info = os.fstatvfs(fd)
            return info.f_bavail * info.f_frsize
        finally:
            os.close(fd)

    def create(self, key):
        parts, name = self.split(key)
        folder = self.folder(parts, create=True)
        temporary = ".comfy-" + secrets.token_hex(8) + ".part"
        if not self.SECURE:
            fd = os.open(folder / temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0), 0o644)
            return NewFile(None, temporary, name, fd, folder)
        try:
            fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o644, dir_fd=folder)
            if self.owner:
                os.fchown(fd, *self.owner)
        except BaseException:
            os.close(folder)
            raise
        return NewFile(folder, temporary, name, fd)


def write_all(fd, data):
    view = memoryview(data)
    while view:
        view = view[os.write(fd, view):]


def kept_on_runtime():
    """Models of this runtime that are never sent to Drive: copies of Drive's and those downloaded for this runtime only."""
    origin_file = paths.PRIVATE / "model-origins.json"
    try:
        return set(json.loads(origin_file.read_text()))
    except (OSError, ValueError, TypeError):
        return set()


def keep_on_runtime(relative):
    """Mark a model of this runtime as not to be sent to Drive."""
    from . import filesystem
    with locked(paths.PRIVATE / "model-origins.lock"):
        filesystem.private_write(paths.PRIVATE / "model-origins.json", json.dumps(sorted(kept_on_runtime() | {relative})))
