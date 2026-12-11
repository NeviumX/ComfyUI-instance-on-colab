"""Google Drive: mounting it, its models folder and how the runtime's models follow it."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from . import app_tree, commands, dependencies, filesystem, paths
from .messages import t


def mount_drive():
    """Mount Drive under a root-only parent, out of reach of the application user."""
    if sys.platform != "linux" or os.geteuid() != 0:
        raise RuntimeError(t("drive.needs_root"))
    if paths.PRIVATE.is_symlink() or paths.DRIVE_MOUNT.is_symlink():
        raise RuntimeError(t("drive.private_symlink"))
    paths.PRIVATE.mkdir(mode=0o700, exist_ok=True)
    paths.PRIVATE.chmod(0o700)
    if paths.PRIVATE.stat().st_uid != 0:
        raise RuntimeError(t("drive.private_owner"))
    for line in Path("/proc/mounts").read_text().splitlines():
        fields = line.split()
        if len(fields) > 2 and fields[2] == "fuse.drive" and fields[1] != str(paths.DRIVE_MOUNT):
            raise RuntimeError(t("drive.mounted_elsewhere"))
    from google.colab import drive
    drive.mount(str(paths.DRIVE_MOUNT))
    paths.PRIVATE.chmod(0o700)
    if not (paths.DRIVE_MOUNT / "MyDrive").is_dir():
        raise RuntimeError(t("drive.no_mydrive"))


def drive_root(config):
    mydrive = paths.DRIVE_MOUNT / "MyDrive"
    if not mydrive.is_dir():
        raise RuntimeError(t("drive.not_mounted"))
    return filesystem.contained_path(mydrive, config["drive_folder"])


def drive_models_shown():
    return os.path.ismount(paths.DRIVE_MODELS)


def show_drive_models(config):
    """Give the application user a read-only view of Drive's models folder, and of nothing else.

    bindfs presents that one folder as the application user's own files; the Drive mount it
    reads from stays where only root can go. The view lies outside the application's tree,
    so that user cannot move the place root mounts on."""
    source = drive_root(config) / "models"
    source.mkdir(exist_ok=True)
    if drive_models_shown():
        return
    try:
        if paths.DRIVE_MODELS.is_symlink():
            raise RuntimeError(t("models.view_place", path=paths.DRIVE_MODELS))
        paths.DRIVE_MODELS.mkdir(mode=0o755, exist_ok=True)
        if paths.DRIVE_MODELS.stat().st_uid != os.geteuid() or any(paths.DRIVE_MODELS.iterdir()):
            raise RuntimeError(t("models.view_place", path=paths.DRIVE_MODELS))
        if not shutil.which("bindfs"):
            if not dependencies.APT_INDEX_REFRESHED:
                commands.run(["apt-get", "update", "-qq"])
                dependencies.APT_INDEX_REFRESHED.append(True)
            # Without what it only recommends: that would swap the FUSE tools Drive is mounted with.
            commands.run(["apt-get", "install", "-y", "-qq", "--no-install-recommends", "bindfs"])
        commands.run(["bindfs", "-r", "--force-user=" + commands.APP_USER, "--force-group=" + commands.APP_USER, "--perms=a=rX",
                      "-o", "allow_other", source, paths.DRIVE_MODELS])
        commands.run(["ls", paths.DRIVE_MODELS], app=True, capture=True)  # The application user can really look in.
    except (RuntimeError, OSError) as failure:
        hide_drive_models()
        raise RuntimeError(t("models.view_failed", reason=failure)) from None


def hide_drive_models():
    """Take the view away again: Drive cannot be unmounted while something still reads from it."""
    for command in (["umount", paths.DRIVE_MODELS], ["fusermount", "-u", paths.DRIVE_MODELS], ["umount", "-l", paths.DRIVE_MODELS]):
        if not drive_models_shown():
            return
        try:
            subprocess.run(list(map(str, command)), capture_output=True, timeout=60)
        except (OSError, subprocess.TimeoutExpired):
            pass


def sync_models(config):
    """Bring the runtime up to date with Drive's models folder. With model_access "fetch" ComfyUI
    lists Drive's models through the view and the model helper fetches one when a node uses it,
    so only the view is needed. With "copy" every model is copied to the runtime: Drive is authoritative."""
    if config.get("model_access") == "fetch":
        show_drive_models(config)
        print(t("models.listed_from_drive"))
        return 0
    source = drive_root(config) / "models"
    source.mkdir(exist_ok=True)
    copied = 0
    from . import ledger
    origins = ledger.kept_on_runtime()
    for file in filesystem.regular_files(source):
        relative = filesystem.safe_relative(file.relative_to(source).as_posix())
        origins.add(relative)
        target = paths.BASE / "models" / relative
        st = file.stat()
        if target.exists():
            old = target.stat()
            if old.st_size == st.st_size and abs(old.st_mtime - st.st_mtime) < 1:
                continue
        with file.open("rb") as stream:
            app_tree.app_action("put", "models/" + relative, st.st_mtime_ns, stdin=stream)
        copied += 1
    with ledger.locked(paths.PRIVATE / "model-origins.lock"):
        filesystem.private_write(paths.PRIVATE / "model-origins.json", json.dumps(sorted(origins | ledger.kept_on_runtime())))
    print(t("models.synced", copied=copied))
    return copied


SETTLE_SECONDS = 30  # A model unchanged this long is taken as fully written.


def save_new_cache_models(config, force=False, settled=None, report=None):
    """Copy to Drive the models that appeared on the runtime (Manager's downloads, say), without
    overwriting a file Drive has. Once copied a model is not sent again, so one deleted on Drive
    stays deleted. settled(key, stat) says whether a model is fully written; report(key) gives
    the progress report of its copy. Returns the models copied."""
    from . import fetching, ledger
    if settled is None:
        def settled(key, st):
            return force or time.time() - st.st_mtime >= SETTLE_SECONDS
    copied = []
    with ledger.locked(paths.PRIVATE / "model-backup.lock"):
        for key, size in fetching.new_runtime_models(config, settled):
            # No more than the size root saw: the file is the application user's to change.
            if fetching.copy_to_drive(config, key, size, report(key) if report else None):
                copied.append(key)
            ledger.keep_on_runtime(key)
    return copied
