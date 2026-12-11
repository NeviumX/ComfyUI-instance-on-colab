"""Starts ComfyUI with the model ledger and model fetching added to it. Runs as the application user.

    python model_hooks.py <ComfyUI's arguments>

The notebook starts ComfyUI through this file instead of running main.py itself. Before main.py
runs, folder_paths' two functions that list models and find a model's file are wrapped:
  - a model of the ledger is listed even when neither the runtime nor Drive has it;
  - when a node uses a model the runtime has no copy of, the model helper (root) is asked to
    bring it onto the runtime, and ComfyUI reads that copy. If it cannot, a model on Drive is
    read through the read-only view as before.
Nothing is added to ComfyUI's folders, so a saved environment holds nothing of this.
This file imports nothing of the package it comes with: it runs in ComfyUI's own Python.
Its settings come from the environment, which ComfyUI-Manager's restart keeps.
"""

import json
import os
from pathlib import Path
import runpy
import sys
import threading
import time

MAIN = os.environ.get("COMFY_COLAB_MAIN", "")
HELPER = os.environ.get("COMFY_COLAB_HELPER", "")
RUNTIME_MODELS = os.environ.get("COMFY_COLAB_MODELS", "")
DRIVE_MODELS = os.environ.get("COMFY_COLAB_DRIVE_MODELS", "")
LEDGER = os.environ.get("COMFY_COLAB_LEDGER", "")


def log(text):
    print("[comfy-colab] " + text, flush=True)


def valid_key(key):
    if not isinstance(key, str) or "\\" in key or "\x00" in key or ":" in key:
        return False
    parts = key.split("/")
    return len(parts) >= 2 and all(p and p not in {".", ".."} and not p.startswith(".") for p in parts)


class LedgerCopy:
    """The copy of the ledger root keeps for ComfyUI. Read again at most every 2 seconds."""

    def __init__(self, path):
        self.path = Path(path) if path else None
        self.read_at, self.mtime, self.models = 0.0, None, {}

    def entries(self):
        if not self.path:
            return {}
        now = time.monotonic()
        if now - self.read_at >= 2:
            try:
                current = self.path.stat().st_mtime
            except OSError:
                current = None
            if current != self.mtime:
                try:
                    data = json.loads(self.path.read_text(encoding="utf-8"))
                    models = data.get("models") if isinstance(data, dict) else {}
                except (OSError, ValueError):
                    models = {}
                self.models = {k: v for k, v in (models or {}).items()
                               if valid_key(k) and isinstance(v, dict) and not v.get("removed")}
                self.mtime = current
            self.read_at = now
        return self.models


class Interrupted(Exception):
    pass


class FetchFailed(Exception):
    pass


def fetch(key, interrupted):
    """Ask the model helper to bring the model of key onto the runtime: "ok", or "fallback" to read it from Drive."""
    import socket
    connection = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    connection.settimeout(10)
    try:
        connection.connect(HELPER)
        connection.sendall((json.dumps({"op": "fetch", "key": key}) + "\n").encode())
        connection.settimeout(0.5)
        buffer = b""
        while b"\n" not in buffer:
            try:
                chunk = connection.recv(65536)
            except socket.timeout:
                if interrupted():
                    raise Interrupted() from None  # Closing the connection makes the helper stop.
                continue
            if not chunk:
                raise FetchFailed("the model helper closed the connection")
            buffer += chunk
        answer = json.loads(buffer.split(b"\n", 1)[0])
    finally:
        connection.close()
    if answer.get("result") == "cancelled":
        raise Interrupted()
    if answer.get("result") in ("ok", "fallback"):
        return answer["result"]
    raise FetchFailed(answer.get("message") or "failed")


def install():
    """Wrap folder_paths. Called before main.py: folder_paths reads ComfyUI's arguments when first imported."""
    if not RUNTIME_MODELS:
        return
    import folder_paths
    ledger = LedgerCopy(LEDGER)
    original_full_path = folder_paths.get_full_path
    original_list = folder_paths.get_filename_list

    def interrupted():
        try:
            import comfy.model_management
            return comfy.model_management.processing_interrupted()
        except Exception:
            return False

    def executing():
        """Only while a node runs: listing models and reading their metadata must not start large downloads."""
        try:
            from comfy_execution.utils import get_executing_context
            if get_executing_context() is not None:
                return True
        except Exception:
            pass
        return "prompt_worker" in threading.current_thread().name

    def inside(path, root):
        try:
            return Path(os.path.realpath(path)).relative_to(os.path.realpath(root)).as_posix()
        except ValueError:
            return None

    def tops(folder_name):
        """Where the folders ComfyUI reads models of this kind from are, inside the runtime's or Drive's models."""
        found = set()
        for path in folder_paths.folder_names_and_paths.get(folder_paths.map_legacy(folder_name), ([], set()))[0]:
            for root in (RUNTIME_MODELS, DRIVE_MODELS):
                relative = inside(path, root) if root else None
                if relative and relative != ".":
                    found.add(relative)
        return found

    def ledger_key(folder_name, filename):
        entries = ledger.entries()
        for top in tops(folder_name):
            if f"{top}/{filename}" in entries:
                return f"{top}/{filename}"
        return None

    def get_full_path(folder_name, filename):
        path = original_full_path(folder_name, filename)
        if not executing() or not HELPER:
            return path
        try:
            if path is not None:
                key = inside(path, DRIVE_MODELS) if DRIVE_MODELS else None
                if not key or not valid_key(key):
                    return path  # On the runtime already, or somewhere else.
                return str(Path(RUNTIME_MODELS) / key) if fetch(key, interrupted) == "ok" else path
            key = ledger_key(folder_name, filename)
            if key:
                if fetch(key, interrupted) == "ok":
                    return str(Path(RUNTIME_MODELS) / key)
                raise FetchFailed(key)
        except Interrupted:
            import comfy.model_management
            raise comfy.model_management.InterruptProcessingException()
        except FetchFailed as failure:
            if path is None:
                raise FileNotFoundError(str(failure)) from None
        except Exception as error:  # Whatever went wrong, the model is read where it is.
            log(f"model fetch: {type(error).__name__}: {error}")
        return path

    def get_filename_list(folder_name):
        names = original_list(folder_name)
        try:
            extensions = folder_paths.folder_names_and_paths[folder_paths.map_legacy(folder_name)][1]
            extra = set()
            for key in ledger.entries():
                for top in tops(folder_name):
                    if key.startswith(top + "/"):
                        extra.add(key[len(top) + 1:])
            extra = set(folder_paths.filter_files_extensions(extra, extensions)) - set(names)
            if extra:
                return sorted(set(names) | extra)
        except Exception as error:
            log(f"model list: {type(error).__name__}: {error}")
        return names

    folder_paths.get_full_path = get_full_path
    folder_paths.get_filename_list = get_filename_list


if __name__ == "__main__":
    # ComfyUI as if main.py were run: its folder first on the import path, not this package's.
    # sys.argv[0] stays this file, so that ComfyUI-Manager restarts ComfyUI through it again.
    sys.path[0] = str(Path(MAIN).parent)
    import comfy.options
    comfy.options.enable_args_parsing()
    try:
        install()
    except Exception as error:
        log(f"model hooks are off: {type(error).__name__}: {error}")
    runpy.run_path(MAIN, run_name="__main__")
