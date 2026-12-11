"""Downloading models from Hugging Face and Civitai (cell 4 and the Models button on ComfyUI's page).

A model is written to the runtime's models folder first, so ComfyUI can use it at once, and is
then recorded and copied as asked:
    "runtime"  the runtime only: not recorded, never sent to Drive
    "ledger"   the runtime, recorded in the ledger: listed on later runtimes and fetched again from its URL
    "drive"    the runtime and Drive, recorded in the ledger
"""

import hashlib
import json
import re
from pathlib import Path, PurePosixPath
from urllib.error import HTTPError, URLError
from urllib.parse import parse_qs, quote, unquote, urljoin, urlsplit
import urllib.request

from . import drive, fetching, filesystem, ledger, paths
from .messages import t

WHERE = ("runtime", "ledger", "drive")
TOKEN_NAMES = ("HF_TOKEN", "CIVITAI_TOKEN")


def parse_model_url(url):
    """(download URL, file name if known, name of the token secret) for a link copied from a browser."""
    parsed = urlsplit(url.strip())
    parts = [unquote(part) for part in parsed.path.split("/") if part]
    host = (parsed.hostname or "").removeprefix("www.")
    if parsed.scheme == "https" and host == "huggingface.co":
        if (len(parts) < 5 or parts[2] not in {"resolve", "blob"} or not re.fullmatch(r"[A-Za-z0-9_.-]+", parts[0] + parts[1])
                or any(p in {"", ".", ".."} for p in parts[4:]) or not parts[3] or "\x00" in parts[3]):
            raise ValueError(t("download.hf_url"))
        file = "/".join(parts[4:])
        return (f"https://huggingface.co/{parts[0]}/{parts[1]}/resolve/{quote(parts[3], safe='')}/{quote(file, safe='/')}",
                parts[-1], "HF_TOKEN")
    if parsed.scheme == "https" and host == "civitai.com":
        version = parse_qs(parsed.query).get("modelVersionId", [""])[0]
        if parts[:3] == ["api", "download", "models"] and len(parts) == 4:
            version = parts[3]
        elif parts[:1] != ["models"] or not version:
            raise ValueError(t("download.civitai_url"))
        if not re.fullmatch(r"[1-9][0-9]*", version):
            raise ValueError(t("download.civitai_url"))
        return "https://civitai.com/api/download/models/" + version, "", "CIVITAI_TOKEN"
    raise ValueError(t("download.unsupported_url"))


def model_token_name(url):
    """The Colab secret holding the access token for the site a model link points at."""
    return "CIVITAI_TOKEN" if "civitai.com" in (urlsplit(url.strip()).hostname or "") else "HF_TOKEN"


def page_url(url):
    """The pasted link as the ledger keeps it: the page only. The application user can read the
    ledger's copy, so no query (a Civitai ?token=) and no user name or password stay in it;
    a Civitai model page keeps the version it shows."""
    parsed = urlsplit(url.strip())
    version = parse_qs(parsed.query).get("modelVersionId", [""])[0]
    query = "modelVersionId=" + version if re.fullmatch(r"[1-9][0-9]*", version) else ""
    return parsed._replace(netloc=parsed.netloc.rpartition("@")[2], query=query, fragment="").geturl()


def checked_https_url(url):
    parsed = urlsplit(url)
    if parsed.scheme != "https" or not parsed.hostname or parsed.username or parsed.password or parsed.port not in {None, 443}:
        raise ValueError(t("download.not_https"))
    import ipaddress
    import socket
    if parsed.hostname in {"localhost", "metadata.google.internal"}:
        raise ValueError(t("download.local_redirect"))
    try:
        addresses = {ipaddress.ip_address(parsed.hostname)}
    except ValueError:
        # A public-looking name can still point at the VM's internal services.
        try:
            found = socket.getaddrinfo(parsed.hostname, 443, type=socket.SOCK_STREAM)
        except OSError:
            raise ValueError(t("download.unresolved_host")) from None
        addresses = {ipaddress.ip_address(item[4][0].split("%")[0]) for item in found}
    if any(not ip.is_global for ip in addresses):
        raise ValueError(t("download.private_redirect"))
    return parsed


def served_filename(headers):
    """The file name a download response declares, or "" unless it is a plain name."""
    from email.message import EmailMessage
    message = EmailMessage()
    try:
        message["Content-Disposition"] = headers.get("Content-Disposition") or "attachment"
        name = message.get_filename() or ""
    except (ValueError, TypeError, LookupError):
        return ""
    name = name.replace("\\", "/").rsplit("/", 1)[-1]
    return name if re.fullmatch(r"[^\x00-\x1f:/]{1,200}", name) and not name.startswith(".") else ""


def open_download(url, token, seen=None):
    """The response at the end of url's redirects. The token goes to the first host only.
    With seen, the Hugging Face commit a response names on the way is put in seen["commit"]."""
    first_host = checked_https_url(url).hostname
    current = url
    for _ in range(11):
        parsed = checked_https_url(current)
        request = urllib.request.Request(current, headers={"User-Agent": "ComfyUI-Colab-Downloader/1"})
        if token and parsed.hostname == first_host:
            request.add_header("Authorization", "Bearer " + token)
        try:
            response = fetching.OPENER.open(request, timeout=60)
        except HTTPError as error:
            if error.code in {301, 302, 303, 307, 308}:
                commit = error.headers.get("X-Repo-Commit") or ""
                if seen is not None and re.fullmatch(r"[0-9a-f]{40}", commit):
                    seen.setdefault("commit", commit)
                location = error.headers.get("Location")
                error.close()
                if not location:
                    raise RuntimeError(t("download.redirect_without_target")) from None
                current = urljoin(current, location)
                continue
            raise
        commit = response.headers.get("X-Repo-Commit") or ""
        if seen is not None and re.fullmatch(r"[0-9a-f]{40}", commit):
            seen.setdefault("commit", commit)
        content_type = (response.headers.get("Content-Type") or "").lower()
        if "text/html" in content_type or "application/json" in content_type:
            response.close()
            raise RuntimeError(t("download.not_a_model"))
        return response
    raise RuntimeError(t("download.too_many_redirects"))


def pinned_url(url, commit):
    """A Hugging Face URL fixed to the commit it was downloaded at, so the same file can be had again."""
    if not commit:
        return url
    parsed = urlsplit(url)
    parts = parsed.path.split("/")
    if parsed.hostname == "huggingface.co" and len(parts) > 5 and parts[3] == "resolve":
        parts[4] = commit
        return parsed._replace(path="/".join(parts)).geturl()
    return url


def safe_folder(folder):
    value = folder.strip().strip("/")
    p = PurePosixPath(value)
    if (not value or "\\" in value or ":" in value or "\x00" in value or p.is_absolute()
            or any(x in {"", ".", ".."} for x in value.split("/")) or value.startswith(".")):
        raise ValueError(t("download.bad_folder", folder=folder))
    return value


def safe_filename(name):
    if "/" in name or "\\" in name:
        raise ValueError(t("download.filename_has_folder"))
    if not re.fullmatch(r"[^\x00-\x1f:]{1,200}", name) or name.startswith("."):
        raise ValueError(t("download.bad_filename", name=name))
    return name


def model_folders(config):
    """The folders a model can be saved in: those of the runtime and of Drive together."""
    names = set(paths.MODEL_FOLDERS)
    for root in (paths.BASE / "models", drive.drive_root(config) / "models"):
        if root.is_dir():
            names |= {d.name for d in root.iterdir() if d.is_dir() and not d.is_symlink() and not d.name.startswith(".")}
    return sorted(names - paths.NOT_MODEL_FOLDERS)


def saved_tokens():
    """The download tokens starting ComfyUI left for the Models button, {secret name: token}."""
    try:
        data = json.loads((paths.PRIVATE / "tokens.json").read_text())
    except (OSError, ValueError):
        return {}
    return {k: v for k, v in data.items() if k in TOKEN_NAMES and isinstance(v, str) and v} if isinstance(data, dict) else {}


def colab_tokens():
    """The download tokens among the notebook's Colab secrets, {secret name: token}. Only in the notebook's process."""
    from google.colab import userdata
    found = {}
    for name in TOKEN_NAMES:
        try:
            value = userdata.get(name)
        except Exception:  # Not defined, or the notebook was not given it.
            continue
        if value:
            found[name] = value.strip()
    return found


class Progress:
    """How a download goes: a bar in the notebook's output, or events for the page (sink)."""

    def __init__(self, sink=None):
        import time
        self.sink, self.time = sink, time.monotonic
        self.phase, self.name, self.done, self.total = "download", "", 0, 0
        self.started = self.last = self.time()
        self.bar = None
        self.saved = ""

    def send(self, state, message="", force=False):
        now = self.time()
        if self.sink and (force or now - self.last >= 0.5):
            self.last = now
            data = {"state": state, "phase": self.phase, "name": self.name, "received": self.done, "total": self.total,
                    "speed": self.done / max(now - self.started, 0.001), "message": message}
            if self.saved:
                data["path"] = self.saved
            self.sink(data)

    def start(self, phase, total):
        self.close()
        self.phase, self.done, self.total = phase, 0, total
        self.started = self.time()
        if not self.sink:
            self.bar = progress_bar(total, t("download.label") if phase == "download" else t("download.copy_label"))
        self.send("running", force=True)

    def advance(self, amount):
        self.done += amount
        if self.bar:
            self.bar.update(amount)
        self.send("running")

    def close(self):
        if self.bar:
            self.bar.close()
            self.bar = None


class PlainProgress:
    """Download progress as lines of text, where the notebook's own bar is not available."""
    def __init__(self, total):
        self.total, self.done, self.shown = total, 0, 0

    def update(self, amount):
        self.done += amount
        megabytes = self.done / 1048576
        if self.total:
            step = self.done * 10 // self.total
            line = t("download.progress", done=megabytes, total=self.total / 1048576, percent=self.done * 100 / self.total)
        else:
            step = self.done // (512 * 1048576)
            line = t("download.progress_size", done=megabytes)
        if step != self.shown:
            self.shown = step
            print(line, flush=True)

    def close(self):
        pass


def progress_bar(total, label):
    """A progress bar in the notebook's output for total bytes (0: unknown)."""
    try:
        from tqdm.auto import tqdm
    except ImportError:
        return PlainProgress(total)
    return tqdm(total=total or None, desc=label, unit="B", unit_scale=True, unit_divisor=1024)


class _CopyReport:
    """fetching.copy_to_drive's progress, shown like the download's."""
    def __init__(self, progress):
        self.progress = progress

    def start(self, source, total):
        self.progress.start("copy", total)

    def advance(self, amount):
        self.progress.advance(amount)


def download(config, url, folder, filename="", where="drive", tokens=None, progress=None, copy_now=True):
    """Download the model a pasted link points at into folder of the runtime's models, then record
    and copy it as where says. Returns (the model's place in models, a message). With copy_now
    False a model for Drive is only checked to fit there: the caller copies it afterwards."""
    if where not in WHERE:
        raise ValueError(where)
    tokens = tokens or {}
    progress = progress or Progress()
    source, suggested, token_name = parse_model_url(url)
    folder = safe_folder(folder)
    given = filename.strip() or suggested
    name = safe_filename(given) if given else ""
    tree = ledger.AppTree(paths.BASE / "models", ledger.app_owner())
    models_on_drive = drive.drive_root(config) / "models" if where == "drive" else None

    def check_free(target_name):
        key = f"{folder}/{target_name}"
        if not ledger.valid_key(key):
            raise ValueError(t("download.bad_filename", name=target_name))
        if tree.exists(key):
            raise FileExistsError(t("download.exists_runtime", path=key))
        if models_on_drive and filesystem.contained_path(models_on_drive, key).exists():
            raise FileExistsError(t("download.exists", path=key))
        return key

    if name:
        check_free(name)
    seen = {}
    try:
        response = open_download(source, tokens.get(token_name, ""), seen)
    except HTTPError as error:
        hint = t("download.hint_token", token=token_name) if error.code in {401, 403} and not tokens.get(token_name) else ""
        raise RuntimeError(t("download.http_error", status=error.code) + hint) from None
    except URLError:
        raise RuntimeError(t("download.connection_failed")) from None
    try:
        with response:
            length = response.headers.get("Content-Length", "")
            total = int(length) if length.isdigit() else 0
            name = name or served_filename(response.headers)
            if not name:
                raise RuntimeError(t("download.no_filename"))
            progress.name = name
            key = check_free(name)
            free = tree.free(folder.split("/"))
            if total and total + 1024 ** 3 > free:
                raise RuntimeError(t("download.no_space", need=ledger.size_text(total), free=ledger.size_text(free)))
            digest = hashlib.sha256()
            written = 0
            progress.start("download", total)
            new = tree.create(key)
            try:
                for chunk in iter(lambda: response.read(4 * 1024 * 1024), b""):
                    ledger.write_all(new.fd, chunk)
                    digest.update(chunk)
                    written += len(chunk)
                    progress.advance(len(chunk))
                if not written:
                    raise RuntimeError(t("download.empty"))
                try:
                    new.commit()
                except FileExistsError:
                    raise FileExistsError(t("download.exists_runtime", path=key)) from None
            finally:
                new.discard()
    except (URLError, OSError) as error:
        if isinstance(error, FileExistsError):
            raise
        raise RuntimeError(t("download.connection_failed")) from None
    finally:
        progress.close()
    progress.saved = key
    sha256 = digest.hexdigest()
    if where == "runtime":
        ledger.keep_on_runtime(key)  # Not recorded, and unlike Manager's downloads never sent to Drive.
        return key, t("download.saved_runtime", path=key, sha256=sha256)
    ledger.for_config(config).record(key, pinned_url(source, seen.get("commit", "")), page_url(url), sha256, written)
    if where == "ledger":
        return key, t("download.saved_ledger", path=key, sha256=sha256)
    if not copy_now:
        return key, t("download.saved_drive_later", path=key, sha256=sha256)
    if not fetching.copy_to_drive(config, key, written, _CopyReport(progress)):
        raise FileExistsError(t("download.exists", path=key))
    progress.close()
    return key, t("download.saved_drive", path=key, sha256=sha256)


def fetch_model(config, url, folder, filename="", where="drive", tokens=None):
    """Cell 4: download the model a pasted link points at, with progress bars in the notebook.
    tokens: {secret name: token}, of which only the one for the link's site is used."""
    _, message = download(config, url, folder, filename, where, tokens)
    print(message)
    print(t("download.reload"))

