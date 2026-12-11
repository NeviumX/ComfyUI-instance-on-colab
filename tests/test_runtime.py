import subprocess
import threading
import time
import asyncio
import io
import json
import os
from pathlib import Path
import re
import shutil
import sys
import tarfile

import nbformat
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import runtime


@pytest.fixture(autouse=True)
def shared_folder(tmp_path, monkeypatch):
    """Never the real /content/.comfy-shared: the ledger's copy for ComfyUI and the helper's socket go there."""
    # Beside the test's folder, which some tests expect to hold only what they made.
    monkeypatch.setattr(runtime.paths, "SHARED", tmp_path.with_name(tmp_path.name + "-shared"))
    runtime.paths.SHARED.mkdir(exist_ok=True)
    return runtime.paths.SHARED


@pytest.mark.parametrize("value", ["../secret", "/root/key", "models/../secret", "C:\\key", "a\\b", "./a", "a\x00b"])
def test_reject_escaping_paths(value):
    with pytest.raises(ValueError):
        runtime.filesystem.safe_relative(value)


@pytest.mark.parametrize("member_type,name,link", [(tarfile.REGTYPE, "../secret", ""),
    (tarfile.SYMTYPE, "ComfyUI/custom_nodes/key", "/content/.comfy-private/rclone.conf"),
    (tarfile.LNKTYPE, "ComfyUI/custom_nodes/key", "../../key"),
    (tarfile.FIFOTYPE, "ComfyUI/fifo", "")])
def test_reject_unsafe_archive(tmp_path, member_type, name, link):
    archive = tmp_path / "bad.tar.gz"
    with tarfile.open(archive, "w:gz") as tf:
        member = tarfile.TarInfo(name)
        member.type = member_type
        member.linkname = link
        tf.addfile(member)
    dest = tmp_path / "restored"
    dest.mkdir()
    with pytest.raises(ValueError):
        runtime.environment.restore_archive(archive, dest)
    assert not list(dest.iterdir())


def test_snapshot_preserves_node_models_code_and_user_data(tmp_path):
    env = tmp_path / "environment"
    expected = ["ComfyUI/custom_nodes/node/models/model.py", "ComfyUI/custom_nodes/node/.git/config",
                "ComfyUI/user/workflows/workflow.json", "requirements.lock.txt"]
    excluded = ["ComfyUI/models/checkpoints/large.bin", "ComfyUI/output/video.mp4",
                "ComfyUI/custom_nodes/node/__pycache__/a.pyc"]
    for name in expected + excluded:
        path = env / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(name)
    archive = tmp_path / "environment.tar.gz"
    with tarfile.open(archive, "w:gz") as tf:
        for child in env.iterdir():
            tf.add(child, arcname=child.name, filter=runtime.environment.archive_filter)
    dest = tmp_path / "restored"
    dest.mkdir()
    runtime.environment.restore_archive(archive, dest)
    for name in expected:
        assert (dest / name).read_text() == name
    for name in excluded:
        assert not (dest / name).exists()


ROOT = Path(__file__).resolve().parents[1]


def embedded_runtime(nb):
    """The package files cell 2 writes, as {file name: source}."""
    import ast
    cell = next(c.source for c in nb.cells if c.cell_type == "code" and "FILES = " in c.source)
    files = next(node for node in ast.parse(cell).body if isinstance(node, ast.Assign)
                 and getattr(node.targets[0], "id", "") == "FILES")
    return ast.literal_eval(files.value)


@pytest.mark.parametrize("language", ["JP", "EN"])
def test_notebook_is_valid_self_contained_and_compilable(language):
    import build_notebook
    path = ROOT / f"ComfyUI_instance_on_Colab_{language}.ipynb"
    nb = nbformat.read(path, as_version=4)
    nbformat.validate(nb)
    # The committed notebook is exactly what the builder produces from the current sources.
    assert json.loads(path.read_text(encoding="utf-8")) == build_notebook.build(language)
    for cell in nb.cells:
        if cell.cell_type == "code":
            assert cell.outputs == [] and cell.execution_count is None
            compile(cell.source, "notebook-cell", "exec")
    assert embedded_runtime(nb) == build_notebook.runtime_files(language)
    assert set(embedded_runtime(nb)) == {path.name for path in (ROOT / "runtime").glob("*.py")}
    source ="\n".join(c.source for c in nb.cells if c.cell_type == "code")
    assert "drive.mount(" in source
    assert "GDRIVE_OAUTH" not in source
    assert "MODEL_URL" in source and "runtime.fetch_model(" in source
    # Optional and destructive steps are checkboxes that start unchecked, shown as a form.
    for switch in ("USE_DOWNLOAD_TOKENS", "DOWNLOAD_NOW", "REFRESH_MODELS", "SAVE_NOW", "DOWNLOAD_OUTPUT_ZIP",
                   "STOP_NOW", "UPDATE_COMFYUI_NOW"):
        assert switch + ' = False #@param {type:"boolean"}' in source
    assert all(c.metadata.get("cellView") == "form" for c in nb.cells if c.cell_type == "code")
    text = "\n".join(c.source for c in nb.cells)
    assert nb.cells[0].source.startswith("# ComfyUI instance on Colab\n")
    assert bool(build_notebook.JAPANESE.search(text)) == (language == "JP")
    prose = "\n".join(c.source for c in nb.cells if c.cell_type == "markdown")
    assert "C:\\" not in prose and "D:\\" not in prose and "docs/" not in prose


def test_both_notebooks_have_the_same_cells_and_code():
    import build_notebook
    japanese, english = (build_notebook.build(language)["cells"] for language in ("JP", "EN"))
    assert [c["cell_type"] for c in japanese] == [c["cell_type"] for c in english]

    def statements(cell):
        # What runs, without the text shown to the reader.
        import ast
        tree = ast.parse(cell["source"])
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                node.value = ""
        return ast.dump(tree)
    for left, right in zip(japanese, english):
        if left["cell_type"] == "code" and "write_text(" not in left["source"]:
            assert statements(left) == statements(right)
            assert left["source"].count("#@param") == right["source"].count("#@param")


def test_notebook_texts_come_from_the_translation_file(monkeypatch, tmp_path):
    import build_notebook
    texts = build_notebook.translations()["notebook"]
    lines = 0
    for section, entry in texts.items():
        # A markdown cell is its lines per language; a code cell is one entry per text.
        for name, text in ([(section, entry)] if "JP" in entry else entry.items()):
            assert set(text) == {"JP", "EN"}, name
            assert type(text["JP"]) is type(text["EN"]) and len(text["JP"]) > 0 and len(text["EN"]) > 0, name
            english = text["EN"] if isinstance(text["EN"], str) else "\n".join(text["EN"])
            assert not build_notebook.JAPANESE.search(english), name
            lines += 1
        assert ("JP" in entry) or "title" in entry, section
    assert lines > 30
    # The builder holds no text of its own: its only Japanese is the pattern that detects it.
    builder = (ROOT / "build_notebook.py").read_text(encoding="utf-8")
    assert [line.split(" = ")[0] for line in builder.splitlines() if build_notebook.JAPANESE.search(line)] == ["JAPANESE"]
    # Every text reaches the notebook, and a text no cell refers to is refused.
    for language in ("JP", "EN"):
        notebook = "\n".join(cell["source"] for cell in build_notebook.build(language)["cells"])
        for section, entry in texts.items():
            for text in ([entry] if "JP" in entry else entry.values()):
                shown = text[language] if isinstance(text[language], str) else "\n".join(text[language])
                assert shown in notebook, section
    changed = build_notebook.translations()
    changed["notebook"]["stop"]["title"]["EN"] = "10. Finish"
    changed["notebook"]["stop"]["skipped"]["EN"] = 'Check "STOP_NOW" to finish.'
    changed["notebook"]["save"]["leftover"] = {"JP": "未使用", "EN": "Unused"}
    copy = tmp_path / "translations.json"
    copy.write_text(json.dumps(changed, ensure_ascii=False), encoding="utf-8")
    monkeypatch.setattr(build_notebook, "TRANSLATIONS", copy)
    with pytest.raises(ValueError, match="save.leftover"):
        build_notebook.build("EN")
    del changed["notebook"]["save"]["leftover"]
    copy.write_text(json.dumps(changed, ensure_ascii=False), encoding="utf-8")
    def stop_cell(language):
        return next(cell["source"] for cell in build_notebook.build(language)["cells"] if "STOP_NOW = False" in cell["source"])
    stop = stop_cell("EN")
    assert stop.startswith("#@title 10. Finish\n")
    compile(stop, "notebook-cell", "exec")  # A quotation mark in a message stays inside its string.
    assert 'print("Check \\"STOP_NOW\\" to finish.")' in stop
    assert stop_cell("JP").startswith("#@title 10. 保存して停止\n")
    changed["notebook"]["stop"]["unmount"]["EN"] = "Two\nlines"  # Would end the form description early.
    copy.write_text(json.dumps(changed, ensure_ascii=False), encoding="utf-8")
    with pytest.raises(ValueError, match="stop.unmount must be a single line"):
        build_notebook.build("EN")


def test_runtime_messages_come_from_the_translation_file():
    import ast
    import build_notebook
    import copy
    sources = build_notebook.runtime_sources()
    sections = build_notebook.translations()["runtime"]
    build_notebook.check_runtime(sources, sections)
    # The runtime holds no text of its own; run from the source tree it speaks Japanese.
    assert not any(build_notebook.JAPANESE.search(source) for source in sources.values())
    assert runtime.messages.MESSAGES == build_notebook.runtime_messages("JP")
    assert len(runtime.messages.MESSAGES) > 100
    assert runtime.messages.t("command.exit_code", stage="apt-get", code=3) == "apt-get が終了コード 3 で失敗しました。直前の出力を確認してください。"
    # An embedded runtime is the package with the messages of its language on that one line of messages.py.
    source = sources["messages.py"]
    placeholder = build_notebook.MESSAGES_LINE.search(source).group(0)
    for language in ("JP", "EN"):
        files = build_notebook.runtime_files(language)
        assert {name: text for name, text in files.items() if name != "messages.py"} == {
            name: text for name, text in sources.items() if name != "messages.py"}
        embedded = files["messages.py"]
        begin = embedded.index("MESSAGES = {\n")
        finish = embedded.index("\n}\n", begin) + 2
        assert ast.literal_eval(embedded[begin + len("MESSAGES = "):finish]) == build_notebook.runtime_messages(language)
        assert embedded[:begin] + placeholder + embedded[finish:] == source

    def refused(change, match, error=ValueError):
        changed = copy.deepcopy(sections)
        change(changed)
        with pytest.raises(error, match=match):
            build_notebook.check_runtime(sources, changed)
    # A translation that drops a value, formats it differently or shows one the code does not give.
    refused(lambda s: s["command"]["exit_code"].update(EN="{stage} failed."), "command.exit_code shows different values")
    refused(lambda s: s["command"]["done"].update(EN="Done: {stage} ({seconds:.1f}s)"), "command.done shows different values")
    refused(lambda s: s["command"]["exit_code"].update(JP="{stage} {status}", EN="{stage} {status}"),
            "command.exit_code does not show exactly the values given to it: code, stage")
    # A message the code refers to is missing, in one language or both; a message nothing refers to.
    refused(lambda s: s["stop"].pop("done"), "stop.done", KeyError)
    refused(lambda s: s["stop"]["done"].pop("EN"), "EN", KeyError)
    refused(lambda s: s["stop"].update(leftover={"JP": "未使用", "EN": "Unused"}), "does not use: stop.leftover")
    refused(lambda s: s["stop"]["done"].update(EN="停止しました。"), "stop.done has Japanese in its English text")
    # Text written into the code, or a key the build cannot see, in any module of the package.
    with pytest.raises(ValueError, match="runtime/service.py holds Japanese text"):
        build_notebook.check_runtime({**sources, "service.py": sources["service.py"] + 'print("停止しました。")\n'}, sections)
    with pytest.raises(ValueError, match="runtime/proxy.py line .* takes a literal key and named values"):
        build_notebook.check_runtime({**sources, "proxy.py": sources["proxy.py"] + 'print(t("stop." + "done"))\n'}, sections)


def test_embedded_runtime_needs_no_other_file_and_reports_in_its_language(tmp_path, monkeypatch, capsys):
    import build_notebook
    import importlib
    from types import SimpleNamespace
    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: SimpleNamespace(returncode=3, stdout="", stderr="boom"))

    def embedded(language):
        # Alone in a folder, as on Colab: no translations.json next to it.
        package = tmp_path / language / f"comfy_colab_runtime_{language.lower()}"
        package.mkdir(parents=True)
        for name, text in build_notebook.runtime_files(language).items():
            (package / name).write_text(text, encoding="utf-8")
        monkeypatch.syspath_prepend(str(package.parent))
        return importlib.import_module(package.name)

    english = embedded("EN")
    with pytest.raises(ValueError, match="Specify a safe relative path"):
        english.filesystem.safe_relative("../secret")
    with pytest.raises(ValueError, match="For Civitai, give the URL"):
        english.downloads.parse_model_url("https://civitai.com/models/12345/name")
    with pytest.raises(RuntimeError, match="lines other than pinned versions .* Replace them with regular pip packages"):
        english.dependencies.checked_lock("-e git+https://example.com/x.git#egg=x\n")
    with pytest.raises(RuntimeError, match="apt-get failed with exit code 3"):
        english.commands.run(["apt-get", "update"])
    assert "Running: apt-get" in capsys.readouterr().out
    assert english.redact("https://quick-tunnel.trycloudflare.com/?access_key=abc") == "https://[REDACTED].trycloudflare.com/?access_key=[REDACTED]"

    japanese = embedded("JP")
    with pytest.raises(ValueError, match="安全な相対パスを指定してください"):
        japanese.filesystem.safe_relative("../secret")
    with pytest.raises(RuntimeError, match="apt-get が終了コード 3 で失敗しました"):
        japanese.commands.run(["apt-get", "update"])
    assert "実行中: apt-get" in capsys.readouterr().out



def test_proxy_relays_websocket_for_browser_offering_compression():
    from aiohttp import web, ClientSession, CookieJar
    from aiohttp.test_utils import TestServer

    async def scenario():
        handshakes = []
        status = json.dumps({"type": "status", "data": {"status": {"exec_info": {"queue_remaining": 0}}, "sid": "sid"}})

        async def backend(request):
            # ComfyUI negotiates compression by default and pushes status as soon as the socket opens.
            handshakes.append(dict(request.headers))
            ws = web.WebSocketResponse(protocols=("comfy",))
            await ws.prepare(request)
            await ws.send_str(status)
            async for msg in ws:
                await ws.send_str(msg.data)
            return ws

        app = web.Application()
        app.router.add_get("/ws", backend)
        async with TestServer(app) as upstream:
            config = {"mode": "tunnel", "cookie_secret": "test-cookie-secret"}
            proxy = runtime.proxy.create_proxy(config, str(upstream.make_url("/")).rstrip("/"), secure_cookie=False)
            async with TestServer(proxy) as server:
                async with ClientSession(cookie_jar=CookieJar(unsafe=True)) as client:
                    signed_in(client, server)
                    # Chromium (and so Comfy Desktop) always offers permessage-deflate.
                    async with client.ws_connect(server.make_url("/ws"), compress=15, protocols=("comfy",)) as ws:
                        assert ws.compress and ws.protocol == "comfy"
                        assert (await ws.receive(timeout=3)).data == status
                        await ws.send_str("feature_flags")
                        assert (await ws.receive(timeout=3)).data == "feature_flags"
        assert "Sec-WebSocket-Extensions" not in handshakes[0]
        assert handshakes[0]["Sec-WebSocket-Protocol"] == "comfy"
    asyncio.run(scenario())


def test_proxy_opens_root_page_when_followed_from_another_site():
    from aiohttp import web, ClientSession, CookieJar
    from aiohttp.test_utils import TestServer

    async def scenario():
        async def backend(request):
            # ComfyUI's origin middleware rejects every cross-site request.
            return web.Response(status=403 if request.headers.get("Sec-Fetch-Site") == "cross-site" else 200)

        app = web.Application()
        app.router.add_route("*", "/{path:.*}", backend)
        async with TestServer(app) as upstream:
            config = {"mode": "tunnel", "cookie_secret": "test-cookie-secret"}
            proxy = runtime.proxy.create_proxy(config, str(upstream.make_url("/")).rstrip("/"), secure_cookie=False)
            async with TestServer(proxy) as server:
                async with ClientSession(cookie_jar=CookieJar(unsafe=True)) as client:
                    signed_in(client, server)
                    # A link in Colab's output or a bookmark opened from another page.
                    link = {"Sec-Fetch-Site": "cross-site", "Sec-Fetch-Mode": "navigate", "Sec-Fetch-Dest": "document"}
                    async with client.get(server.make_url("/"), headers=link) as res:
                        assert res.status == 200 and res.url.path_qs == "/"
                    for method, route in (("GET", "/api/manager/reboot"), ("POST", "/")):
                        async with client.request(method, server.make_url(route), headers=link) as res:
                            assert res.status == 403
    asyncio.run(scenario())


@pytest.mark.parametrize("broken,expected", [(None, 0), ("asset", 1), ("api", 1), ("websocket", 1)])
def test_diagnosis_counts_what_blocks_the_frontend_splash(capsys, broken, expected):
    from aiohttp import web
    from aiohttp.test_utils import TestServer

    async def scenario():
        async def backend(request):
            if request.path == "/ws":
                ws = web.WebSocketResponse()
                await ws.prepare(request)
                await ws.send_str(json.dumps({"type": "crash" if broken == "websocket" else "status"}))
                return ws
            if request.path == "/":
                return web.Response(text='<script type="module" src="./assets/index.js"></script>', content_type="text/html")
            if request.path == "/api/extensions":
                return web.json_response(["/extensions/core/node.js"])
            if request.path == "/api/userdata":
                return web.Response(status=404)  # No saved workflows yet.
            if request.path == {"asset": "/assets/index.js", "api": "/api/settings"}.get(broken):
                return web.Response(status=500)
            return web.json_response({})

        app = web.Application()
        app.router.add_route("*", "/{path:.*}", backend)
        async with TestServer(app) as upstream:
            config = {"mode": "tunnel", "cookie_secret": "test-cookie-secret"}
            proxy = runtime.proxy.create_proxy(config, str(upstream.make_url("/")).rstrip("/"), secure_cookie=False)
            async with TestServer(proxy) as server:
                base = str(server.make_url("/")).rstrip("/")
                assert await runtime.diagnosis.probe_frontend(base) == len(runtime.diagnosis.STARTUP_ROUTES) + 1  # No cookie: all 401.
                return await runtime.diagnosis.probe_frontend(base, {"Cookie": "comfy_colab=test-cookie-secret"})
    assert asyncio.run(scenario()) == expected
    report = capsys.readouterr().out
    assert "画面のJS/CSS 2件" in report and "test-cookie-secret" not in report



def test_start_refuses_to_open_a_tunnel_when_the_proxy_is_not_the_one_listening(tmp_path, monkeypatch):
    from types import SimpleNamespace
    spawned = []

    class Process:
        pid = 4242

        def __init__(self, args, **kwargs):
            spawned.append(args[-1])

        def poll(self):
            return 1  # The port was taken: the real proxy exited at once.

    # Whatever took the port answers the way the proxy would.
    monkeypatch.setattr(runtime.paths, "PRIVATE", tmp_path)
    monkeypatch.setattr(runtime.paths, "CONFIG", tmp_path / "session.json")
    monkeypatch.setattr(subprocess, "Popen", Process)
    monkeypatch.setattr(os, "killpg", lambda pid, sig: None, raising=False)
    monkeypatch.setattr(Path, "exists", lambda self: False)
    monkeypatch.setitem(sys.modules, "requests", SimpleNamespace(
        get=lambda url, timeout: SimpleNamespace(ok=True, status_code=401), RequestException=OSError))
    with pytest.raises(RuntimeError, match="認証プロキシが終了しました"):
        runtime.service.start({"drive_folder": "ComfyUI-Colab"}, "tunnel")
    assert spawned == ["proxy"]


def test_saved_apt_packages_are_reported_not_installed():
    saved = {"apt_packages": ["libgl1", "openssh-server", "bad name;rm", 7, "aria2"]}
    assert runtime.dependencies.unlisted_apt_packages(saved, ["aria2"]) == ["libgl1", "openssh-server"]
    assert runtime.dependencies.unlisted_apt_packages({}, []) == [] and runtime.dependencies.unlisted_apt_packages(["not", "a", "dict"], []) == []


def test_displayed_logs_hide_keys_tokens_and_the_tunnel_address():
    log = ("INF |  https://quick-test-tunnel.trycloudflare.com  |\n"
           "GET /?access_key=abc_DEF-123 Authorization: Bearer token.value hf_AbCdEf123")
    shown = runtime.service.redact(log)
    for secret in ("quick-test-tunnel", "abc_DEF-123", "token.value", "hf_AbCdEf123"):
        assert secret not in shown
    assert "trycloudflare.com" in shown and "access_key=[REDACTED]" in shown


def test_proxy_compresses_text_caches_hashed_files_and_rejects_odd_credentials():
    from aiohttp import web, ClientSession, CookieJar
    from aiohttp.test_utils import TestServer

    async def scenario():
        script = ("export const value = 'frontend chunk';\n" * 4000).encode()
        image = bytes(range(256)) * 64

        async def backend(request):
            if request.path.endswith((".png", ".webp")) or request.path == "/view":
                # ComfyUI's own rule: a picture served as a file is good for a day.
                cache = {"Cache-Control": "public, max-age=86400"} if not request.path == "/view" else {}
                return web.Response(body=image, content_type="image/png", headers=cache)
            if request.path.startswith("/api/"):
                return web.json_response({"nodes": ["KSampler"] * 2000})
            return web.Response(body=script, content_type="application/javascript", charset="utf-8",
                                headers={"Cache-Control": "no-store"})

        app = web.Application()
        app.router.add_route("*", "/{path:.*}", backend)
        async with TestServer(app) as upstream:
            config = {"mode": "tunnel", "cookie_secret": "test-cookie-secret"}
            proxy = runtime.proxy.create_proxy(config, str(upstream.make_url("/")).rstrip("/"), secure_cookie=False)
            async with TestServer(proxy) as server:
                async with ClientSession() as stranger:
                    # Anyone can send these; they must be refused, not crash the comparison.
                    async with stranger.get(server.make_url("/"), headers={"Cookie": "comfy_colab=\u00e3\u0081\u0082"}) as res:
                        assert res.status == 401
                async with ClientSession(cookie_jar=CookieJar(unsafe=True), auto_decompress=False) as client:
                    signed_in(client, server)
                    gzip_ok = {"Accept-Encoding": "gzip, br"}
                    async with client.get(server.make_url("/assets/index-CrctFnrp.js"), headers=gzip_ok) as res:
                        packed = await res.read()
                        assert res.headers["Content-Encoding"] == "gzip" and len(packed) < len(script) / 10
                        assert res.headers["Cache-Control"] == "private, max-age=31536000, immutable"
                        import gzip
                        assert gzip.decompress(packed) == script
                    async with client.get(server.make_url("/extensions/core/node.js"), headers=gzip_ok) as res:
                        assert res.headers["Content-Encoding"] == "gzip" and res.headers["Cache-Control"] == "no-store"
                    async with client.get(server.make_url("/api/object_info"), headers=gzip_ok) as res:
                        assert res.headers["Content-Encoding"] == "gzip" and res.headers["Cache-Control"] == "no-store"
                    # Generated images stay byte-exact and private; a client without gzip gets plain text.
                    async with client.get(server.make_url("/api/view/image-AbCdEf12.png"), headers=gzip_ok) as res:
                        assert "Content-Encoding" not in res.headers and await res.read() == image
                        assert res.headers["Cache-Control"] == "no-store"
                    # A template thumbnail is kept by the browser as long as ComfyUI says, and by nothing in between.
                    async with client.get(server.make_url("/templates/default-1.webp"), headers=gzip_ok) as res:
                        assert res.headers["Cache-Control"] == "private, max-age=86400" and await res.read() == image
                    # What is generated is not kept, whatever its address looks like.
                    for route in ("/view?filename=ComfyUI_00001_.png&type=output", "/api/view?filename=x.png", "/api/files/x.png"):
                        async with client.get(server.make_url(route), headers=gzip_ok) as res:
                            assert res.headers["Cache-Control"] == "no-store", route
                    async with client.get(server.make_url("/assets/index-CrctFnrp.js"), headers={"Accept-Encoding": "identity"}) as res:
                        assert "Content-Encoding" not in res.headers and await res.read() == script
                    async with client.head(server.make_url("/assets/index-CrctFnrp.js"), headers=gzip_ok) as res:
                        assert "Content-Encoding" not in res.headers and int(res.headers["Content-Length"]) == len(script)
    asyncio.run(scenario())


@pytest.mark.parametrize("line", ["--extra-index-url https://attacker.example/simple", "-e git+https://example.com/x.git#egg=x",
                                  "package @ file:///content/local", "-r /content/.comfy-private/session.json",
                                  "package==1.0 --hash=sha256:00", "package>=1.0"])
def test_lock_with_pip_options_or_local_paths_is_refused(line):
    with pytest.raises(RuntimeError, match="固定バージョン以外"):
        runtime.dependencies.checked_lock("aiohttp==3.14.4\n" + line + "\n")


def test_lock_accepts_what_pip_freeze_writes_for_pinned_packages():
    text = ("aiohttp==3.14.4\ntorch==2.11.0+cu130\nruamel.yaml==0.18.6\n"
            "segment-anything @ git+https://github.com/facebookresearch/segment-anything.git@6fdee8f\n")
    assert runtime.dependencies.checked_lock(text) == text


def test_cloudflared_is_pinned_and_refused_when_the_download_differs(tmp_path, monkeypatch):
    from types import SimpleNamespace
    requested = []

    class Download:
        ok = True

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def iter_content(self, size):
            yield b"not the published binary"

    def get(url, **kwargs):
        requested.append(url)
        return Download()

    monkeypatch.setattr(runtime.paths, "PRIVATE", tmp_path)
    monkeypatch.setitem(sys.modules, "requests", SimpleNamespace(get=get))
    with pytest.raises(RuntimeError, match="SHA256"):
        runtime.cloudflare.install_cloudflared()
    assert requested == [f"https://github.com/cloudflare/cloudflared/releases/download/{runtime.cloudflare.CLOUDFLARED_VERSION}/cloudflared-linux-amd64"]
    assert not list(tmp_path.iterdir())
    import hashlib
    monkeypatch.setattr(runtime.cloudflare, "CLOUDFLARED_SHA256", hashlib.sha256(b"not the published binary").hexdigest())
    runtime.cloudflare.install_cloudflared()
    assert (tmp_path / "cloudflared").read_bytes() == b"not the published binary"



@pytest.fixture
def storage(tmp_path, monkeypatch):
    monkeypatch.setattr(runtime.paths, "BASE", tmp_path / "session")
    monkeypatch.setattr(runtime.paths, "PRIVATE", tmp_path / "private")
    monkeypatch.setattr(runtime.paths, "DRIVE_MOUNT", runtime.paths.PRIVATE / "drive")
    (runtime.paths.DRIVE_MOUNT / "MyDrive" / "ComfyUI-Colab" / "models").mkdir(parents=True)
    (runtime.paths.BASE / "models").mkdir(parents=True)
    monkeypatch.setattr(runtime.commands, "run", lambda *a, **k: None)
    return {"drive_folder": "ComfyUI-Colab"}


def test_manual_models_refresh_and_manager_downloads_preserve_drive(storage):
    models = runtime.drive.drive_root(storage) / "models"
    (models / "diffusion_models").mkdir()
    manual = models / "diffusion_models/manual.safetensors"
    manual.write_bytes(b"manually uploaded model")
    (models / "incomplete.part").write_bytes(b"partial")
    assert runtime.drive.sync_models(storage) == 1
    local = runtime.paths.BASE / "models/diffusion_models/manual.safetensors"
    assert local.read_bytes() == manual.read_bytes()
    assert not (runtime.paths.BASE / "models/incomplete.part").exists()
    assert runtime.drive.sync_models(storage) == 0
    # A stale local model must not overwrite a user's newer Drive upload.
    manual.write_bytes(b"new manually uploaded model")
    new = runtime.paths.BASE / "models/diffusion_models/manager.safetensors"
    new.write_bytes(b"manager model")
    runtime.drive.save_new_cache_models(storage, force=True)
    assert manual.read_bytes() == b"new manually uploaded model"
    assert (models / "diffusion_models/manager.safetensors").read_bytes() == b"manager model"
    assert runtime.drive.sync_models(storage) == 1
    assert local.read_bytes() == manual.read_bytes()
    manual.unlink()
    runtime.drive.save_new_cache_models(storage, force=True)
    assert not manual.exists()  # A removed Drive model is not resurrected by the cache.


def fake_requests(monkeypatch, responses):
    """Downloads answered from responses, in order: {status, headers, data}, or an exception to raise."""
    import io
    from email.message import Message
    from urllib.error import HTTPError, URLError

    class Response(io.BytesIO):
        def __init__(self, headers, data):
            super().__init__(data)
            self.headers = headers

    class Opener:
        def __init__(self):
            self.calls = []

        def open(self, request, timeout=None):
            self.calls.append((request.full_url, {k.title(): v for k, v in request.header_items()}))
            response = responses.pop(0)
            if isinstance(response, Exception):
                raise response
            headers = Message()
            for name, value in (response.get("headers") or {}).items():
                headers[name] = value
            if response.get("status", 200) != 200:
                raise HTTPError(request.full_url, response["status"], "", headers, io.BytesIO())
            return Response(headers, response.get("data", b"model"))

    opener = Opener()
    monkeypatch.setattr(runtime.fetching, "OPENER", opener)
    import socket
    monkeypatch.setattr(socket, "getaddrinfo", lambda host, *args, **kwargs: [
        (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("10.0.0.7" if host == "internal.example" else "93.184.216.34", 443))])
    return opener, URLError


def test_model_download_redirect_strips_token_and_saves_to_drive(storage, monkeypatch):
    commit = "a" * 40
    opener, _ = fake_requests(monkeypatch, [
        {"status": 302, "headers": {"Location": "https://cdn.example/model?signature=secret", "X-Repo-Commit": commit}},
        {"headers": {"Content-Type": "application/octet-stream"}, "data": b"downloaded model"}])
    import hashlib
    digest = hashlib.sha256(b"downloaded model").hexdigest()
    key, message = runtime.downloads.download(storage, "https://huggingface.co/author/repo/blob/main/model.safetensors",
                                              "diffusion_models", "file.safetensors", "drive", {"HF_TOKEN": "HF_SECRET"})
    assert key == "diffusion_models/file.safetensors" and digest in message
    assert opener.calls[0][1]["Authorization"] == "Bearer HF_SECRET"
    assert "Authorization" not in opener.calls[1][1]
    assert (runtime.drive.drive_root(storage) / "models/diffusion_models/file.safetensors").read_bytes() == b"downloaded model"
    assert (runtime.paths.BASE / "models/diffusion_models/file.safetensors").read_bytes() == b"downloaded model"
    # The ledger keeps the file at the commit it was downloaded at, and the page without any query.
    entry = runtime.ledger.read_ledger(runtime.drive.drive_root(storage) / "model-sources.json")[key]
    assert runtime.ledger.read_ledger(runtime.paths.SHARED / "model-sources.json")[key] == entry
    assert entry["url"] == f"https://huggingface.co/author/repo/resolve/{commit}/model.safetensors"
    assert entry["page"] == "https://huggingface.co/author/repo/blob/main/model.safetensors"
    assert entry["sha256"] == digest and entry["size"] == len(b"downloaded model")


def test_model_download_never_overwrites_and_leaves_no_partial_file(storage, monkeypatch):
    models = runtime.drive.drive_root(storage) / "models"
    (models / "loras").mkdir()
    (models / "loras/file.safetensors").write_bytes(b"existing model")
    opener, _ = fake_requests(monkeypatch, [{"data": b"new"}])
    with pytest.raises(FileExistsError):
        runtime.downloads.download(storage, "https://civitai.com/api/download/models/1", "loras", "file.safetensors", "drive")
    assert not opener.calls  # Refused before anything is downloaded.
    assert (models / "loras/file.safetensors").read_bytes() == b"existing model"
    fake_requests(monkeypatch, [{"data": b""}])
    with pytest.raises(RuntimeError):
        runtime.downloads.download(storage, "https://civitai.com/api/download/models/1", "loras", "empty.safetensors", "ledger")
    assert not [p for p in (runtime.paths.BASE / "models").rglob("*") if p.is_file()]


def test_model_download_failure_hides_signed_url(storage, monkeypatch):
    responses = []
    opener, error = fake_requests(monkeypatch, responses)
    responses.append(error("https://cdn.example/?signature=SECRET"))
    with pytest.raises(RuntimeError) as exc:
        runtime.downloads.download(storage, "https://civitai.com/api/download/models/1", "loras", "file.safetensors", "drive")
    assert "SECRET" not in str(exc.value) and exc.value.__suppress_context__


def test_model_download_asks_for_a_token_only_when_none_was_given(storage, monkeypatch):
    fake_requests(monkeypatch, [{"status": 401}])
    with pytest.raises(RuntimeError, match="CIVITAI_TOKEN"):
        runtime.downloads.download(storage, "https://civitai.com/api/download/models/1", "loras", "file.safetensors", "drive")
    fake_requests(monkeypatch, [{"status": 401}])
    with pytest.raises(RuntimeError) as exc:
        runtime.downloads.download(storage, "https://civitai.com/api/download/models/1", "loras", "file.safetensors", "drive",
                                   {"CIVITAI_TOKEN": "given"})
    assert "CIVITAI_TOKEN" not in str(exc.value) and "given" not in str(exc.value)


@pytest.mark.parametrize("url", ["http://cdn.example/model", "https://127.0.0.1/model", "https://169.254.169.254/key",
                                 "https://u:secret@cdn.example/model", "https://internal.example/model"])
def test_reject_unsafe_redirects(storage, monkeypatch, url):
    opener, _ = fake_requests(monkeypatch, [{"status": 302, "headers": {"Location": url}}])
    with pytest.raises(ValueError):
        runtime.downloads.download(storage, "https://civitai.com/api/download/models/1", "loras", "file.safetensors", "drive",
                                   {"CIVITAI_TOKEN": "secret"})
    assert len(opener.calls) == 1
    assert not [p for p in (runtime.paths.BASE / "models").rglob("*") if p.is_file()]


def test_root_application_process_preserves_gpu_settings_without_credentials(monkeypatch):
    from types import SimpleNamespace
    captured = {}
    monkeypatch.setenv("HF_TOKEN", "secret")
    monkeypatch.setenv("TBE_EPHEM_CREDS_ADDR", "secret-service")
    monkeypatch.setenv("LD_LIBRARY_PATH", "/usr/lib64-nvidia:/usr/local/cuda/lib64")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    monkeypatch.setenv("NVIDIA_DRIVER_CAPABILITIES", "compute,utility")
    def fake_run(args, **kwargs):
        captured.update(kwargs)
        captured["args"] = args
        return SimpleNamespace(returncode=0, stdout="", stderr="")
    monkeypatch.setattr(subprocess, "run", fake_run)
    runtime.commands.run(["python", "node_install.py"], app=True)
    assert "HF_TOKEN" not in captured["env"] and "TBE_EPHEM_CREDS_ADDR" not in captured["env"]
    assert captured["args"] == ["python", "node_install.py"]
    assert captured["env"]["LD_LIBRARY_PATH"] == "/usr/lib64-nvidia:/usr/local/cuda/lib64"
    assert captured["env"]["CUDA_VISIBLE_DEVICES"] == "0"
    assert captured["env"]["NVIDIA_DRIVER_CAPABILITIES"] == "compute,utility"
    assert captured["env"]["HOME"] == str(runtime.paths.BASE / "home")


def test_backend_listens_on_loopback_only():
    command = runtime.service.backend_command({})
    # ComfyUI starts through the launcher that adds the ledger and model fetching, and runs main.py itself.
    assert command[:2] == [str(runtime.paths.BASE / ".venv/bin/python"), str(ROOT / "runtime/model_hooks.py")]
    assert command[command.index("--listen") + 1] == "127.0.0.1"
    environment = runtime.service.backend_environment({"model_access": "fetch"})
    assert environment["COMFY_COLAB_MAIN"] == str(runtime.paths.BASE / "environment/ComfyUI/main.py")
    assert environment["COMFY_COLAB_DRIVE_MODELS"] == str(runtime.paths.DRIVE_MODELS)
    assert environment["COMFY_COLAB_LEDGER"] == str(runtime.paths.SHARED / "model-sources.json")
    assert runtime.service.backend_environment({"model_access": "copy"})["COMFY_COLAB_DRIVE_MODELS"] == ""
    assert "HF_TOKEN" not in environment


def test_comfyui_is_told_to_use_sage_attention_only_where_setup_enabled_it():
    assert runtime.service.backend_command({"sage_attention": True})[-1] == "--use-sage-attention"
    assert "--use-sage-attention" not in runtime.service.backend_command({"sage_attention": False})
    # A runtime set up before the option existed has no package: ComfyUI would exit at start.
    assert "--use-sage-attention" not in runtime.service.backend_command({"checkpoint_seconds": 120})


def test_sage_attention_is_installed_when_absent_and_tried_before_it_is_enabled(monkeypatch, capsys):
    py = str(runtime.paths.BASE / ".venv/bin/python")
    calls, state = [], {"present": "False\n", "probe_fails": False}
    def run(args, **kwargs):
        args = list(map(str, args))
        calls.append(args)
        assert kwargs.get("app")  # Never as root: the package and the probe are the application's.
        if "find_spec('sageattention')" in args[-1]:
            return state["present"]
        if args[-1] == runtime.dependencies.SAGE_ATTENTION_PROBE and state["probe_fails"]:
            raise RuntimeError("python exited with 1")
    monkeypatch.setattr(runtime.commands, "run", run)
    install = [py, "-m", "uv", "pip", "install", "--python", py, "sageattention==1.0.6"]
    probe = [py, "-c", runtime.dependencies.SAGE_ATTENTION_PROBE]
    assert runtime.dependencies.prepare_sage_attention() is True
    assert calls[1:] == [install, probe]
    assert runtime.messages.t("setup.sage_enabled") in capsys.readouterr().out
    # A restored environment that has it keeps its version, whichever that is.
    calls.clear()
    state["present"] = "True\n"
    assert runtime.dependencies.prepare_sage_attention() is True
    assert calls[1:] == [probe]
    # It cannot run here (no compiler, an unsupported GPU): setup goes on, ComfyUI starts without it.
    state["probe_fails"] = True
    assert runtime.dependencies.prepare_sage_attention() is False
    assert runtime.messages.t("setup.sage_unavailable") in capsys.readouterr().out
    compile(runtime.dependencies.SAGE_ATTENTION_PROBE, "probe", "exec")


def test_comfyui_gets_the_extra_arguments_last_and_never_those_the_notebook_sets():
    extra = runtime.installation.checked_extra_arguments("--fast fp16_accumulation --preview-method 'auto'")
    assert extra == ["--fast", "fp16_accumulation", "--preview-method", "auto"]
    # --fast takes every word after it that is not an option, so nothing may follow the extra arguments.
    assert runtime.service.backend_command({"sage_attention": True, "extra_args": extra})[-5:] == [
        "--use-sage-attention", *extra]
    assert "--fast" not in runtime.service.backend_command({"checkpoint_seconds": 120})
    # Given twice, SageAttention is asked for once.
    assert runtime.service.backend_command({"sage_attention": True, "extra_args": ["--use-sage-attention"]}).count(
        "--use-sage-attention") == 1
    for reserved in ("--listen 0.0.0.0", "--port=9000", "--output-directory /tmp", "--extra-model-paths-config x.yaml"):
        with pytest.raises(ValueError):
            runtime.installation.checked_extra_arguments(reserved)
    with pytest.raises(ValueError):
        runtime.installation.checked_extra_arguments("--fast 'unclosed")


def test_notebook_settings_match_the_cli_and_reach_setup():
    settings, setup = notebook_cell("DRIVE_FOLDER_NAME"), notebook_cell("runtime.setup(")
    for line in ('COMFY_REF = "latest" #@param {type:"string"}', 'MODEL_ACCESS = "fetch" #@param ["fetch", "copy"]',
                 'MODEL_SOURCE = "drive" #@param ["drive", "url"]', 'USE_DRIVE_API = True #@param {type:"boolean"}',
                 'USE_SAGE_ATTENTION = True #@param {type:"boolean"}', 'COMFY_EXTRA_ARGS = "" #@param {type:"string"}',
                 'USE_DOWNLOAD_TOKENS = False #@param {type:"boolean"}'):
        assert line in settings
    assert "FP16" not in settings
    assert ("model_access=MODEL_ACCESS, model_source=MODEL_SOURCE" in setup
            and "drive_api=USE_DRIVE_API, sage_attention=USE_SAGE_ATTENTION, extra_args=COMFY_EXTRA_ARGS" in setup)


def as_colab_root(monkeypatch):
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(os, "geteuid", lambda: 0, raising=False)


def test_application_commands_drop_root_and_cannot_regain_it(monkeypatch):
    from types import SimpleNamespace
    captured = {}
    as_colab_root(monkeypatch)
    monkeypatch.setattr(subprocess, "run", lambda args, **kw: captured.update(args=args) or SimpleNamespace(
        returncode=0, stdout="", stderr=""))
    monkeypatch.setattr(runtime.commands, "bounded", lambda args, **kw: captured.update(args=args, **kw) or (0, b"", b""))
    runtime.commands.run(["python", "-m", "pip", "install", "-r", "requirements.txt"], app=True, capture=True)
    assert captured["timeout"] > 0 and captured["limit"] > 0  # Root never waits on it without bound.
    prefix = captured["args"][:captured["args"].index("--") + 1]
    # Looked up while still root, with a PATH whose first directory the application user can write.
    assert prefix[0] == "/usr/bin/setpriv" and "--no-new-privs" in prefix and "--init-groups" in prefix
    assert prefix[prefix.index("--reuid") + 1] == prefix[prefix.index("--regid") + 1] == runtime.commands.APP_USER != "root"
    assert captured["args"][len(prefix):] == ["python", "-m", "pip", "install", "-r", "requirements.txt"]
    runtime.commands.run(["apt-get", "update"], capture=True)
    assert captured["args"] == ["apt-get", "update"]


def test_root_touches_the_application_tree_only_as_the_application_user(monkeypatch, tmp_path):
    from types import SimpleNamespace
    calls = []
    as_colab_root(monkeypatch)
    monkeypatch.setattr(runtime.paths, "BASE", tmp_path / "session")

    def observed(args, **kwargs):
        calls.append((args, kwargs))
        return 0, b"content", b""
    monkeypatch.setattr(runtime.commands, "bounded", observed)
    monkeypatch.setenv("HF_TOKEN", "secret")
    assert runtime.app_tree.app_action("get", "models/vae/model.safetensors") == b"content"
    args, kwargs = calls[0]
    assert args[0] == "/usr/bin/setpriv" and "--no-new-privs" in args
    assert args[args.index("--") + 1:] == [sys.executable, "-m", "runtime", "app", str(tmp_path / "session"), "get",
                                           "models/vae/model.safetensors"]
    # python -m imports from its working directory first: the package's own, never the application's tree.
    assert kwargs["cwd"] == runtime.commands.OWN_DIRECTORY == ROOT
    assert "HF_TOKEN" not in kwargs["env"] and kwargs["timeout"] > 0 and kwargs["limit"] > 0
    monkeypatch.setattr(runtime.commands, "bounded", lambda args, **kwargs: (_ for _ in ()).throw(RuntimeError("時間内に終わりませんでした")))
    with pytest.raises(RuntimeError, match="archive に失敗しました: 時間内"):
        runtime.app_tree.app_action("archive")


def test_put_refuses_to_leave_the_application_tree(storage):
    outside = runtime.paths.PRIVATE / "session.json"
    for relative in ("../private/session.json", "/etc/ld.so.preload"):
        with pytest.raises(ValueError):
            runtime.app_tree.app_action("put", relative, stdin=b"overwritten")
    assert not outside.exists()
    runtime.app_tree.app_action("put", "models/vae/model.safetensors", 1_700_000_000_000_000_000, stdin=b"weights")
    saved = runtime.paths.BASE / "models/vae/model.safetensors"
    assert saved.read_bytes() == b"weights" and int(saved.stat().st_mtime) == 1_700_000_000
    assert runtime.app_tree.app_action("get", "models/vae/model.safetensors") == b"weights"


def test_venv_failure_displays_stdout_and_stderr(monkeypatch, capsys):
    from types import SimpleNamespace
    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: SimpleNamespace(
        returncode=1, stdout="ensurepip is not available", stderr="venv diagnostic"))
    with pytest.raises(RuntimeError, match="終了コード 1"):
        runtime.commands.run(["python", "-m", "venv", "local-venv"], app=True, capture=True)
    output = capsys.readouterr().out
    assert "ensurepip is not available" in output and "venv diagnostic" in output


def test_existing_ensurepip_needs_no_apt_install(monkeypatch):
    import importlib.util
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: object())
    def unexpected_install(*args, **kwargs):
        raise AssertionError("APT should not run when ensurepip is available")
    monkeypatch.setattr(runtime.commands, "run", unexpected_install)
    runtime.dependencies.ensure_venv_support()


@pytest.mark.parametrize("minor", [12, 13])
def test_missing_ensurepip_installs_matching_python_package(monkeypatch, minor):
    import importlib.util
    from types import SimpleNamespace
    installed = []
    with monkeypatch.context() as scoped:
        scoped.setattr(sys, "version_info", SimpleNamespace(major=3, minor=minor))
        scoped.setattr(importlib.util, "find_spec", lambda name: object() if installed else None)
        scoped.setattr(runtime.commands, "run", lambda args: installed.append(args))
        scoped.setattr(runtime.dependencies, "installed_apt_packages", lambda: {"git"})
        scoped.setattr(runtime.dependencies, "APT_INDEX_REFRESHED", [])
        runtime.dependencies.ensure_venv_support()
    assert installed == [["apt-get", "update", "-qq"], ["apt-get", "install", "-y", "-qq", f"python3.{minor}-venv"]]


def test_ensurepip_still_missing_after_install_stops_setup(monkeypatch):
    import importlib.util
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: None)
    monkeypatch.setattr(runtime.commands, "run", lambda args: None)
    with pytest.raises(RuntimeError, match="インストール後も"):
        runtime.dependencies.ensure_venv_support()


def test_venv_package_install_failure_has_actionable_error(monkeypatch):
    import importlib.util
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: None)
    def failed_install(args):
        raise RuntimeError("APT failed")
    monkeypatch.setattr(runtime.commands, "run", failed_install)
    with pytest.raises(RuntimeError, match="apt-cache policy"):
        runtime.dependencies.ensure_venv_support()


def test_uncaptured_pip_failure_keeps_full_diagnostics(monkeypatch, capsys):
    from types import SimpleNamespace
    def failed_run(args, **kwargs):
        assert kwargs["capture_output"] is True
        return SimpleNamespace(returncode=1, stdout="FIRST DIAGNOSTIC\n" + "x" * 5000,
                               stderr="ERROR: incompatible Python version")
    monkeypatch.setattr(subprocess, "run", failed_run)
    with pytest.raises(RuntimeError, match="python -m pip install"):
        runtime.commands.run(["python", "-m", "pip", "install", "-r", "requirements.txt"], app=True)
    output = capsys.readouterr().out
    assert "FIRST DIAGNOSTIC" in output and "ERROR: incompatible Python version" in output


def test_root_command_failure_also_displays_diagnostics(monkeypatch, capsys):
    from types import SimpleNamespace
    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: SimpleNamespace(
        returncode=1, stdout="APT explanation", stderr="package not found"))
    with pytest.raises(RuntimeError, match="apt-get が終了コード 1"):
        runtime.commands.run(["apt-get", "install", "python3.13-venv"], capture=True)
    output = capsys.readouterr().out
    assert "APT explanation" in output and "package not found" in output


def test_successful_captured_command_returns_output_without_printing(monkeypatch, capsys):
    from types import SimpleNamespace
    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: SimpleNamespace(
        returncode=0, stdout="package==1.0\n", stderr=""))
    assert runtime.commands.run(["python", "-m", "pip", "freeze"], app=True, capture=True) == "package==1.0\n"
    assert capsys.readouterr().out == ""


def test_supervisor_preserves_driver_settings_without_notebook_credentials(tmp_path, monkeypatch):
    from types import SimpleNamespace
    captured = {}
    class SpawnObserved(Exception):
        pass
    monkeypatch.setattr(runtime.paths, "PRIVATE", tmp_path)
    monkeypatch.setenv("LD_LIBRARY_PATH", "/usr/lib64-nvidia")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    monkeypatch.setenv("HF_TOKEN", "secret")
    monkeypatch.setenv("TBE_EPHEM_CREDS_ADDR", "secret-service")
    monkeypatch.setattr(threading, "Thread", lambda **kw: SimpleNamespace(start=lambda: None))
    def observed_spawn(args, **kwargs):
        captured.update(kwargs, args=args)
        raise SpawnObserved()
    monkeypatch.setattr(subprocess, "Popen", observed_spawn)
    with pytest.raises(SpawnObserved):
        runtime.service.supervise({"checkpoint_seconds": 120})
    assert captured["env"]["LD_LIBRARY_PATH"] == "/usr/lib64-nvidia"
    assert captured["env"]["CUDA_VISIBLE_DEVICES"] == "0"
    assert captured["env"]["VIRTUAL_ENV"] == str(runtime.paths.BASE / ".venv")
    assert "HF_TOKEN" not in captured["env"] and "TBE_EPHEM_CREDS_ADDR" not in captured["env"]
    as_colab_root(monkeypatch)
    with pytest.raises(SpawnObserved):
        runtime.service.supervise({"checkpoint_seconds": 120, "sage_attention": True})
    command = runtime.service.backend_command({"sage_attention": True})
    assert captured["args"][0] == "/usr/bin/setpriv" and captured["args"][-len(command):] == command


def test_application_library_path_never_includes_the_current_directory(monkeypatch):
    # The loader reads an empty or relative entry as the current directory, which root
    # enters (the application's own tree) before it starts the privilege-dropping program.
    monkeypatch.setenv("LD_LIBRARY_PATH", ":/usr/lib64-nvidia::relative/lib:.:/usr/local/cuda/lib64:")
    assert runtime.commands.application_environment()["LD_LIBRARY_PATH"] == "/usr/lib64-nvidia:/usr/local/cuda/lib64"


def test_apt_runs_only_for_missing_packages_and_refreshes_the_index_once(monkeypatch):
    from types import SimpleNamespace
    calls = []
    # Ubuntu 24.04: libglib2.0-0 exists only as a name libglib2.0-0t64 provides; libgl1 was removed.
    listing = ("ii \tgit\t\n"
               "ii \tffmpeg\t\n"
               "ii \tlibglib2.0-0t64\tlibglib2.0-0 (= 2.80.0-6ubuntu3.4), libglib2.0-0-abi\n"
               "rc \tlibgl1\t\n")
    monkeypatch.setattr(subprocess, "run", lambda args, **kw: SimpleNamespace(stdout=listing))
    monkeypatch.setattr(runtime.commands, "run", lambda args: calls.append(args))
    monkeypatch.setattr(runtime.dependencies, "APT_INDEX_REFRESHED", [])
    assert runtime.dependencies.installed_apt_packages() == {"git", "ffmpeg", "libglib2.0-0t64", "libglib2.0-0", "libglib2.0-0-abi"}
    runtime.dependencies.apt_install(["git", "ffmpeg", "libglib2.0-0"])
    assert calls == []  # Nothing missing: not even the index refresh.
    runtime.dependencies.apt_install(["git", "libgl1"])
    runtime.dependencies.apt_install(["aria2"])
    assert calls == [["apt-get", "update", "-qq"], ["apt-get", "install", "-y", "-qq", "libgl1"],
                     ["apt-get", "install", "-y", "-qq", "aria2"]]


def test_application_pip_ignores_the_global_configuration():
    # Colab's pip.conf logs to a root-only file; unprivileged pip would fail on every record.
    assert runtime.commands.application_environment()["PIP_CONFIG_FILE"] == "/dev/null"


def test_environment_installs_go_through_uv_with_pip_compatible_index_lookup(monkeypatch, capsys):
    from types import SimpleNamespace
    calls = []
    monkeypatch.setattr(subprocess, "run", lambda args, **kw: calls.append(args) or SimpleNamespace(
        returncode=0, stdout="", stderr=""))
    py = str(runtime.paths.BASE / ".venv/bin/python")
    runtime.dependencies.install_packages("--index-strategy", "unsafe-best-match", "--extra-index-url",
                             "https://download.pytorch.org/whl/cu130", "-r", "requirements.lock.txt")
    assert calls == [[py, "-m", "uv", "pip", "install", "--python", py, "--index-strategy", "unsafe-best-match",
                      "--extra-index-url", "https://download.pytorch.org/whl/cu130", "-r", "requirements.lock.txt"]]
    assert "実行中: python -m uv pip install" in capsys.readouterr().out


@pytest.mark.parametrize("pasted,download,name", [
    ("https://huggingface.co/author/repo/blob/main/split_files/vae/model.safetensors",
     "https://huggingface.co/author/repo/resolve/main/split_files/vae/model.safetensors", "model.safetensors"),
    ("https://huggingface.co/author/repo/resolve/refs%2Fpr%2F2/model%20v2.safetensors?download=true",
     "https://huggingface.co/author/repo/resolve/refs%2Fpr%2F2/model%20v2.safetensors", "model v2.safetensors"),
    (" https://civitai.com/models/12345/some-model?modelVersionId=67890 ",
     "https://civitai.com/api/download/models/67890", ""),
    ("https://civitai.com/api/download/models/67890?type=Model&format=SafeTensor&token=SECRET",
     "https://civitai.com/api/download/models/67890", ""),
])
def test_model_links_pasted_from_a_browser(pasted, download, name):
    token = "CIVITAI_TOKEN" if "civitai" in download else "HF_TOKEN"
    assert runtime.downloads.parse_model_url(pasted) == (download, name, token)


@pytest.mark.parametrize("pasted", [
    "https://huggingface.co/author/repo", "https://huggingface.co/author/repo/tree/main",
    "https://civitai.com/models/12345/some-model", "https://civitai.com/api/download/models/abc",
    "http://huggingface.co/author/repo/blob/main/model.safetensors",
    "https://huggingface.co.attacker.example/author/repo/blob/main/model.safetensors",
    "https://example.com/model.safetensors", ""])
def test_unusable_model_links_are_explained_not_downloaded(pasted):
    with pytest.raises(ValueError):
        runtime.downloads.parse_model_url(pasted)


def test_token_secret_follows_the_site_of_the_link():
    assert runtime.downloads.model_token_name("https://civitai.com/models/1?modelVersionId=2") == "CIVITAI_TOKEN"
    assert runtime.downloads.model_token_name("https://huggingface.co/a/b/blob/main/c.safetensors") == "HF_TOKEN"


def test_pasted_link_downloads_into_the_chosen_folder(storage, monkeypatch):
    fake_requests(monkeypatch, [{"data": b"hf model"}])
    runtime.downloads.fetch_model(storage, "https://huggingface.co/author/repo/blob/main/split/model.safetensors", "vae")
    assert (runtime.drive.drive_root(storage) / "models/vae/model.safetensors").read_bytes() == b"hf model"
    assert (runtime.paths.BASE / "models/vae/model.safetensors").read_bytes() == b"hf model"
    session, _ = fake_requests(monkeypatch, [{"data": b"renamed"}])
    runtime.downloads.fetch_model(storage, "https://huggingface.co/author/repo/blob/main/split/model.safetensors", " loras/ ", "mine.safetensors")
    assert (runtime.drive.drive_root(storage) / "models/loras/mine.safetensors").read_bytes() == b"renamed"
    with pytest.raises(ValueError):
        runtime.downloads.fetch_model(storage, "https://huggingface.co/author/repo/blob/main/model.safetensors", "../outside")
    with pytest.raises(ValueError):
        runtime.downloads.fetch_model(storage, "https://huggingface.co/author/repo/blob/main/model.safetensors", "vae", "sub/name.safetensors")


def test_civitai_download_takes_the_served_file_name_but_never_a_path(storage, monkeypatch):
    models = runtime.drive.drive_root(storage) / "models"
    served = {"Content-Type": "application/octet-stream",
              "Content-Disposition": 'attachment; filename="styleLora_v2.safetensors"'}
    fake_requests(monkeypatch, [{"status": 307, "headers": {"Location": "https://cdn.example/signed?key=secret"}},
                                {"headers": served, "data": b"lora"}])
    runtime.downloads.fetch_model(storage, "https://civitai.com/models/1/name?modelVersionId=22", "loras")
    assert (models / "loras/styleLora_v2.safetensors").read_bytes() == b"lora"
    fake_requests(monkeypatch, [{"headers": served, "data": b"again"}])
    with pytest.raises(FileExistsError):
        runtime.downloads.fetch_model(storage, "https://civitai.com/api/download/models/22", "loras")
    assert (models / "loras/styleLora_v2.safetensors").read_bytes() == b"lora"
    for header in ('attachment; filename="../../environment/latest.json"', "attachment", 'attachment; filename=".hidden"'):
        fake_requests(monkeypatch, [{"headers": {"Content-Disposition": header}, "data": b"x"}])
        try:
            runtime.downloads.fetch_model(storage, "https://civitai.com/api/download/models/33", "loras")
        except RuntimeError as failure:
            assert "ファイル名を取得できません" in str(failure)
    assert sorted(p.name for p in models.rglob("*") if p.is_file()) == ["latest.json", "styleLora_v2.safetensors"]
    assert (models / "loras/latest.json").read_bytes() == b"x"  # Only the last path component is ever used.
    assert not list(models.rglob("*.part"))


def test_empty_placeholder_files_are_not_treated_as_models(storage):
    models = runtime.drive.drive_root(storage) / "models"
    (models / "checkpoints").mkdir()
    (models / "checkpoints/put_checkpoints_here").write_bytes(b"")
    (runtime.paths.BASE / "models/vae").mkdir(parents=True)
    (runtime.paths.BASE / "models/vae/put_vae_here").write_bytes(b"")
    assert runtime.drive.sync_models(storage) == 0
    runtime.drive.save_new_cache_models(storage, force=True)
    assert not (models / "vae/put_vae_here").exists() and not (runtime.paths.BASE / "models/checkpoints/put_checkpoints_here").exists()


def test_virtual_environment_needs_nothing_from_apt(monkeypatch):
    calls = []
    monkeypatch.setattr(runtime.commands, "run", lambda args, **kw: calls.append(list(map(str, args))))
    monkeypatch.setattr(runtime.dependencies, "apt_install", lambda packages: calls.append(["apt", *packages]))
    py = str(runtime.paths.BASE / ".venv/bin/python")
    assert str(runtime.dependencies.create_venv()) == py
    # The notebook's pip installs pip and uv into the new environment; apt would replace
    # the interpreter the running kernel was started from.
    assert calls == [[sys.executable, "-m", "venv", "--without-pip", str(runtime.paths.BASE / ".venv")],
                     [sys.executable, "-m", "pip", "--python", py, "install", "pip", "uv"]]


def notebook_cell(marker, language="JP"):
    import build_notebook
    return next(cell["source"] for cell in build_notebook.build(language)["cells"] if marker in cell["source"])


def test_cell_6_4_waits_while_comfyui_runs_and_leaves_it_running_when_interrupted(tmp_path, monkeypatch, capsys):
    t = runtime.messages.t
    monkeypatch.setattr(runtime.paths, "PRIVATE", tmp_path)
    monkeypatch.setattr(runtime.service, "KEEP_RUNNING_SECONDS", 0)
    # Not started: nothing to wait for.
    runtime.service.keep_running(show=lambda text: pytest.fail("nothing runs, nothing to show"))
    assert t("keep.not_running") in capsys.readouterr().out
    running = tmp_path / "processes.json"
    running.write_text("{}")
    shown = []

    def stopped_meanwhile(text):  # Cell 10 or the stop button on ComfyUI's page.
        shown.append(text)
        running.unlink()
    runtime.service.keep_running(show=stopped_meanwhile)
    assert len(shown) == 1 and t("keep.stopped") in capsys.readouterr().out
    # Colab's stop button for the cell: the wait ends without an error, and ComfyUI is left alone.
    running.write_text("{}")

    def interrupted(text):
        raise KeyboardInterrupt
    runtime.service.keep_running(show=interrupted)
    assert running.exists() and t("keep.interrupted") in capsys.readouterr().out


def test_cell_6_4_shows_how_long_comfyui_has_run_and_when_it_last_saved(tmp_path, monkeypatch):
    t = runtime.messages.t
    monkeypatch.setattr(runtime.paths, "PRIVATE", tmp_path)
    running, status = tmp_path / "processes.json", tmp_path / "checkpoint-status.json"
    running.write_text("{}")
    now = time.time()
    os.utime(running, (now - 3725, now - 3725))
    assert runtime.service.keep_running_status(running) == t("keep.status", running="1:02", saved=t("keep.saved_none"))
    status.write_text(json.dumps({"ok": True, "saved_at": "2026-10-14T00:00:00Z"}))
    os.utime(status, (now - 300, now - 300))
    assert runtime.service.keep_running_status(running) == t("keep.status", running="1:02",
                                                              saved=t("keep.saved_minutes", minutes=5))
    status.write_text(json.dumps({"ok": False, "error": "Drive is gone"}))
    assert runtime.service.keep_running_status(running) == t("keep.status", running="1:02", saved=t("keep.saved_failed"))


@pytest.mark.parametrize("language", ["JP", "EN"])
def test_notebook_offers_cell_6_4_right_after_the_ways_to_start(language):
    import build_notebook
    titles = [cell["source"].splitlines()[0] for cell in build_notebook.build(language)["cells"] if cell["cell_type"] == "code"]
    after = [title.split()[1] for title in titles[titles.index(next(t for t in titles if t.startswith("#@title 6-3."))):][:3]]
    assert after == ["6-3.", "6-4.", "7."]
    cell = notebook_cell("#@title 6-4.", language)
    assert cell.rstrip().endswith("runtime.keep_running()") and "#@param" not in cell  # Nothing to set: run it and leave it.
    # 6-1 to 6-3 go on waiting by themselves once ComfyUI has started; 6-4 picks the wait up again.
    for title in ("#@title 6-1.", "#@title 6-2.", "#@title 6-3."):
        assert notebook_cell(title, language).rstrip().endswith("runtime.keep_running()")


def test_update_check_shows_the_newest_release_and_latest_is_resolved_the_same_way(monkeypatch, capsys):
    import build_notebook
    import subprocess
    from types import SimpleNamespace
    listing = "".join(f"{index:040x}\trefs/tags/{tag}\n" for index, tag in enumerate(
        ["latest", "v0.9.2", "v0.39.2", "v0.39.10", "v0.40.0-rc1", "v0.4.0", "v0.39.9"]))
    calls = []
    monkeypatch.setattr(subprocess, "run", lambda args, **kw: calls.append(args) or SimpleNamespace(returncode=0, stdout=listing))
    check, settings = notebook_cell("ls-remote"), notebook_cell("DRIVE_FOLDER_NAME")
    assert check.startswith("#@title 0. ") and settings.startswith("#@title 1. ")
    cells = [cell["source"] for cell in build_notebook.build("JP")["cells"]]
    assert cells.index(check) + 1 == cells.index(settings)  # Above the settings, and before the runtime exists.
    assert "runtime." not in check and "COMFY_REF" not in check.split("\n", 2)[2]
    names = {}
    exec(check, names)
    assert calls[0][:2] == ["git", "ls-remote"] and "https://github.com/Comfy-Org/ComfyUI.git" in calls[0]
    # Numbers are compared as numbers; names that are not plain releases are ignored.
    assert "v0.39.10" in capsys.readouterr().out
    exec(settings, names)
    assert names["COMFY_REF"] == "latest"
    # Setup and the update take "latest" as the same release.
    assert runtime.installation.checked_ref("latest") == "v0.39.10"
    assert runtime.installation.checked_ref("v0.3.60") == "v0.3.60"
    with pytest.raises(ValueError):
        runtime.installation.checked_ref("--upload-pack=x")
    monkeypatch.setattr(subprocess, "run", lambda args, **kw: SimpleNamespace(returncode=128, stdout=""))
    with pytest.raises(RuntimeError, match="最新リリースを取得できませんでした"):
        exec(check, names)
    with pytest.raises(RuntimeError):
        runtime.installation.checked_ref("latest")
    update = notebook_cell("UPDATE_COMFYUI_NOW")
    assert update.startswith("#@title 11. ") and "runtime.update_comfyui(config, COMFY_REF)" in update


class FakeEnvironment:
    """ComfyUI's repository and virtual environment as update_comfyui sees them through run()."""
    OLD, NEW = "a" * 40, "b" * 40
    BASE_PACKAGES = "comfyui-frontend-package==1.0\ncustom-node-dependency==2.0\ntorch==2.9.0+cu130\n"

    def __init__(self, fail=()):
        self.head, self.fail, self.calls, self.saves = self.OLD, set(fail), [], 0
        self.packages = self.BASE_PACKAGES
        self.files = {"environment/runtime.json": json.dumps({"torch_index_url": "https://download.pytorch.org/whl/cu130"})}

    def run(self, args, **kwargs):
        args = list(map(str, args))
        assert kwargs.get("app"), args  # Nothing here runs as root.
        if args[0] == "git":
            self.calls.append(" ".join(args[:2]))
            if args[1] == "fetch":
                return ""
            if args[1] == "describe":
                return {self.OLD: "v0.39.0", self.NEW: "v0.39.2"}[self.head] + "\n"
            if args[1] == "rev-parse":
                known = {"HEAD^{commit}": self.head, "refs/tags/v0.39.2^{commit}": self.NEW, "refs/tags/v0.39.0^{commit}": self.OLD}
                if args[-1] not in known:
                    raise RuntimeError("unknown revision")
                return known[args[-1]] + "\n"
            if args[1] == "checkout":
                assert args[2:4] == ["--force", "--detach"]
                self.head = args[4]
                return ""
        if "freeze" in args:
            return self.packages
        if "check" in args:
            self.calls.append("pip check")
            if "check" in self.fail:
                raise RuntimeError("custom-node-dependency 2.0 has requirement numpy<2")
            return None
        if "uninstall" in args:
            self.calls.append("uninstall " + " ".join(args[args.index("--python") + 2:]))
            self.packages = self.BASE_PACKAGES
            return None
        if "install" in args:
            from_lock = any(arg.endswith("requirements.lock.txt") for arg in args)
            self.calls.append("install lock" if from_lock else "install requirements")
            if ("undo" if from_lock else "install") in self.fail:
                raise RuntimeError("network unreachable")
            if from_lock:
                self.packages = self.packages.replace("==1.5", "==1.0")
            else:
                assert self.head == self.NEW  # The requirements read are the new version's.
                self.packages = self.BASE_PACKAGES.replace("==1.0", "==1.5") + "new-dependency==0.1\n"
            return None
        raise AssertionError(args)

    def app_action(self, action, *args, stdin=None, **kwargs):
        if action == "prepare":
            self.calls.append("prepare")
        elif action == "put":
            self.files[args[0]] = stdin.decode()
        elif action == "get":
            return self.files[args[0]].encode()
        return b""

    def checkpoint(self, config, force=False):
        runtime.environment.refuse_unfinished_update()
        self.saves += 1


@pytest.fixture
def updatable(storage, monkeypatch):
    def environment(fail=()):
        fake = FakeEnvironment(fail)
        monkeypatch.setattr(runtime.commands, "run", fake.run)
        monkeypatch.setattr(runtime.app_tree, "app_action", fake.app_action)
        monkeypatch.setattr(runtime.environment, "checkpoint", fake.checkpoint)
        return fake
    (runtime.paths.BASE / "environment/ComfyUI").mkdir(parents=True)
    (runtime.paths.BASE / "environment/ComfyUI/requirements.txt").write_text("")
    return storage, environment


def test_update_moves_comfyui_to_the_requested_version_and_saves_it(updatable, capsys):
    config, environment = updatable
    fake = environment()
    assert runtime.installation.update_comfyui(config, "v0.39.2") is True
    assert fake.head == fake.NEW and fake.saves == 1
    assert fake.calls == ["git fetch", "git rev-parse", "git describe", "git rev-parse", "git checkout", "prepare",
                          "install requirements", "pip check", "git describe"]
    # What was installed before is on record before anything changes, for the way back.
    assert fake.files["environment/requirements.lock.txt"] == fake.BASE_PACKAGES
    assert not (runtime.paths.PRIVATE / "update-incomplete.json").exists()
    assert runtime.messages.t("update.done", previous="v0.39.0", version="v0.39.2") in capsys.readouterr().out
    fake.calls.clear()
    assert runtime.installation.update_comfyui(config, "v0.39.2") is False  # Nothing to do, nothing touched.
    assert fake.saves == 1 and "git checkout" not in fake.calls and runtime.messages.t("update.already", version="v0.39.2") in capsys.readouterr().out


@pytest.mark.parametrize("ref,error", [("--upload-pack=x", "refが不正"), ("a b", "refが不正"),
                                        ("v9.9.9", "v9.9.9 というバージョンが見つかりません")])
def test_update_refuses_a_version_that_does_not_exist(updatable, ref, error):
    config, environment = updatable
    fake = environment()
    with pytest.raises(ValueError, match=error):
        runtime.installation.update_comfyui(config, ref)
    assert fake.head == fake.OLD and fake.saves == 0 and "git checkout" not in fake.calls


def test_update_needs_comfyui_stopped_and_drive_connected(updatable, monkeypatch):
    config, environment = updatable
    fake = environment()
    (runtime.paths.PRIVATE / "processes.json").write_text("{}")
    with pytest.raises(RuntimeError, match="ComfyUIが起動中です"):
        runtime.installation.update_comfyui(config, "v0.39.2")
    (runtime.paths.PRIVATE / "processes.json").unlink()
    monkeypatch.setattr(runtime.paths, "DRIVE_MOUNT", runtime.paths.PRIVATE / "unmounted")
    with pytest.raises(RuntimeError, match=re.escape(runtime.messages.t("drive.not_mounted"))):
        runtime.installation.update_comfyui(config, "v0.39.2")
    assert fake.calls == []


@pytest.mark.parametrize("failure", ["install", "check"])
def test_failed_update_is_undone_and_never_reaches_drive(updatable, capsys, failure):
    config, environment = updatable
    fake = environment(fail={failure})
    with pytest.raises(RuntimeError, match="network unreachable|numpy<2"):
        runtime.installation.update_comfyui(config, "v0.39.2")
    assert fake.head == fake.OLD and fake.saves == 0
    undo = fake.calls[len(fake.calls) - fake.calls[::-1].index("git checkout") - 1:]
    assert undo[:3] == ["git checkout", "prepare", "install lock"]
    # Packages only the new version brought are removed again.
    assert undo[3:] == (["uninstall new-dependency"] if failure == "check" else [])
    assert fake.packages == fake.BASE_PACKAGES
    assert not (runtime.paths.PRIVATE / "update-incomplete.json").exists()
    assert "元のバージョン（v0.39.0）へ戻しました" in capsys.readouterr().out
    runtime.environment.checkpoint(config, force=True)  # Saving works again.
    assert fake.saves == 1


def test_update_that_cannot_be_undone_blocks_saving_and_starting_until_it_is(updatable, monkeypatch, capsys):
    from types import SimpleNamespace
    monkeypatch.setitem(sys.modules, "requests", SimpleNamespace())
    config, environment = updatable
    fake = environment(fail={"check", "undo"})
    with pytest.raises(RuntimeError, match="network unreachable"):
        runtime.installation.update_comfyui(config, "v0.39.2")
    assert (runtime.paths.PRIVATE / "update-incomplete.json").exists() and fake.saves == 0
    assert "元のバージョンへも戻せませんでした" in capsys.readouterr().out
    with pytest.raises(RuntimeError, match="更新が途中で止まっています"):
        runtime.environment.checkpoint(config, force=True)
    with pytest.raises(RuntimeError, match="更新が途中で止まっています"):
        runtime.service.start(dict(config), "tunnel")
    assert not (runtime.paths.PRIVATE / "processes.json").exists()
    # Running the update again first finishes undoing the broken one, then updates.
    fake.fail.clear()
    fake.calls.clear()
    assert runtime.installation.update_comfyui(config, "v0.39.2") is True
    assert fake.calls[:4] == ["git checkout", "prepare", "install lock", "uninstall new-dependency"]
    assert fake.head == fake.NEW and fake.saves == 1 and not (runtime.paths.PRIVATE / "update-incomplete.json").exists()
    assert "途中で止まった更新を元に戻します" in capsys.readouterr().out


def signed_in(client, server):
    """A browser that has already paired: it holds the session cookie."""
    client.cookie_jar.update_cookies({"comfy_colab": "test-cookie-secret"}, server.make_url("/"))


@pytest.fixture
def private(tmp_path, monkeypatch):
    monkeypatch.setattr(runtime.paths, "PRIVATE", tmp_path / "private")
    runtime.paths.PRIVATE.mkdir()
    return runtime.paths.PRIVATE


def test_proxy_auth_http_range_upload_and_websocket(private):
    from aiohttp import web, ClientSession, CookieJar
    from aiohttp.test_utils import TestServer

    async def scenario():
        seen = []
        binary = bytes(range(256)) * 8192  # Multi-chunk image/video streaming.

        async def backend(request):
            seen.append(dict(request.cookies))
            if request.path == "/ws":
                ws = web.WebSocketResponse()
                await ws.prepare(request)
                async for msg in ws:
                    if isinstance(msg.data, bytes):
                        await ws.send_bytes(msg.data)
                    else:
                        await ws.send_str(msg.data)
                return ws
            if request.method == "POST":
                return web.Response(body=await request.read())
            if request.headers.get("Range"):
                return web.Response(body=binary[:10], status=206, headers={"Content-Range": f"bytes 0-9/{len(binary)}"})
            return web.Response(body=binary, content_type="video/mp4")

        app = web.Application(client_max_size=8 * 1024 * 1024)
        app.router.add_route("*", "/{path:.*}", backend)
        async with TestServer(app) as upstream:
            config = {"mode": "tunnel", "cookie_secret": "test-cookie-secret"}
            proxy = runtime.proxy.create_proxy(config, str(upstream.make_url("/")).rstrip("/"), secure_cookie=False)
            async with TestServer(proxy) as server:
                async with ClientSession(cookie_jar=CookieJar(unsafe=True)) as client:
                    for route in ("/", "/api/view?filename=video.mp4", "/ws", "/object_info"):
                        async with client.get(server.make_url(route)) as res:
                            assert res.status == 401
                    async with client.post(server.make_url("/prompt"), data=b"{}") as res:
                        assert res.status == 401
                    # A key in the address is no longer a way in.
                    async with client.get(server.make_url("/?access_key=test-cookie-secret")) as res:
                        assert res.status == 401
                    assert not seen  # Nothing unauthenticated reaches ComfyUI.
                    code = runtime.pairing.new_pairing_code()
                    async with client.post(server.make_url(runtime.pairing.PAIRING_PATH), data={"code": code}, allow_redirects=False) as res:
                        assert res.status == 303 and res.headers["Location"] == "/"
                        assert res.cookies["comfy_colab"]["httponly"]
                        assert res.cookies["comfy_colab"]["samesite"] == "Lax"
                    async with client.get(server.make_url("/api/view?filename=video.mp4")) as res:
                        assert res.status == 200 and await res.read() == binary
                        assert int(res.headers["Content-Length"]) == len(binary)
                    async with client.get(server.make_url("/api/view"), headers={"Range": "bytes=0-9"}) as res:
                        assert res.status == 206 and await res.read() == binary[:10]
                    async with client.head(server.make_url("/api/view")) as res:
                        assert res.status == 200 and int(res.headers["Content-Length"]) == len(binary)
                    async with client.post(server.make_url("/upload/image"), data=binary) as res:
                        assert res.status == 200 and await res.read() == binary
                    async with client.post(server.make_url("/prompt"), headers={"Origin": "https://evil.example"}) as res:
                        assert res.status == 403
                    async with client.ws_connect(server.make_url("/ws")) as ws:
                        event = json.dumps({"type": "executed", "data": {"output": {"video": [{"filename": "video.mp4", "type": "output"}]}}})
                        await ws.send_str(event)
                        assert (await ws.receive(timeout=3)).data == event
                        await ws.send_bytes(b"preview")
                        assert (await ws.receive(timeout=3)).data == b"preview"
                    # Desktop's asset downloader uses the same session cookie.
                    async with client.get(server.make_url("/api/view?filename=image.png")) as res:
                        assert res.status == 200
                    # Signed in, the pairing page has nothing more to offer.
                    async with client.get(server.make_url(runtime.pairing.PAIRING_PATH), allow_redirects=False) as res:
                        assert res.status == 303 and res.headers["Location"] == "/"
                assert seen and all("comfy_colab" not in cookies for cookies in seen)
                async with ClientSession() as unauthenticated:
                    async with unauthenticated.get(server.make_url("/api/view?filename=image.png")) as res:
                        assert res.status == 401
    asyncio.run(scenario())


def test_pairing_code_lets_one_browser_in_once_and_runs_out(private, monkeypatch, capsys):
    from aiohttp import web, ClientSession, CookieJar
    from aiohttp.test_utils import TestServer

    async def scenario():
        reached = []

        async def backend(request):
            reached.append(request.path)
            return web.Response(text="ComfyUI")

        app = web.Application()
        app.router.add_route("*", "/{path:.*}", backend)
        browser = {"Accept": "text/html,application/xhtml+xml,*/*;q=0.8"}
        pair = runtime.pairing.PAIRING_PATH

        def fresh():
            return ClientSession(cookie_jar=CookieJar(unsafe=True))

        async def enter(client, code, **kwargs):
            async with client.post(server.make_url(pair), data={"code": code}, allow_redirects=False, **kwargs) as res:
                return res.status, await res.text()

        async with TestServer(app) as upstream:
            config = {"mode": "tunnel", "cookie_secret": "test-cookie-secret"}
            proxy = runtime.proxy.create_proxy(config, str(upstream.make_url("/")).rstrip("/"), secure_cookie=False)
            async with TestServer(proxy) as server:
                code = runtime.pairing.new_pairing_code()
                assert re.fullmatch(r"\d{8}", code)
                async with fresh() as first, fresh() as second:
                    # Opening the address in a browser leads to the page that asks for the code.
                    async with first.get(server.make_url("/"), headers=browser, allow_redirects=False) as res:
                        assert res.status == 303 and res.headers["Location"] == pair
                    async with first.get(server.make_url("/"), headers=browser) as res:
                        page = await res.text()
                        assert res.status == 200 and res.url.path == pair
                        assert "ペアリングコードを入力してください" in page and 'name="code"' in page
                        assert res.headers["Cache-Control"] == "no-store" and res.headers["X-Frame-Options"] == "DENY"
                        # With no-referrer a browser submits the form as "Origin: null" and would be refused.
                        assert res.headers["Referrer-Policy"] == "same-origin"
                        # (A local filtering proxy may rewrite default-src; these directives pass through.)
                        policy = res.headers["Content-Security-Policy"]
                        assert "form-action 'self'" in policy and "frame-ancestors 'none'" in policy
                        assert code not in page
                    assert (await enter(first, code, headers={"Origin": "null"}))[0] == 403
                    # A wrong code is counted and says how many tries are left.
                    status, page = await enter(first, "00000000" if code != "00000000" else "11111111")
                    assert status == 401 and f"あと{runtime.pairing.PAIRING_ATTEMPTS - 1}回" in page
                    # Another site cannot submit a code through this browser; too large a body is not read.
                    assert (await enter(first, code, headers={"Origin": "https://evil.example"}))[0] == 403
                    async with first.post(server.make_url(pair), data=b"code=" + b"1" * 400) as res:
                        assert res.status == 400
                    # The code as shown, with its hyphen, lets this browser in.
                    status, _ = await enter(first, code[:4] + "-" + code[4:])
                    assert status == 303
                    async with first.get(server.make_url("/"), headers=browser) as res:
                        assert res.status == 200 and await res.text() == "ComfyUI"
                    # It worked once: a second browser with the same code stays out.
                    status, page = await enter(second, code)
                    assert status == 401 and "このコードは使えません" in page
                    async with second.get(server.make_url("/api/prompt")) as res:
                        assert res.status == 401
                    # A new code replaces it; wrong guesses use it up.
                    code = runtime.pairing.new_pairing_code()
                    for left in range(runtime.pairing.PAIRING_ATTEMPTS - 1, 0, -1):
                        status, page = await enter(second, "x")
                        assert status == 401 and f"あと{left}回" in page
                    assert "このコードは使えません" in (await enter(second, "x"))[1]
                    assert "このコードは使えません" in (await enter(second, code))[1]
                    assert not (private / "pairing.json").exists()
                    # A code that was not used in time is gone too.
                    code = runtime.pairing.new_pairing_code()
                    clock = time.time
                    monkeypatch.setattr(time, "time", lambda: clock() + runtime.pairing.PAIRING_SECONDS + 1)
                    assert "このコードは使えません" in (await enter(second, code))[1]
                    monkeypatch.setattr(time, "time", clock)
                    assert (await enter(second, runtime.pairing.new_pairing_code()))[0] == 303
        assert reached == ["/"]  # Only the paired browser's page load got through.
    asyncio.run(scenario())
    assert "別のサイトからの要求を拒否しました" not in capsys.readouterr().out  # Strangers cannot fill the log.


def test_proxy_without_a_session_secret_lets_nobody_in(private):
    from aiohttp import ClientSession
    from aiohttp.test_utils import TestServer

    async def scenario():
        # Stopped, or a settings file from before a start: there is no cookie value that works.
        async with TestServer(runtime.proxy.create_proxy({}, secure_cookie=False)) as server:
            async with ClientSession() as client:
                for cookie in ("", "comfy_colab="):
                    async with client.get(server.make_url("/api/prompt"), headers={"Cookie": cookie} if cookie else {}) as res:
                        assert res.status == 401
                async with client.post(server.make_url(runtime.pairing.PAIRING_PATH), data={"code": ""}) as res:
                    assert res.status == 401
    asyncio.run(scenario())


def test_production_cookie_security(private):
    from aiohttp import ClientSession
    from aiohttp.test_utils import TestServer

    async def scenario():
        config = {"mode": "tunnel", "cookie_secret": "secret"}
        async with TestServer(runtime.proxy.create_proxy(config)) as server:
            async with ClientSession() as client:
                data = {"code": runtime.pairing.new_pairing_code()}
                async with client.post(server.make_url(runtime.pairing.PAIRING_PATH), data=data, allow_redirects=False) as res:
                    cookie = res.cookies[runtime.proxy.COOKIE]
                    assert res.status == 303 and cookie["secure"] and cookie["httponly"]
                    assert cookie["path"] == "/" and not cookie["domain"]
                    assert cookie.value == "secret" and int(cookie["max-age"]) == runtime.proxy.COOKIE_SECONDS
    asyncio.run(scenario())


def test_proxy_behind_colab_forwarding_needs_no_code_but_keeps_other_sites_out(capsys):
    from aiohttp import web, ClientSession
    from aiohttp.test_utils import TestServer

    async def scenario():
        seen = []

        async def backend(request):
            seen.append((request.method, request.path, request.headers.get("Host"), dict(request.cookies),
                         request.headers.get("Sec-Fetch-Site")))
            # ComfyUI's own check: a loopback Host with another Origin is refused.
            origin = request.headers.get("Origin")
            if origin and origin.split("//")[1] != request.headers["Host"]:
                return web.Response(status=403)
            return web.Response(text="ComfyUI")

        app = web.Application()
        app.router.add_route("*", "/{path:.*}", backend)
        forwarded = "https://8189-gpu-t4-s-abc123-b.asia-east1-0.prod.colab.dev"
        async with TestServer(app) as upstream:
            config = {"mode": "colab", "origins": [forwarded]}
            proxy = runtime.proxy.create_proxy(config, str(upstream.make_url("/")).rstrip("/"))
            async with TestServer(proxy) as server:
                async with ClientSession() as client:
                    # Colab only forwards the owner's browser, so there is no code and no cookie.
                    link = {"Accept": "text/html", "Sec-Fetch-Site": "cross-site", "Sec-Fetch-Mode": "navigate",
                            "Sec-Fetch-Dest": "document", "Cookie": "colab-auth=google-sign-in"}
                    async with client.get(server.make_url("/"), headers=link, allow_redirects=False) as res:
                        assert res.status == 200 and await res.text() == "ComfyUI"
                    # The page's own requests carry the forwarded address as their origin.
                    async with client.post(server.make_url("/prompt"), headers={"Origin": forwarded}) as res:
                        assert res.status == 200
                    # A page of another site open in the same browser cannot use that sign-in.
                    for origin in ("https://evil.example", "https://8189-gpu-t4-s-other-b.asia-east1-0.prod.colab.dev"):
                        async with client.post(server.make_url("/prompt"), headers={"Origin": origin}) as res:
                            assert res.status == 403
                    async with client.get(server.make_url(runtime.pairing.PAIRING_PATH), allow_redirects=False) as res:
                        assert res.status == 303 and res.headers["Location"] == "/"
        assert [entry[:2] for entry in seen] == [("GET", "/"), ("POST", "/prompt")]
        # Host follows the origin the browser used, whatever the forwarder put there.
        assert seen[1][2] == forwarded.split("//")[1]
        # Colab's sign-in cookie is not handed to ComfyUI and its custom nodes.
        assert seen[0][3] == {} and seen[0][4] is None
    asyncio.run(scenario())
    assert capsys.readouterr().out.count("別のサイトからの要求を拒否しました") == 2


def tunnel_settings(*services, version=1):
    """The line cloudflared logs when Cloudflare sends a named tunnel its settings."""
    settings = {"ingress": [{"hostname": "comfy.example.com", "originRequest": {}, "service": service} for service in services],
                "warp-routing": {"enabled": False}}
    return f"2026-10-12T00:00:00Z INF Updated to new configuration config={json.dumps(json.dumps(settings))} version={version}\n"


class StartedProcesses:
    """Stand-ins for the processes start() launches."""
    def __init__(self, tmp_path, monkeypatch, proxy_answer, public=None, tunnel_log=None):
        from types import SimpleNamespace
        if tunnel_log is None:
            tunnel_log = ("INF Registered tunnel connection connIndex=0 protocol=quic\n"
                          + tunnel_settings("http://127.0.0.1:8189", "http_status:404"))
        self.spawned = spawned = []
        self.environments = environments = []

        class Process:
            pid = 4242

            def __init__(self, args, stdout=None, env=None, **kwargs):
                spawned.append(args)
                environments.append(env)
                if "tunnel" in args:
                    stdout.write(tunnel_log if "run" in args else "INF |  https://quick-test-tunnel.trycloudflare.com  |\n")
                    stdout.flush()

            def poll(self):
                return None

        def get(url, timeout, **kwargs):
            if public and "127.0.0.1" not in url:
                return public(url)
            return SimpleNamespace(ok=True, status_code=proxy_answer if ":8189" in url else 200)

        monkeypatch.setattr(runtime.paths, "PRIVATE", tmp_path)
        monkeypatch.setattr(runtime.paths, "CONFIG", tmp_path / "session.json")
        monkeypatch.setattr(subprocess, "Popen", Process)
        # The watch for the stop button is a thread of the notebook; here it is only noted.
        self.followed = []
        monkeypatch.setattr(runtime.stop_button, "follow_stop_requests", self.followed.append)
        monkeypatch.setattr(os, "killpg", lambda pid, sig: None, raising=False)
        monkeypatch.setitem(sys.modules, "requests", SimpleNamespace(get=get, RequestException=OSError))


def test_tunnel_start_shows_a_pairing_code_instead_of_a_key_and_stop_revokes_everything(tmp_path, monkeypatch, capsys):
    started = StartedProcesses(tmp_path, monkeypatch, proxy_answer=401)
    config = {"drive_folder": "ComfyUI-Colab", "cookie_secret": "leaked-cookie", "mode": "colab", "origins": ["https://old"]}
    runtime.service.start(config, "tunnel")
    output = capsys.readouterr().out
    saved = json.loads((tmp_path / "session.json").read_text())
    assert saved["mode"] == "tunnel" and saved["cookie_secret"] not in ("", "leaked-cookie") and "origins" not in saved
    pairing = json.loads((tmp_path / "pairing.json").read_text())
    code = pairing["code"]
    assert pairing["attempts"] == runtime.pairing.PAIRING_ATTEMPTS
    # The address carries no secret, and the secret that signs browsers in is never shown.
    assert "https://quick-test-tunnel.trycloudflare.com/\n" in output and "access_key" not in output
    assert runtime.messages.t("start.keep_running") in output
    assert f"ペアリングコード: {code[:4]}-{code[4:]}（10分間・1回だけ有効）" in output
    assert saved["cookie_secret"] not in output
    # The proxy holds its port before any application code runs and could take it.
    assert [args[-1] for args in started.spawned[:-1]] == ["proxy", "helper", "supervise"]
    # The tunnel never points at ComfyUI itself, only at the authenticating proxy.
    assert started.spawned[-1][started.spawned[-1].index("--url") + 1] == "http://127.0.0.1:8189"
    # Over TCP: QUIC cannot get the UDP buffers it wants on Colab.
    assert started.spawned[-1][started.spawned[-1].index("--protocol") + 1] == "http2"
    assert set(json.loads((tmp_path / "processes.json").read_text())) == {"supervisor", "proxy", "helper", "tunnel"}
    with pytest.raises(RuntimeError, match="既に起動済みです"):
        runtime.service.start(config, "colab")  # One way at a time.
    # Another device: a new code, which replaces the first.
    runtime.pairing.issue_pairing_code(config)
    renewed = json.loads((tmp_path / "pairing.json").read_text())["code"]
    assert f"{renewed[:4]}-{renewed[4:]}" in capsys.readouterr().out
    monkeypatch.setattr(Path, "exists", lambda self: self.name == "processes.json")  # No /proc here.
    runtime.service.stop(config, save=False)
    monkeypatch.undo()
    assert json.loads((tmp_path / "session.json").read_text()) == {"drive_folder": "ComfyUI-Colab"}
    assert not (tmp_path / "pairing.json").exists()


def test_colab_start_opens_no_tunnel_and_admits_only_the_forwarded_address(tmp_path, monkeypatch, capsys):
    from types import SimpleNamespace
    started = StartedProcesses(tmp_path, monkeypatch, proxy_answer=502)
    asked = []
    address = "https://8189-gpu-t4-s-abc123-b.asia-east1-0.prod.colab.dev"
    monkeypatch.setitem(sys.modules, "google.colab", SimpleNamespace(output=SimpleNamespace(
        eval_js=lambda script: asked.append(script) or address + "/")))
    config = {"drive_folder": "ComfyUI-Colab"}
    runtime.service.start(config, "colab")
    output = capsys.readouterr().out
    assert asked == ["google.colab.kernel.proxyPort(8189)"]
    saved = json.loads((tmp_path / "session.json").read_text())
    assert saved == {"drive_folder": "ComfyUI-Colab", "mode": "colab", "origins": [address]}
    assert [args[-1] for args in started.spawned] == ["proxy", "helper", "supervise"]  # Nothing is opened to the outside.
    assert set(json.loads((tmp_path / "processes.json").read_text())) == {"supervisor", "proxy", "helper"}
    assert address + "/\n" in output and "ペアリングコード" not in output and not (tmp_path / "pairing.json").exists()
    assert runtime.messages.t("start.keep_running") in output
    with pytest.raises(RuntimeError, match="6-2で起動してから"):
        runtime.pairing.issue_pairing_code(saved)
    monkeypatch.setattr(Path, "exists", lambda self: self.name == "processes.json")
    runtime.service.stop(config, save=False)
    monkeypatch.undo()
    assert json.loads((tmp_path / "session.json").read_text()) == {"drive_folder": "ComfyUI-Colab"}


def test_colab_start_stops_when_the_forwarded_address_is_not_usable(tmp_path, monkeypatch):
    from types import SimpleNamespace
    started = StartedProcesses(tmp_path, monkeypatch, proxy_answer=502)
    monkeypatch.setitem(sys.modules, "google.colab", SimpleNamespace(output=SimpleNamespace(eval_js=lambda script: None)))
    with pytest.raises(RuntimeError, match="ポート転送のアドレスを取得できませんでした"):
        runtime.service.start({"drive_folder": "ComfyUI-Colab"}, "colab")
    assert started.spawned == [] and not (tmp_path / "processes.json").exists()
    with pytest.raises(ValueError):
        runtime.service.start({"drive_folder": "ComfyUI-Colab"}, "direct")


def test_connection_cells_start_one_way_each_and_only_the_tunnel_issues_codes():
    colab, tunnel = notebook_cell('runtime.start(config, "colab"'), notebook_cell('runtime.start(config, "tunnel"')
    assert colab.startswith("#@title 6-1. ") and tunnel.startswith("#@title 6-2. ")
    # The download tokens reach the Models button only when cell 1 allows it, and leave the notebook's variables.
    for cell in (colab, tunnel, notebook_cell("runtime.start_with_access(")):
        assert "tokens = runtime.colab_tokens() if USE_DOWNLOAD_TOKENS else {}" in cell and "tokens=tokens" in cell
        assert "tokens = {}" in cell.split("tokens=tokens", 1)[1]
    assert "#@param" not in colab and "issue_pairing_code" not in colab
    assert 'NEW_PAIRING_CODE = False #@param {type:"boolean"}' in tunnel and "runtime.issue_pairing_code(config)" in tunnel
    import build_notebook
    everything = "\n".join(cell["source"] for cell in build_notebook.build("EN")["cells"] if "write_text(" not in cell["source"])
    assert "access_key" not in everything and "runtime.start(config)" not in everything


ACCESS = {"hostname": "comfy.example.com", "team": "myteam.cloudflareaccess.com", "aud": "a1" * 32}


class AccessIssuer:
    """Cloudflare Access for the tests: signs tokens and publishes the keys to check them with."""
    def __init__(self):
        self.private, self.published, self.fetches = {}, [], 0
        self.add_key("key-1")

    def add_key(self, kid, publish=True):
        import jwt
        from cryptography.hazmat.primitives.asymmetric import rsa
        self.private[kid] = rsa.generate_private_key(public_exponent=65537, key_size=2048)
        if publish:
            entry = json.loads(jwt.algorithms.RSAAlgorithm.to_jwk(self.private[kid].public_key()))
            self.published.append({**entry, "kid": kid, "alg": "RS256", "use": "sig"})

    def token(self, kid="key-1", **claims):
        import jwt
        import time
        now = int(time.time())
        payload = {"aud": [ACCESS["aud"]], "iss": "https://" + ACCESS["team"], "iat": now, "nbf": now, "exp": now + 600,
                   "email": "me@example.com", "sub": "user-id", "type": "app", **claims}
        return jwt.encode({k: v for k, v in payload.items() if v is not None}, self.private[kid], algorithm="RS256", headers={"kid": kid})

    async def certs(self, request):
        from aiohttp import web
        self.fetches += 1
        return web.json_response({"keys": self.published, "public_certs": []})


def access_scenario(monkeypatch, steps):
    """Run steps(client, server, issuer, seen) against the proxy in Access mode with a recording backend."""
    from aiohttp import web, ClientSession
    from aiohttp.test_utils import TestServer
    issuer = AccessIssuer()

    async def scenario():
        seen = []

        async def backend(request):
            seen.append({"path": request.path, "headers": {k.lower(): v for k, v in request.headers.items()},
                         "cookies": dict(request.cookies)})
            if request.path == "/ws":
                ws = web.WebSocketResponse()
                await ws.prepare(request)
                await ws.send_str("status")
                return ws
            return web.Response(text="ComfyUI")

        app = web.Application()
        app.router.add_route("*", "/{path:.*}", backend)
        cloudflare = web.Application()
        cloudflare.router.add_get("/cdn-cgi/access/certs", issuer.certs)
        async with TestServer(app) as upstream, TestServer(cloudflare) as team:
            monkeypatch.setattr(runtime.cloudflare, "access_certs_url", lambda domain: str(team.make_url("/cdn-cgi/access/certs")))
            config = {"mode": "access", "access": dict(ACCESS)}
            proxy = runtime.proxy.create_proxy(config, str(upstream.make_url("/")).rstrip("/"))
            async with TestServer(proxy) as server:
                async with ClientSession() as client:
                    await steps(client, server, issuer, seen)
    asyncio.run(scenario())
    return issuer


def test_access_mode_admits_only_requests_cloudflare_access_signed(monkeypatch):
    import base64
    import hashlib
    import hmac as hmac_module
    import time

    def forged(header, payload, secret=b""):
        encode = lambda data: base64.urlsafe_b64encode(json.dumps(data).encode()).rstrip(b"=").decode()
        signed = encode(header) + "." + encode(payload)
        signature = hmac_module.new(secret, signed.encode(), hashlib.sha256).digest() if header["alg"] == "HS256" else b""
        return signed + "." + base64.urlsafe_b64encode(signature).rstrip(b"=").decode()

    async def steps(client, server, issuer, seen):
        async def status(token=None, route="/api/prompt", **headers):
            if token is not None:
                headers["Cf-Access-Jwt-Assertion"] = token
            async with client.get(server.make_url(route), headers=headers) as res:
                return res.status

        # Nothing without Access's token, and no other way in: no pairing page, no key, no cookie.
        assert await status() == 401
        assert await status(route="/", Accept="text/html") == 401
        assert await status(route=runtime.pairing.PAIRING_PATH) == 401
        assert await status(Cookie=runtime.proxy.COOKIE + "=") == 401
        async with client.post(server.make_url(runtime.pairing.PAIRING_PATH), data={"code": "12345678"}) as res:
            assert res.status == 401
        now = int(time.time())
        claims = {"aud": [ACCESS["aud"]], "iss": "https://" + ACCESS["team"], "iat": now, "exp": now + 600}
        issuer.add_key("rogue", publish=False)
        public_pem = b"-----BEGIN PUBLIC KEY-----"
        refused = {
            "garbage": "not-a-token",
            "expired": issuer.token(exp=now - 60),
            "another application": issuer.token(aud=["b2" * 32]),
            "another team": issuer.token(iss="https://other.cloudflareaccess.com"),
            "no expiry": issuer.token(exp=None),
            "signed by someone else": issuer.token(kid="rogue"),
            "unsigned": forged({"alg": "none", "kid": "key-1", "typ": "JWT"}, claims),
            "symmetric": forged({"alg": "HS256", "kid": "key-1", "typ": "JWT"}, claims, public_pem),
        }
        for reason, token in refused.items():
            assert await status(token) == 401, reason
        assert await status(issuer.token(padding="x" * 9000)) in (400, 401)  # Too long for a header at all.
        assert seen == []  # None of it reached ComfyUI.
        # The token Access adds to a signed-in visitor's requests.
        token = issuer.token()
        assert await status(token, Cookie="CF_Authorization=" + token + "; comfy-node=kept") == 200
        # ComfyUI and its custom nodes get neither the token nor Cloudflare's cookie.
        assert "cf-access-jwt-assertion" not in seen[0]["headers"] and seen[0]["cookies"] == {"comfy-node": "kept"}
        async with client.ws_connect(server.make_url("/ws"), headers={"Cf-Access-Jwt-Assertion": token}) as ws:
            assert (await ws.receive(timeout=3)).data == "status"
        # Being signed in does not let another site act through the browser.
        async with client.post(server.make_url("/prompt"), headers={"Cf-Access-Jwt-Assertion": token, "Origin": "https://evil.example"}) as res:
            assert res.status == 403
        for _ in range(20):
            assert await status(token) == 200
    issuer = access_scenario(monkeypatch, steps)
    assert issuer.fetches <= 2  # Keys are fetched once, and bad tokens cannot make it a flood.


def test_access_mode_follows_key_rotation(monkeypatch):
    async def steps(client, server, issuer, seen):
        async def status(token):
            async with client.get(server.make_url("/api/prompt"), headers={"Cf-Access-Jwt-Assertion": token}) as res:
                return res.status

        assert await status(issuer.token()) == 200 and issuer.fetches == 1
        # Cloudflare starts signing with a new key: it is looked up when first seen.
        issuer.add_key("key-2")
        assert await status(issuer.token(kid="key-2")) == 200 and issuer.fetches == 2
        assert await status(issuer.token(kid="key-2", sub="another-session")) == 200 and issuer.fetches == 2
        # Who may sign in is the Access policy's decision; a service token has no email at all.
        assert await status(issuer.token(email=None)) == 200
    monkeypatch.setattr(runtime.proxy, "ACCESS_KEYS_REFRESH", 0)
    access_scenario(monkeypatch, steps)


def test_access_settings_accept_what_the_dashboard_shows_and_refuse_the_rest():
    settings = runtime.cloudflare.access_settings(" https://Comfy.Example.com/ ", " " + ACCESS["aud"].upper() + "\n")
    assert settings == {"hostname": "comfy.example.com", "aud": ACCESS["aud"]}
    assert runtime.cloudflare.access_certs_url("myteam.cloudflareaccess.com") == "https://myteam.cloudflareaccess.com/cdn-cgi/access/certs"
    for arguments, error in (
            (("", ACCESS["aud"]), "公開ホスト名が不正"),
            (("localhost", ACCESS["aud"]), "公開ホスト名が不正"),
            (("comfy.example.com/path", ACCESS["aud"]), "公開ホスト名が不正"),
            (("comfy.example.com", "short"), "AUDタグが不正"),
            (("comfy.example.com", None), "CF_ACCESS_AUD")):
        with pytest.raises(ValueError, match=error):
            runtime.cloudflare.access_settings(*arguments)


def sign_in_redirect(url):
    from types import SimpleNamespace
    return SimpleNamespace(status_code=302, text="", headers={
        "Location": "https://myteam.cloudflareaccess.com/cdn-cgi/access/login/comfy.example.com?kid=" + ACCESS["aud"]})


def test_access_start_runs_the_named_tunnel_without_exposing_its_token(tmp_path, monkeypatch, capsys):
    started = StartedProcesses(tmp_path, monkeypatch, proxy_answer=401, public=sign_in_redirect)
    token = "eyJhIjoiYWNjb3VudCIsInQiOiJ0dW5uZWwiLCJzIjoic2VjcmV0In0="
    config = {"drive_folder": "ComfyUI-Colab"}
    for bad in ("", None, "cloudflared.exe service install " + token, "short"):
        with pytest.raises(ValueError, match="トンネルのトークンが不正"):
            runtime.service.start_with_access(config, "comfy.example.com", ACCESS["aud"], bad)
    assert started.spawned == []
    runtime.service.start_with_access(config, "comfy.example.com", ACCESS["aud"], " " + token + "\n")
    output = capsys.readouterr().out
    # The team the hostname sends visitors to is found and used without being shown.
    assert "cloudflareaccess.com" not in output
    saved = (tmp_path / "session.json").read_text()
    assert json.loads(saved) == {"drive_folder": "ComfyUI-Colab", "mode": "access", "access": ACCESS}
    assert [args[-1] for args in started.spawned] == ["proxy", "helper", "supervise", "run"]
    assert started.spawned[-1][started.spawned[-1].index("--protocol") + 1] == "http2"
    # Only cloudflared holds the token, in its environment: not its command line, a file or the output.
    assert started.environments[-1]["TUNNEL_TOKEN"] == token and started.environments[:-1] == [None, None, None]
    assert all(token not in " ".join(map(str, args)) for args in started.spawned)
    assert token not in saved and token not in output and token not in (tmp_path / "tunnel.log").read_text()
    assert ACCESS["aud"] not in output  # Kept with the other secrets, and never shown.
    assert "https://comfy.example.com/\n" in output and "ペアリングコード" not in output
    assert not (tmp_path / "pairing.json").exists()
    assert set(json.loads((tmp_path / "processes.json").read_text())) == {"supervisor", "proxy", "helper", "tunnel"}
    monkeypatch.setattr(Path, "exists", lambda self: self.name == "processes.json")
    runtime.service.stop(config, save=False)
    monkeypatch.undo()
    assert json.loads((tmp_path / "session.json").read_text()) == {"drive_folder": "ComfyUI-Colab"}


@pytest.mark.parametrize("answer", [
    {"status_code": 401, "headers": {}},                                      # Reaches the origin: no Access in front.
    {"status_code": 530, "headers": {}},                                      # No tunnel, and no Access either.
    {"status_code": 200, "headers": {}},                                      # Some other site answers there.
    {"status_code": 302, "headers": {"Location": "https://www.example.com/"}},  # A redirect, but not to a sign-in.
    {"status_code": 302, "headers": {"Location": "https://myteam.cloudflareaccess.com.evil.example/cdn-cgi/access/login/x"}},
    {"status_code": 302, "headers": {"Location": "http://myteam.cloudflareaccess.com/cdn-cgi/access/login/x"}},
    {"status_code": 302, "headers": {"Location": "https://myteam.cloudflareaccess.com/somewhere-else"}},
    None,                                                                     # The name does not resolve yet.
])
def test_access_start_does_nothing_unless_the_hostname_sends_visitors_to_access(tmp_path, monkeypatch, answer):
    from types import SimpleNamespace

    def public(url):
        assert url == "https://comfy.example.com/"
        if answer is None:
            raise OSError("name resolution failed")
        return SimpleNamespace(text="", **answer)

    started = StartedProcesses(tmp_path, monkeypatch, proxy_answer=401, public=public)
    monkeypatch.setattr(time, "sleep", lambda seconds: None)
    status = "-" if answer is None else str(answer["status_code"])
    with pytest.raises(RuntimeError, match=f"ログイン画面への転送を確認できませんでした（応答: {status}）"):
        runtime.service.start_with_access({"drive_folder": "ComfyUI-Colab"}, "comfy.example.com", ACCESS["aud"], "eyJ" + "a" * 60)
    # There is no team to check signatures against, so nothing runs and nothing is saved.
    assert started.spawned == [] and not (tmp_path / "session.json").exists() and not (tmp_path / "processes.json").exists()


def test_access_team_comes_from_the_sign_in_the_hostname_redirects_to(tmp_path, monkeypatch, capsys):
    from types import SimpleNamespace
    asked = []

    def public(url):
        asked.append(url)
        if len(asked) < 3:  # The DNS record or the Access application is still settling.
            return SimpleNamespace(status_code=530, text="", headers={})
        return SimpleNamespace(status_code=302, text="", headers={
            "Location": "https://another-team.cloudflareaccess.com/cdn-cgi/access/login/comfy.example.com?kid=x&redirect_url=%2F"})

    started = StartedProcesses(tmp_path, monkeypatch, proxy_answer=401, public=public)
    monkeypatch.setattr(time, "sleep", lambda seconds: None)
    assert runtime.cloudflare.access_team_domain("comfy.example.com") == "another-team.cloudflareaccess.com"
    assert asked == ["https://comfy.example.com/"] * 3
    runtime.service.start_with_access({"drive_folder": "ComfyUI-Colab"}, "comfy.example.com", ACCESS["aud"], "eyJ" + "a" * 60)
    saved = json.loads((tmp_path / "session.json").read_text())
    assert saved["access"] == {"hostname": "comfy.example.com", "aud": ACCESS["aud"], "team": "another-team.cloudflareaccess.com"}
    assert "cloudflareaccess.com" not in capsys.readouterr().out
    assert [args[-1] for args in started.spawned] == ["proxy", "helper", "supervise", "run"]
    # Running: a second start is refused before anything is asked or changed.
    asked.clear()
    with pytest.raises(RuntimeError, match="既に起動済みです"):
        runtime.service.start_with_access({"drive_folder": "ComfyUI-Colab"}, "comfy.example.com", ACCESS["aud"], "eyJ" + "a" * 60)
    assert asked == []


def test_access_cell_takes_secrets_from_colab_and_only_the_hostname_from_its_form():
    import build_notebook
    cell = notebook_cell("runtime.start_with_access(")
    assert cell.startswith("#@title 6-3. ")
    assert 'ACCESS_HOSTNAME = "" #@param {type:"string"}' in cell and cell.count("#@param") == 1
    assert "ACCESS_AUD =" not in cell and "ACCESS_EMAILS" not in cell and "ACCESS_TEAM_DOMAIN" not in cell
    assert "runtime.start_with_access(config, ACCESS_HOSTNAME, audience, token, tokens=tokens)" in cell
    assert 'userdata.get("CF_TUNNEL_TOKEN")' in cell and 'userdata.get("CF_ACCESS_AUD")' in cell
    # Neither secret stays in the notebook's variables, also not while the cell waits afterwards.
    assert cell.rstrip().endswith('finally:\n    token = audience = ""\n    tokens = {}\nruntime.keep_running()')
    assert "http://127.0.0.1:8189" in cell  # Where the dashboard has to point the hostname: the proxy, never ComfyUI.
    unpack = notebook_cell("write_text(")
    assert '"PyJWT[crypto]>=2.8,<3"' in unpack.split("write_text(")[0]
    names = [cell["source"].split("\n")[0] for cell in build_notebook.build("EN")["cells"]]
    # The three ways to start, then the cell kept running while ComfyUI is in use.
    assert [name[8:12] for name in names if name.startswith("#@title 6-")] == ["6-1.", "6-2.", "6-3.", "6-4."]


def test_displayed_logs_hide_tunnel_and_access_tokens():
    token = "eyJhIjoiYWNjb3VudCIsInQiOiJ0dW5uZWwiLCJzIjoic2VjcmV0In0="
    signed = "eyJhbGciOiJSUzI1NiIsImtpZCI6ImtleS0xIn0.eyJhdWQiOlsiYTEiXSwiZXhwIjoxfQ.c2lnbmF0dXJl-_abc"
    shown = runtime.service.redact(f"ERR token={token} Cf-Access-Jwt-Assertion: {signed} done")
    assert token not in shown and "c2lnbmF0dXJl" not in shown and shown.startswith("ERR token=[REDACTED] ") and shown.endswith(" done")


def test_tunnel_settings_are_read_from_what_cloudflared_reports():
    proxy, fallback = "http://127.0.0.1:8189", "http_status:404"
    assert runtime.cloudflare.tunnel_services("INF Starting tunnel\nINF Registered tunnel connection connIndex=0\n") is None
    assert runtime.cloudflare.tunnel_services(tunnel_settings(proxy, fallback)) == [proxy, fallback]
    # The latest settings count: the dashboard can change them while the tunnel runs.
    log = tunnel_settings(proxy, fallback) + "INF Registered tunnel connection\n" + tunnel_settings("http://localhost:8188", fallback, version=2)
    assert runtime.cloudflare.tunnel_services(log) == ["http://localhost:8188", fallback]
    # The same message when cloudflared writes its log as JSON.
    as_json = json.dumps({"level": "info", "config": json.dumps({"ingress": [{"service": proxy}]}), "version": 1,
                          "message": "Updated to new configuration"})
    assert runtime.cloudflare.tunnel_services(as_json + "\n") == [proxy]
    # Settings that cannot be read are unknown, not accepted.
    assert runtime.cloudflare.tunnel_services('INF Updated to new configuration config="{broken" version=3\n') is None
    assert runtime.cloudflare.tunnel_services('INF Updated to new configuration config="{\\"ingress\\":null}" version=3\n') is None
    for services, accepted in (
            ([proxy, fallback], True), (["http://localhost:8189/", "http_status:503"], True), ([proxy, proxy], True),
            (["http://127.0.0.1:8188", fallback], False),      # ComfyUI itself, past every check.
            ([proxy, "http://127.0.0.1:9000", fallback], False),  # Another service of the runtime on a second hostname.
            (["https://127.0.0.1:8189", fallback], False), (["http://127.0.0.1:81890", fallback], False),
            (["ssh://localhost:22"], False), (["hello_world"], False), ([fallback], False), ([], False)):
        assert runtime.cloudflare.tunnel_leads_to_proxy(services) is accepted, services


@pytest.mark.parametrize("services", [("http://localhost:8188", "http_status:404"),
                                      ("http://127.0.0.1:8189", "http://127.0.0.1:9000", "http_status:404")])
def test_access_start_stops_when_the_tunnel_leads_anywhere_but_the_proxy(tmp_path, monkeypatch, capsys, services):
    started = StartedProcesses(tmp_path, monkeypatch, proxy_answer=401, public=sign_in_redirect,
                               tunnel_log="INF Registered tunnel connection connIndex=0\n" + tunnel_settings(*services))
    actual = Path.exists
    monkeypatch.setattr(Path, "exists", lambda self: tmp_path in self.parents and actual(self))  # No /proc here.
    with pytest.raises(RuntimeError, match="転送先が http://127.0.0.1:8189 だけになっていません（現在の設定: " + ", ".join(services)):
        runtime.service.start_with_access({"drive_folder": "ComfyUI-Colab"}, "comfy.example.com", ACCESS["aud"], "eyJ" + "a" * 60)
    monkeypatch.undo()
    # The tunnel was up for a moment: it is taken down again, and no address is shown.
    assert [args[-1] for args in started.spawned] == ["proxy", "helper", "supervise", "run"]
    assert "mode" not in json.loads((tmp_path / "session.json").read_text()) and not (tmp_path / "processes.json").exists()
    assert "https://comfy.example.com/" not in capsys.readouterr().out


def test_access_start_says_so_when_the_tunnel_settings_cannot_be_read(tmp_path, monkeypatch, capsys):
    StartedProcesses(tmp_path, monkeypatch, proxy_answer=401, public=sign_in_redirect,
                     tunnel_log="INF Registered tunnel connection connIndex=0\n")
    monkeypatch.setattr(time, "sleep", lambda seconds: None)
    runtime.service.start_with_access({"drive_folder": "ComfyUI-Colab"}, "comfy.example.com", ACCESS["aud"], "eyJ" + "a" * 60)
    output = capsys.readouterr().out
    assert "トンネルの転送先の設定を読み取れませんでした" in output and "https://comfy.example.com/" in output


def test_proxy_adds_the_stop_button_to_the_comfyui_page_and_nothing_else(private, monkeypatch):
    monkeypatch.setattr(runtime.stop_button, "REPOSITORY_URL", runtime.stop_button.REPOSITORY_URL)  # Put back after the test changes it.
    from aiohttp import web, ClientSession, CookieJar
    from aiohttp.test_utils import TestServer
    import gzip

    async def scenario():
        page = b"<!doctype html><html><HEAD><title>ComfyUI</title></HEAD><body><div id='vue-app'></div></body></html>"
        asked = []

        async def backend(request):
            asked.append((request.path, request.headers.get("Accept-Encoding")))
            if request.path == "/packed":
                return web.Response(body=gzip.compress(page), content_type="text/html", headers={"Content-Encoding": "gzip"})
            if request.path.startswith("/api/"):
                return web.json_response({"html": "</head>"})
            return web.Response(body=page, content_type="text/html", headers={"ETag": '"abc"'})

        app = web.Application()
        app.router.add_route("*", "/{path:.*}", backend)
        tag = (b'<script defer src="/_colab/stop.js"></script><script defer src="/_colab/models.js"></script>'
               b'<script defer src="/_colab/notices.js"></script></HEAD>')
        async with TestServer(app) as upstream:
            config = {"mode": "tunnel", "cookie_secret": "test-cookie-secret"}
            proxy = runtime.proxy.create_proxy(config, str(upstream.make_url("/")).rstrip("/"), secure_cookie=False)
            async with TestServer(proxy) as server:
                async with ClientSession(cookie_jar=CookieJar(unsafe=True), auto_decompress=False) as client:
                    signed_in(client, server)
                    for route in ("/", "/index.html"):
                        async with client.get(server.make_url(route), headers={"Accept-Encoding": "identity"}) as res:
                            body = await res.read()
                            # (A local filtering proxy may add a script of its own to HTML, so no exact comparison.)
                            assert res.status == 200 and body.count(tag) == 1 and body.endswith(tag + page.split(b"</HEAD>")[1])
                            assert body.startswith(page.split(b"</HEAD>")[0]) and res.headers["Cache-Control"] == "no-store"
                    # The page still travels compressed, and ComfyUI is asked for it plain so it can be changed.
                    async with client.get(server.make_url("/"), headers={"Accept-Encoding": "gzip, br"}) as res:
                        packed = await res.read()
                        assert (gzip.decompress(packed) if res.headers.get("Content-Encoding") == "gzip" else packed).count(tag) == 1
                    assert [encoding for path, encoding in asked if path in ("/", "/index.html")] == ["identity"] * 3
                    # Only that page: not other HTML, not data that mentions a head, not a page that arrives packed.
                    for route in ("/docs/page.html", "/packed"):
                        async with client.get(server.make_url(route), headers={"Accept-Encoding": "identity"}) as res:
                            assert b"/_colab/stop.js" not in await res.read()
                    async with client.get(server.make_url("/api/x"), headers={"Accept-Encoding": "identity"}) as res:
                        assert await res.json() == {"html": "</head>"}
                    async with client.post(server.make_url("/"), data=b"x") as res:
                        assert b"/_colab/stop.js" not in await res.read()
                    # The script: the button's texts in this language, and only for a browser that is let in.
                    async with client.get(server.make_url(runtime.stop_button.STOP_SCRIPT_PATH), headers={"Accept-Encoding": "identity"}) as res:
                        script = await res.text()
                        assert res.status == 200 and res.content_type == "application/javascript"
                        for text in ("停止", "接続を解除してランタイムを削除", "接続を解除", "キャンセル"):
                            assert json.dumps(text) in script
                        assert "__TEXTS__" not in script and "__STOP_PATH__" not in script and '"/_colab/stop"' in script
                        # The link to the repository opens outside the page and tells that page nothing.
                        assert f'const repository = "{runtime.stop_button.REPOSITORY_URL}";' in script and "__REPOSITORY__" not in script
                        assert runtime.stop_button.REPOSITORY_URL.startswith("https://github.com/") and 'rel = "noopener noreferrer"' in script
                        assert json.dumps(runtime.messages.t("menu.repository")) in script
                        # Outputs as a ZIP, from the same dialog.
                        assert json.dumps(runtime.messages.t("menu.zip")) in script and '"/_colab/outputs.zip"' in script
                async with ClientSession() as stranger:
                    for route in (runtime.stop_button.STOP_SCRIPT_PATH, runtime.stop_button.STOP_PATH):
                        async with stranger.get(server.make_url(route)) as res:
                            assert res.status == 401
                    async with stranger.post(server.make_url(runtime.stop_button.STOP_PATH), json={"delete_runtime": True}) as res:
                        assert res.status == 401
        assert not (private / "stop-request.json").exists()
        assert runtime.stop_button.with_stop_button(b"no head here") == b"no head here"
        for address in ("", "javascript:alert(1)", "http://github.com/x/y"):  # Nothing but an https address is linked.
            runtime.stop_button.REPOSITORY_URL = address
            assert 'const repository = "";' in runtime.stop_button.stop_button_script()
    asyncio.run(scenario())


def test_page_tools_are_only_for_a_signed_in_browser_and_take_only_json(private, monkeypatch, storage):
    from aiohttp import web, ClientSession, CookieJar
    from aiohttp.test_utils import TestServer
    (runtime.paths.BASE / "output/sub").mkdir(parents=True)
    (runtime.paths.BASE / "output/sub/image.png").write_bytes(b"png" * 100)
    (runtime.paths.BASE / "output/_output_images_will_be_put_here").write_bytes(b"")

    async def scenario():
        app = web.Application()
        async def backend(request):
            return web.Response(text="ComfyUI")

        app.router.add_route("*", "/{path:.*}", backend)
        tools = [runtime.page_tools.MODELS_SCRIPT_PATH, runtime.page_tools.NOTICES_SCRIPT_PATH, "/_colab/models/folders",
                 "/_colab/models/download", "/_colab/models/ledger", "/_colab/notices", "/_colab/outputs", "/_colab/outputs.zip"]
        async with TestServer(app) as upstream:
            config = {"mode": "tunnel", "cookie_secret": "test-cookie-secret"}
            proxy = runtime.proxy.create_proxy(config, str(upstream.make_url("/")).rstrip("/"), secure_cookie=False)
            async with TestServer(proxy) as server:
                async with ClientSession() as stranger:
                    for route in tools:
                        async with stranger.get(server.make_url(route)) as res:
                            assert res.status == 401, route
                async with ClientSession(cookie_jar=CookieJar(unsafe=True)) as client:
                    signed_in(client, server)
                    async with client.get(server.make_url(runtime.page_tools.MODELS_SCRIPT_PATH)) as res:
                        script = await res.text()
                        assert res.status == 200 and res.content_type == "application/javascript" and "__" not in script
                        assert json.dumps(runtime.messages.t("model_menu.where_ledger")) in script
                    async with client.get(server.make_url(runtime.page_tools.NOTICES_SCRIPT_PATH)) as res:
                        assert json.dumps(runtime.messages.t("notices.drive_api")) in await res.text() and "__" not in await res.text()
                    # A form of another site cannot send JSON, so nothing else is taken.
                    async with client.post(server.make_url("/_colab/models/download"), data="url=x",
                                           headers={"Content-Type": "application/x-www-form-urlencoded"}) as res:
                        assert res.status == 415
                    async with client.post(server.make_url("/_colab/models/download"), json={"url": "x" * 9000}) as res:
                        assert res.status == 400
                    async with client.post(server.make_url("/_colab/models/cancel"), json={},
                                           headers={"Origin": "https://evil.example"}) as res:
                        assert res.status == 403
                    # Without the model helper: no notices, and a download says it cannot start.
                    async with client.get(server.make_url("/_colab/notices?after=0")) as res:
                        assert await res.json() == {"last": 0, "notices": []}
                    async with client.post(server.make_url("/_colab/models/download"),
                                           json={"url": "https://huggingface.co/a/b/blob/main/m.safetensors", "folder": "vae",
                                                 "where": "drive"}) as res:
                        assert res.status == 503
                    async with client.get(server.make_url("/_colab/models/download")) as res:
                        assert (await res.json())["state"] == "idle"
                    # The outputs: how many and how large, then the ZIP itself, without the placeholder.
                    async with client.get(server.make_url("/_colab/outputs")) as res:
                        assert await res.json() == {"files": 1, "bytes": 300}
                    async with client.get(server.make_url("/_colab/outputs.zip")) as res:
                        assert res.status == 200 and res.content_type == "application/zip"
                        assert "attachment" in res.headers["Content-Disposition"]
                        import zipfile
                        with zipfile.ZipFile(io.BytesIO(await res.read())) as archive:
                            assert archive.namelist() == ["sub/image.png"] and archive.read("sub/image.png") == b"png" * 100
    asyncio.run(scenario())


def test_stop_button_leaves_a_request_only_for_a_signed_in_browser_of_this_site(private):
    from aiohttp import web, ClientSession, CookieJar
    from aiohttp.test_utils import TestServer

    async def scenario():
        reached = []

        async def backend(request):
            reached.append(request.path)
            return web.Response(text="ComfyUI")

        app = web.Application()
        app.router.add_route("*", "/{path:.*}", backend)
        request_file = private / "stop-request.json"
        async with TestServer(app) as upstream:
            config = {"mode": "tunnel", "cookie_secret": "test-cookie-secret"}
            proxy = runtime.proxy.create_proxy(config, str(upstream.make_url("/")).rstrip("/"), secure_cookie=False)
            async with TestServer(proxy) as server:
                async with ClientSession(cookie_jar=CookieJar(unsafe=True)) as client:
                    signed_in(client, server)
                    stop = server.make_url(runtime.stop_button.STOP_PATH)
                    async with client.get(stop) as res:
                        assert res.status == 200 and await res.json() == {"state": "idle"}
                    # Another site open in the same browser cannot stop anything, or delete the runtime.
                    async with client.post(stop, json={"delete_runtime": True}, headers={"Origin": "https://evil.example"}) as res:
                        assert res.status == 403
                    for body in (b"", b"not json", b"[]", b'{"delete_runtime": "yes"}', b'{"delete_runtime": true}' + b" " * 300):
                        async with client.post(stop, data=body) as res:
                            assert res.status == 400, body
                    assert not request_file.exists()
                    async with client.post(stop, json={"delete_runtime": False}) as res:
                        assert res.status == 202 and await res.json() == {"state": "pending"}
                    assert json.loads(request_file.read_text()) == {"delete_runtime": False}
                    async with client.post(stop, json={"delete_runtime": True}) as res:
                        assert res.status == 202
                    assert json.loads(request_file.read_text()) == {"delete_runtime": True}
                    # The notebook could not save: the page is told, and may ask again.
                    request_file.unlink()
                    runtime.filesystem.private_write(private / "stop-status.json", '{"state": "failed"}')
                    async with client.get(stop) as res:
                        assert await res.json() == {"state": "failed"}
                    async with client.post(stop, json={"delete_runtime": False}) as res:
                        assert await res.json() == {"state": "pending"}
        assert reached == []  # None of this is ComfyUI's business.
    asyncio.run(scenario())


def test_stop_request_is_carried_out_by_the_notebook_and_deletes_the_runtime_only_when_asked(private, monkeypatch, capsys):
    done = []
    monkeypatch.setattr(runtime.service, "stop", lambda config, save=True: done.append(("stop", save)))
    monkeypatch.setattr(runtime.stop_button, "delete_colab_runtime", lambda: done.append("delete"))
    config = {"drive_folder": "ComfyUI-Colab", "mode": "tunnel"}
    assert runtime.stop_button.carry_out_stop_request(config) is False and done == []  # Nothing was asked.
    runtime.stop_button.request_stop(False)
    assert runtime.stop_button.stop_request_state() == "pending"
    assert runtime.stop_button.carry_out_stop_request(config) is True and done == [("stop", True)]
    done.clear()
    runtime.stop_button.request_stop(True)
    assert runtime.stop_button.carry_out_stop_request(config) is True and done == [("stop", True), "delete"]  # Saved first.

    def failing_stop(config, save=True):
        raise RuntimeError("Drive is full")
    done.clear()
    monkeypatch.setattr(runtime.service, "stop", failing_stop)
    runtime.stop_button.request_stop(True)
    # The save failed: ComfyUI keeps running, the page hears about it, and the runtime is not deleted.
    assert runtime.stop_button.carry_out_stop_request(config) is False and done == []
    assert runtime.stop_button.stop_request_state() == "failed" and not (private / "stop-request.json").exists()
    assert "停止できませんでした" in capsys.readouterr().out
    assert runtime.stop_button.carry_out_stop_request(config) is False  # Not tried again until asked again.
    runtime.stop_button.request_stop(False)
    assert runtime.stop_button.stop_request_state() == "pending"


def test_starting_watches_for_the_stop_button_and_stopping_ends_the_watch(tmp_path, monkeypatch):
    import threading
    started = StartedProcesses(tmp_path, monkeypatch, proxy_answer=401)
    runtime.filesystem.private_write(tmp_path / "stop-request.json", '{"delete_runtime": true}')  # Left over from before.
    config = {"drive_folder": "ComfyUI-Colab"}
    runtime.service.start(config, "tunnel")
    assert started.followed == [config] and not (tmp_path / "stop-request.json").exists()
    # The watch itself: it keeps looking until the request is carried out or the notebook stops.
    monkeypatch.undo()
    monkeypatch.setattr(runtime.paths, "PRIVATE", tmp_path)
    monkeypatch.setattr(runtime.paths, "CONFIG", tmp_path / "session.json")
    looked = threading.Event()
    monkeypatch.setattr(runtime.stop_button, "carry_out_stop_request", lambda config: looked.set())
    monkeypatch.setattr(runtime.stop_button, "STOP_WATCH_SECONDS", 0.05)
    before = threading.active_count()
    runtime.stop_button.follow_stop_requests(config)
    assert looked.wait(5)
    watch = runtime.stop_button.STOP_WATCH[0]
    monkeypatch.setattr(os, "killpg", lambda pid, sig: None, raising=False)
    runtime.filesystem.private_write(tmp_path / "stop-request.json", '{"delete_runtime": false}')
    runtime.service.stop(config, save=False)
    assert watch.is_set() and not (tmp_path / "stop-request.json").exists() and not (tmp_path / "stop-status.json").exists()
    for _ in range(50):
        if threading.active_count() <= before:
            break
        threading.Event().wait(0.1)
    assert threading.active_count() <= before


@pytest.mark.parametrize("config", [{"mode": "tunnel", "cookie_secret": "test-cookie-secret"},
                                    {"mode": "colab", "origins": ["https://8189-abc.prod.colab.dev"]}])
def test_proxy_takes_only_the_opening_of_the_page_from_other_sites(config, capsys):
    from aiohttp import web, ClientSession, CookieJar
    from aiohttp.test_utils import TestServer

    async def scenario():
        reached = []

        async def backend(request):
            # A ComfyUI from before it refused cross-site requests itself.
            reached.append((request.method, request.path, request.headers.get("Sec-Fetch-Site")))
            return web.Response(text="ComfyUI", content_type="text/html")

        app = web.Application()
        app.router.add_route("*", "/{path:.*}", backend)
        async with TestServer(app) as upstream:
            proxy = runtime.proxy.create_proxy(config, str(upstream.make_url("/")).rstrip("/"), secure_cookie=False)
            async with TestServer(proxy) as server:
                async with ClientSession(cookie_jar=CookieJar(unsafe=True)) as client:
                    signed_in(client, server)

                    async def status(method, route, **fetch):
                        headers = {"Sec-Fetch-" + name.capitalize(): value for name, value in fetch.items()}
                        async with client.request(method, server.make_url(route), headers=headers) as res:
                            return res.status

                    # What a page on another site can make this browser send, with its sign-in attached.
                    for site in ("cross-site", "same-site"):
                        assert await status("GET", "/api/manager/reboot", site=site, mode="navigate", dest="document") == 403  # A link.
                        assert await status("GET", "/api/view?filename=x.png", site=site, mode="no-cors", dest="image") == 403  # An image.
                        assert await status("GET", "/", site=site, mode="navigate", dest="iframe") == 403  # A frame.
                        assert await status("GET", "/", site=site, mode="no-cors", dest="script") == 403
                        assert await status("POST", "/", site=site, mode="navigate", dest="document") == 403  # A form.
                        assert await status("GET", runtime.stop_button.STOP_PATH, site=site, mode="cors", dest="empty") == 403
                    assert reached == []
                    # Opening the page from a link elsewhere (Colab's output, a sign-in page) is the one thing taken.
                    for route in ("/", "/?workflow=1", "/index.html"):
                        assert await status("GET", route, site="cross-site", mode="navigate", dest="document") == 200
                    assert [entry[2] for entry in reached if entry[1] == "/"] == [None, None]  # ComfyUI is not told to refuse it.
                    # The page's own requests, an address typed in, and programs that are not browsers.
                    assert await status("GET", "/api/queue", site="same-origin", mode="cors", dest="empty") == 200
                    assert await status("POST", "/api/prompt", site="same-origin", mode="cors", dest="empty") == 200
                    assert await status("GET", "/api/view?filename=x.png", site="none", mode="navigate", dest="document") == 200
                    assert await status("GET", "/api/view?filename=x.png") == 200
    asyncio.run(scenario())
    assert "別のサイトからの要求を拒否しました: GET /api/manager/reboot（Sec-Fetch-Site: cross-site）" in capsys.readouterr().out


def test_proxy_keeps_its_sign_in_cookie_and_its_pages_out_of_other_hands(capsys):
    from aiohttp import web, ClientSession, CookieJar
    from aiohttp.test_utils import TestServer

    async def scenario():
        async def backend(request):
            response = web.Response(text="<html><head></head><body>ComfyUI</body></html>", content_type="text/html")
            if request.path == "/node":
                # A custom node answering with cookies of its own choosing.
                for cookie in ("comfy_colab=replaced; Path=/", runtime.proxy.COOKIE + "=replaced; Path=/; Secure",
                               "CF_Authorization=replaced; Path=/", "node-setting=kept; Path=/"):
                    response.headers.add("Set-Cookie", cookie)
                response.headers["Content-Security-Policy"] = "img-src 'self'"
            if request.path == "/framed-by-comfyui":
                response.headers["X-Frame-Options"] = "DENY"
            return response

        app = web.Application()
        app.router.add_route("*", "/{path:.*}", backend)
        async with TestServer(app) as upstream:
            config = {"mode": "tunnel", "cookie_secret": "test-cookie-secret"}
            proxy = runtime.proxy.create_proxy(config, str(upstream.make_url("/")).rstrip("/"), secure_cookie=False)
            async with TestServer(proxy) as server:
                async with ClientSession(cookie_jar=CookieJar(unsafe=True)) as client:
                    signed_in(client, server)
                    async with client.get(server.make_url("/node")) as res:
                        assert res.headers.getall("Set-Cookie") == ["node-setting=kept; Path=/"]
                        # (A local filtering proxy may merge or rewrite policies, so look for the directive.)
                        policies = " ; ".join(res.headers.getall("Content-Security-Policy"))
                        assert "frame-ancestors 'self'" in policies and "img-src 'self'" in policies
                    # Still signed in: the node did not replace the cookie.
                    for route in ("/", "/api/queue", "/assets/index-CrctFnrp.js"):
                        async with client.get(server.make_url(route)) as res:
                            assert res.status == 200
                            assert "frame-ancestors 'self'" in " ; ".join(res.headers.getall("Content-Security-Policy"))
                            assert res.headers["X-Frame-Options"] == "SAMEORIGIN"
                    async with client.get(server.make_url("/framed-by-comfyui")) as res:
                        assert res.headers.getall("X-Frame-Options") == ["DENY"]  # ComfyUI's stricter word stands.
                    # A signed-in visitor's refused requests are noted, but only so many a minute.
                    for _ in range(50):
                        async with client.post(server.make_url("/prompt"), headers={"Origin": "https://evil.example"}) as res:
                            assert res.status == 403
                async with ClientSession() as stranger:
                    for _ in range(5):
                        async with stranger.post(server.make_url(runtime.pairing.PAIRING_PATH), data={"code": "1"},
                                                 headers={"Origin": "https://stranger.example"}) as res:
                            assert res.status == 403
    asyncio.run(scenario())
    log = capsys.readouterr().out
    assert log.count("Origin https://evil.example") == 30 and "stranger.example" not in log


@pytest.fixture
def view_commands(storage, monkeypatch):
    """Record what preparing the read-only view of Drive's models runs, without running it."""
    state = {"mounted": False, "installed": False, "commands": [], "fail": None}

    def run(args, **kwargs):
        args = list(map(str, args))
        state["commands"].append((args, bool(kwargs.get("app"))))
        if state["fail"] and state["fail"] in args:
            raise RuntimeError("fuse: failed to open /dev/fuse: Permission denied")
        if args[:2] == ["apt-get", "install"]:
            state["installed"] = True
        if args[0] == "bindfs":
            state["mounted"] = True

    def unmount(args, **kwargs):
        state["commands"].append((list(map(str, args)), False))
        state["mounted"] = False

    monkeypatch.setattr(runtime.paths, "DRIVE_MODELS", storage_root(storage) / "drive-models")
    monkeypatch.setattr(runtime.commands, "run", run)
    monkeypatch.setattr(subprocess, "run", unmount)
    monkeypatch.setattr(shutil, "which", lambda name: "/usr/bin/bindfs" if state["installed"] else None)
    monkeypatch.setattr(os.path, "ismount", lambda path: state["mounted"])
    monkeypatch.setattr(os, "geteuid", lambda: runtime.paths.DRIVE_MODELS.stat().st_uid, raising=False)
    monkeypatch.setattr(runtime.dependencies, "APT_INDEX_REFRESHED", [])
    return state


def storage_root(storage):
    return runtime.paths.PRIVATE.parent


def test_direct_access_shows_the_application_only_the_models_folder_read_only(storage, view_commands):
    runtime.drive.show_drive_models(storage)
    commands = view_commands["commands"]
    source = str(runtime.drive.drive_root(storage) / "models")
    # bindfs is installed without the FUSE tools it merely recommends: Drive is mounted with the ones in place.
    assert commands[:2] == [(["apt-get", "update", "-qq"], False),
                            (["apt-get", "install", "-y", "-qq", "--no-install-recommends", "bindfs"], False)]
    mount, as_root = commands[2]
    assert not as_root and mount[0] == "bindfs" and mount[-2:] == [source, str(runtime.paths.DRIVE_MODELS)]
    assert "-r" in mount and "--force-user=comfy" in mount and "--perms=a=rX" in mount and mount[mount.index("-o") + 1] == "allow_other"
    # Not Drive, not the folder above the models: only that one folder.
    assert Path(source).name == "models" and Path(source).parent.name == "ComfyUI-Colab"
    # The application user is made to look in before anything relies on it.
    assert commands[3] == (["ls", str(runtime.paths.DRIVE_MODELS)], True)
    assert runtime.paths.DRIVE_MODELS.parent != runtime.paths.BASE and runtime.paths.BASE not in runtime.paths.DRIVE_MODELS.parents
    commands.clear()
    runtime.drive.show_drive_models(storage)  # Already there: nothing is run again.
    assert commands == []
    runtime.drive.hide_drive_models()
    assert commands == [(["umount", str(runtime.paths.DRIVE_MODELS)], False)] and not view_commands["mounted"]


@pytest.mark.parametrize("failing", ["bindfs", "ls"])
def test_direct_access_that_cannot_be_prepared_says_how_to_copy_instead(storage, view_commands, failing):
    view_commands["fail"] = failing
    with pytest.raises(RuntimeError) as failure:
        runtime.drive.show_drive_models(storage)
    assert "MODEL_ACCESS" in str(failure.value) and "copy" in str(failure.value) and "Permission denied" in str(failure.value)
    assert not view_commands["mounted"]  # Nothing half-mounted is left.


def test_direct_access_refuses_a_place_someone_else_prepared(storage, view_commands):
    runtime.paths.DRIVE_MODELS.mkdir()
    (runtime.paths.DRIVE_MODELS / "planted").write_text("x")
    with pytest.raises(RuntimeError, match="MODEL_ACCESS"):
        runtime.drive.show_drive_models(storage)
    assert not any(args[0] == "bindfs" for args, _ in view_commands["commands"])


def test_models_are_listed_or_copied_as_setup_chose(storage, view_commands, monkeypatch, capsys):
    asked = []
    monkeypatch.setattr(runtime.app_tree, "app_action", lambda action, *args, **kwargs: asked.append((action, *map(str, args))) or b"")
    models = runtime.drive.drive_root(storage) / "models"
    (models / "loras").mkdir()
    (models / "loras/style.safetensors").write_bytes(b"lora")
    # Fetched when used: nothing is copied or linked, ComfyUI lists Drive's models through the view.
    assert runtime.drive.sync_models({**storage, "model_access": "fetch"}) == 0
    assert asked == [] and view_commands["mounted"]
    assert runtime.messages.t("models.listed_from_drive") in capsys.readouterr().out
    assert runtime.drive.sync_models({**storage, "model_access": "copy"}) == 1
    assert [entry[:2] for entry in asked] == [("put", "models/loras/style.safetensors")]
    asked.clear()
    # A runtime set up before the choice existed copies too.
    assert runtime.drive.sync_models(storage) == 1 and asked[0][0] == "put"


def test_comfyui_lists_the_runtime_models_first_then_drive_through_the_view(storage, tmp_path, monkeypatch):
    # The link from ComfyUI's own models folder is not what this is about, and may not be allowed here.
    monkeypatch.setattr(Path, "symlink_to", lambda self, target, target_is_directory=False: None)
    view = tmp_path / "view"
    (view / "loras").mkdir(parents=True)
    (view / "ipadapter").mkdir()
    (view / ".hidden").mkdir()
    (view / "configs").mkdir()
    # Settings of models.yaml and the folder of node code are not kinds of model, whatever Drive has.
    for name in ("custom_nodes", "base_path", "is_default"):
        (view / name).mkdir()
    (runtime.paths.BASE / "environment/ComfyUI").mkdir(parents=True)
    runtime.app_tree.app_tree_action("prepare", [str(view)], None, io.BytesIO())
    listed = json.loads((runtime.paths.BASE / "models.yaml").read_text())
    assert list(listed) == ["colab_drive_cache", "colab_drive"] and listed["colab_drive_cache"]["is_default"]
    assert listed["colab_drive_cache"]["base_path"] == str(runtime.paths.BASE / "models")
    drive = listed["colab_drive"]
    assert drive["base_path"] == str(view) and "is_default" not in drive
    assert drive["ipadapter"] == "ipadapter" and drive["loras"] == "loras" and ".hidden" not in drive and "configs" not in drive
    assert "custom_nodes" not in drive
    # Copied instead: only the runtime's own models.
    runtime.app_tree.app_tree_action("prepare", [], None, io.BytesIO())
    assert list(json.loads((runtime.paths.BASE / "models.yaml").read_text())) == ["colab_drive_cache"]


def test_the_application_user_moves_to_its_working_folder_itself(monkeypatch):
    # Root does not enter a folder the application user can write: env moves there after setpriv.
    monkeypatch.setattr(runtime.commands, "drops_privileges", lambda: True)
    command, cwd = runtime.commands.app_launch(["git", "status"], "/content/comfy-session/environment/ComfyUI")
    assert cwd is None and command[0] == runtime.commands.SETPRIV
    assert command[command.index("--") + 1:] == [runtime.commands.ENV, "--chdir", "/content/comfy-session/environment/ComfyUI",
                                                 "--", "git", "status"]
    assert runtime.commands.app_launch(["git"], None) == (runtime.commands.app_command(["git"]), None)
    monkeypatch.setattr(runtime.commands, "drops_privileges", lambda: False)
    assert runtime.commands.app_launch(["git"], "/somewhere") == (["git"], "/somewhere")


def test_the_dialogs_open_below_their_buttons_and_close_on_a_click_outside():
    # ComfyUI's CSS sets the margin of dialogs to 0, which would put them in the top left corner.
    stop = runtime.stop_button.stop_button_script()
    models = runtime.page_tools.models_script()
    for script in (stop, models):
        assert "__ANCHOR_POPUP__" not in script and "const anchorPopup" in script and "showModal" in script
        assert "open();" in script
    assert "anchorPopup(dialog, button, () => !busy)" in stop


def test_outputs_are_summed_and_zipped_without_links_or_the_placeholder(storage, tmp_path):
    output = runtime.paths.BASE / "output"
    (output / "day").mkdir(parents=True)
    (output / "day/a.png").write_bytes(b"a" * 10)
    (output / "b.mp4").write_bytes(b"b" * 5)
    (output / "_output_images_will_be_put_here").write_bytes(b"")
    (tmp_path / "secret").write_bytes(b"not an output")
    try:
        (output / "key").symlink_to(tmp_path / "secret")
    except OSError:
        pass  # This account may not create symbolic links: the rest still holds.
    sink = io.BytesIO()
    runtime.app_tree.app_tree_action("output-summary", [], None, sink)
    assert json.loads(sink.getvalue()) == {"files": 2, "bytes": 15}
    sink = io.BytesIO()
    runtime.app_tree.app_tree_action("zip-output", [], None, sink)
    import zipfile
    with zipfile.ZipFile(io.BytesIO(sink.getvalue())) as archive:
        assert sorted(archive.namelist()) == ["b.mp4", "day/a.png"]


def test_notebook_offers_the_choice_and_releases_the_view_before_unmounting_drive(monkeypatch):
    settings, setup, stop = notebook_cell("DRIVE_FOLDER_NAME"), notebook_cell("runtime.setup("), notebook_cell("STOP_NOW = False")
    assert 'MODEL_ACCESS = "fetch" #@param ["fetch", "copy"]' in settings
    assert "model_access=MODEL_ACCESS" in setup
    assert stop.index("runtime.hide_drive_models()") < stop.index("drive.flush_and_unmount()")
    order = []
    monkeypatch.setattr(runtime.drive, "hide_drive_models", lambda: order.append("hide"))
    from types import SimpleNamespace
    monkeypatch.setitem(sys.modules, "google.colab", SimpleNamespace(
        drive=SimpleNamespace(flush_and_unmount=lambda: order.append("unmount")),
        runtime=SimpleNamespace(unassign=lambda: order.append("unassign"))))
    runtime.stop_button.delete_colab_runtime()
    assert order == ["hide", "unmount", "unassign"]


def test_download_progress_is_a_bar_in_the_notebook_and_plain_lines_elsewhere(monkeypatch, capsys):
    from types import SimpleNamespace
    megabyte = 1048576
    monkeypatch.setitem(sys.modules, "tqdm", None)
    monkeypatch.setitem(sys.modules, "tqdm.auto", None)  # Not installed.
    plain = runtime.downloads.progress_bar(200 * megabyte, "x")
    for _ in range(50):
        plain.update(4 * megabyte)
    plain.close()
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 10 and lines[0] == runtime.messages.t("download.progress", done=20, total=200, percent=10)
    assert lines[-1] == runtime.messages.t("download.progress", done=200, total=200, percent=100)
    unknown = runtime.downloads.progress_bar(0, "x")  # The site did not say how large the file is.
    for _ in range(300):
        unknown.update(4 * megabyte)
    assert capsys.readouterr().out.splitlines() == [runtime.messages.t("download.progress_size", done=512), runtime.messages.t("download.progress_size", done=1024)]
    bars = []

    class Bar:
        def __init__(self, **options):
            self.options, self.updates, self.closed = options, [], False
            bars.append(self)

        def update(self, amount):
            self.updates.append(amount)

        def close(self):
            self.closed = True

    monkeypatch.setitem(sys.modules, "tqdm", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "tqdm.auto", SimpleNamespace(tqdm=Bar))
    bar = runtime.downloads.progress_bar(200 * megabyte, "x")
    assert bar is bars[0] and bar.options["total"] == 200 * megabyte and bar.options["unit"] == "B" and bar.options["unit_scale"]
    assert runtime.downloads.progress_bar(0, "x").options["total"] is None


@pytest.mark.parametrize("failing", [False, True])
def test_model_download_reports_its_progress_and_always_ends_the_bar(storage, monkeypatch, failing):
    bars = []

    class Bar:
        def __init__(self, total, label):
            self.total, self.done, self.closed = total, 0, False
            bars.append(self)

        def update(self, amount):
            self.done += amount

        def close(self):
            self.closed = True

    class Response:
        def __init__(self):
            self.headers = {"Content-Type": "application/octet-stream", "Content-Length": "9"}
            self.pieces = [b"abc", b"def"] + ([OSError("connection reset")] if failing else [b"ghi"])

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def read(self, size):
            piece = self.pieces.pop(0) if self.pieces else b""
            if isinstance(piece, Exception):
                raise piece
            return piece

    monkeypatch.setattr(runtime.downloads, "progress_bar", Bar)
    monkeypatch.setattr(runtime.downloads, "open_download", lambda url, token, seen=None: Response())
    link = "https://huggingface.co/a/b/blob/main/m.safetensors"
    if failing:
        with pytest.raises(RuntimeError):
            runtime.downloads.download(storage, link, "vae", where="ledger")
        assert not [p for p in (runtime.paths.BASE / "models").rglob("*") if p.is_file()]
    else:
        key, message = runtime.downloads.download(storage, link, "vae", where="ledger")
        import hashlib
        assert hashlib.sha256(b"abcdefghi").hexdigest() in message
    assert bars[0].total == 9 and bars[0].done == (6 if failing else 9) and bars[0].closed


def test_downloads_for_the_page_send_their_progress_instead_of_drawing_a_bar(storage, monkeypatch):
    fake_requests(monkeypatch, [{"data": b"page model", "headers": {"Content-Length": "10"}}])
    events = []
    progress = runtime.downloads.Progress(events.append)
    key, _ = runtime.downloads.download(storage, "https://huggingface.co/a/b/blob/main/m.safetensors", "vae", "", "drive",
                                        progress=progress, copy_now=False)
    assert progress.bar is None and events[0]["state"] == "running" and events[0]["total"] == 10
    # Copying to Drive is left to whoever asked: the helper copies it in the background.
    assert not (runtime.drive.drive_root(storage) / "models" / key).exists()
    assert key in runtime.ledger.read_ledger(runtime.drive.drive_root(storage) / "model-sources.json")


def test_model_for_this_runtime_only_never_reaches_drive(storage, monkeypatch, capsys):
    drive_models = runtime.drive.drive_root(storage) / "models"
    link = "https://huggingface.co/author/repo/blob/main/split/model.safetensors"
    fake_requests(monkeypatch, [{"data": b"runtime model"}])
    runtime.downloads.fetch_model(storage, link, "vae", where="runtime")
    local = runtime.paths.BASE / "models/vae/model.safetensors"
    assert local.read_bytes() == b"runtime model"
    assert not (drive_models / "vae").exists() and list(drive_models.rglob("*")) == []
    assert "vae/model.safetensors" in capsys.readouterr().out
    assert not (runtime.drive.drive_root(storage) / "model-sources.json").exists()
    # Saving the environment sends the runtime's new models to Drive, but not this one.
    (runtime.paths.BASE / "models/vae/from-manager.safetensors").write_bytes(b"downloaded in ComfyUI")
    runtime.drive.save_new_cache_models(storage, force=True)
    assert sorted(p.name for p in (drive_models / "vae").iterdir()) == ["from-manager.safetensors"]
    # The same name again is refused before and after downloading.
    opener, _ = fake_requests(monkeypatch, [{"data": b"again"}])
    with pytest.raises(FileExistsError):
        runtime.downloads.fetch_model(storage, link, "vae", where="runtime")
    assert not opener.calls
    fake_requests(monkeypatch, [{"data": b"served", "headers": {"Content-Disposition": 'attachment; filename="model.safetensors"'}}])
    with pytest.raises(FileExistsError):
        runtime.downloads.fetch_model(storage, "https://civitai.com/api/download/models/12345", "vae", where="runtime")
    assert local.read_bytes() == b"runtime model"
    # A model recorded in the ledger stays off Drive too: it is fetched from its URL when needed.
    fake_requests(monkeypatch, [{"data": b"ledger model"}])
    runtime.downloads.fetch_model(storage, link, "loras", "ledger.safetensors", where="ledger")
    runtime.drive.save_new_cache_models(storage, force=True)
    assert not (drive_models / "loras/ledger.safetensors").exists()
    # Saved for Drive, the same link goes there as well.
    fake_requests(monkeypatch, [{"data": b"kept model"}])
    runtime.downloads.fetch_model(storage, link, "loras", "kept.safetensors")
    assert (drive_models / "loras/kept.safetensors").read_bytes() == b"kept model"


def test_notebook_cells_for_setup_download_and_status_are_as_a_user_needs_them():
    import build_notebook
    setup, download, status = notebook_cell("runtime.setup("), notebook_cell("runtime.fetch_model("), notebook_cell("RUN_CONNECTION_DIAGNOSIS")
    # The long setup log scrolls inside a bounded area, set before anything is printed.
    assert setup.index("setIframeHeight(0, true, {maxHeight: 300})") < setup.index("runtime.setup(")
    assert 'SAVE_TO = "drive" #@param ["drive", "ledger", "runtime"]' in download
    assert "runtime.fetch_model(config, MODEL_URL, MODEL_FOLDER, MODEL_FILENAME, SAVE_TO, tokens)" in download
    assert "tokens = runtime.colab_tokens() if USE_DOWNLOAD_TOKENS else {}" in download and "SHA256" not in download
    assert "helper.log" in notebook_cell("supervisor.log")
    assert "RUN_ISOLATION_CHECK" not in status and "isolation_report" not in status
    # Nothing in the notebook's own text refers to how it used to work.
    for language in ("JP", "EN"):
        text = "\n".join(cell["source"] for cell in build_notebook.build(language)["cells"] if "write_text(" not in cell["source"])
        for phrase in ("従来", "これまで", "as before", "used to"):
            assert phrase not in text, phrase


@pytest.fixture
def saving(storage, monkeypatch):
    """An environment with ComfyUI, two custom nodes and user data, ready to be saved to the stand-in Drive."""
    from types import SimpleNamespace
    monkeypatch.setitem(sys.modules, "fcntl", SimpleNamespace(flock=lambda *args: None, LOCK_EX=0))
    monkeypatch.setattr(runtime.commands, "run", lambda args, **kwargs: "package==1.0\n" if "freeze" in map(str, args) else None)
    comfy = runtime.paths.BASE / "environment/ComfyUI"
    files = {"main.py": "comfyui", ".git/HEAD": "ref: refs/heads/master", "custom_nodes/websocket_image_save.py": "shipped",
             "custom_nodes/NodeA/node.py": "node a", "custom_nodes/NodeA/.git/HEAD": "a", "custom_nodes/NodeB/__init__.py": "node b",
             "user/default/workflows/first.json": "{}", "user/default/comfy.settings.json": "{}",
             "models/checkpoints/big.safetensors": "not saved here", "output/image.png": "not saved here"}
    for name, content in files.items():
        (comfy / name).parent.mkdir(parents=True, exist_ok=True)
        (comfy / name).write_text(content)
    (comfy / ".git/refs/tags").mkdir(parents=True)  # Empty, and git needs it.
    (runtime.paths.BASE / "environment/runtime.json").write_text("{}")
    config = {**storage, "python": "3.12"}
    drive = runtime.drive.drive_root(config) / "environment"

    def members(component):
        save = json.loads((drive / "latest.json").read_text())
        with tarfile.open(drive / "parts" / save["parts"][component]["file"]) as archive:
            return sorted(archive.getnames())

    def sent():
        return json.loads((runtime.paths.PRIVATE / "checkpoint-status.json").read_text())["sent"]

    return SimpleNamespace(config=config, comfy=comfy, drive=drive, members=members, sent=sent,
                           latest=lambda: json.loads((drive / "latest.json").read_text()))


def test_environment_is_saved_in_parts_each_holding_only_its_own_files(saving):
    assert runtime.environment.checkpoint(saving.config) is True
    save = saving.latest()
    assert set(save["parts"]) == {"core", "user", "state", "node/NodeA", "node/NodeB"} and save["format"] == 2
    assert saving.sent() == sorted(save["parts"])
    # Each part is on Drive under the hash of its content.
    for part in save["parts"].values():
        assert runtime.filesystem.file_hash(saving.drive / "parts" / part["file"]) == part["sha256"] == part["file"][:64]
    assert saving.members("core") == ["ComfyUI", "ComfyUI/.git", "ComfyUI/.git/HEAD", "ComfyUI/.git/refs", "ComfyUI/.git/refs/tags",
                                      "ComfyUI/custom_nodes", "ComfyUI/custom_nodes/websocket_image_save.py", "ComfyUI/main.py"]
    assert saving.members("node/NodeA") == ["ComfyUI/custom_nodes/NodeA", "ComfyUI/custom_nodes/NodeA/.git",
                                            "ComfyUI/custom_nodes/NodeA/.git/HEAD", "ComfyUI/custom_nodes/NodeA/node.py"]
    assert saving.members("user") == ["ComfyUI/user", "ComfyUI/user/default", "ComfyUI/user/default/comfy.settings.json",
                                      "ComfyUI/user/default/workflows", "ComfyUI/user/default/workflows/first.json"]
    assert saving.members("state") == ["requirements.lock.txt", "runtime.json"]
    # Models and outputs are in none of them.
    assert not any("models" in name or "output" in name for part in save["parts"] for name in saving.members(part))


def test_a_save_sends_only_the_parts_that_changed(saving):
    runtime.environment.checkpoint(saving.config)
    first = saving.latest()
    assert runtime.environment.checkpoint(saving.config) is False and runtime.environment.checkpoint(saving.config, force=True) is False
    assert len(list((saving.drive / "generations").iterdir())) == 1  # Nothing changed: no new save.
    # Saving a workflow sends the user's data and nothing else.
    (saving.comfy / "user/default/workflows/second.json").write_text('{"nodes": []}')
    assert runtime.environment.checkpoint(saving.config) is True and saving.sent() == ["user"]
    second = saving.latest()
    assert {name for name in second["parts"] if second["parts"][name] != first["parts"][name]} == {"user"}
    assert "ComfyUI/user/default/workflows/second.json" in saving.members("user")
    # Updating one custom node sends that node.
    (saving.comfy / "custom_nodes/NodeA/node.py").write_text("node a, updated")
    assert runtime.environment.checkpoint(saving.config) is True and saving.sent() == ["node/NodeA"]
    # Installing packages changes the list kept beside ComfyUI.
    runtime.commands.run = lambda args, **kwargs: "package==1.0\nextra==2.0\n" if "freeze" in map(str, args) else None
    assert runtime.environment.checkpoint(saving.config) is True and saving.sent() == ["state"]
    # A removed custom node is no longer part of the save, and nothing needs sending for that.
    shutil.rmtree(saving.comfy / "custom_nodes/NodeB")
    assert runtime.environment.checkpoint(saving.config) is True and saving.sent() == []
    assert "node/NodeB" not in saving.latest()["parts"]
    # A part Drive has lost is sent again when a save is asked for outright.
    lost = saving.drive / "parts" / saving.latest()["parts"]["core"]["file"]
    lost.unlink()
    assert runtime.environment.checkpoint(saving.config) is False and not lost.exists()
    assert runtime.environment.checkpoint(saving.config, force=True) is True and saving.sent() == ["core"]
    assert (saving.drive / "parts" / saving.latest()["parts"]["core"]["file"]).exists()
    # The same files packed twice give the same archive, and so the same name on Drive.
    packed = [io.BytesIO(), io.BytesIO()]
    for sink in packed:
        runtime.app_tree.app_tree_action("archive", ["node/NodeA"], None, sink)
    assert packed[0].getvalue() == packed[1].getvalue() and len(packed[0].getvalue()) > 0


def test_three_saves_are_kept_and_parts_no_save_needs_are_removed(saving):
    (saving.drive).mkdir(parents=True, exist_ok=True)
    (saving.drive / "my-notes.txt").write_text("not the notebook's file")
    for index in range(5):
        (saving.comfy / "user/default/workflows/first.json").write_text(json.dumps({"revision": index}))
        assert runtime.environment.checkpoint(saving.config) is True
        # Two saves in one second would share a name; in use they are minutes apart.
        newest = max((saving.drive / "generations").iterdir(), key=lambda item: item.name)
        newest.rename(newest.with_name(f"2026010{index + 1}T000000Z-{newest.name[17:]}"))
        runtime.environment.discard_old_saves(saving.drive)
    saves = [json.loads(item.read_text()) for item in (saving.drive / "generations").iterdir()]
    assert len(saves) == 3 and saving.latest() in saves
    needed = {part["file"] for save in saves for part in save["parts"].values()}
    assert {item.name for item in (saving.drive / "parts").iterdir()} == needed
    assert len(needed) == 4 + 3  # ComfyUI, two nodes and the package list once; the user's data three times.
    assert (saving.drive / "my-notes.txt").exists()
    # A list that cannot be read: nothing it might need is deleted.
    (saving.drive / "parts" / ("0" * 64 + ".tar.gz")).write_bytes(b"orphan")
    newest = max((saving.drive / "generations").iterdir(), key=lambda item: item.name)
    kept = newest.read_text()
    newest.write_text("{broken")
    runtime.environment.discard_old_saves(saving.drive)
    assert (saving.drive / "parts" / ("0" * 64 + ".tar.gz")).exists()
    newest.write_text(kept)
    runtime.environment.discard_old_saves(saving.drive)
    assert not (saving.drive / "parts" / ("0" * 64 + ".tar.gz")).exists()


def test_saved_parts_come_back_as_the_environment_and_are_not_sent_again(saving):
    runtime.environment.checkpoint(saving.config)
    save = saving.latest()
    before = {path.relative_to(saving.comfy).as_posix(): path.read_text() for path in saving.comfy.rglob("*")
              if path.is_file() and not {"models", "output"} & set(path.relative_to(saving.comfy).parts)}
    shutil.rmtree(runtime.paths.BASE / "environment")  # A new runtime.
    (runtime.paths.BASE / "environment").mkdir()
    (runtime.paths.PRIVATE / "saved-parts.json").unlink()
    remembered = runtime.environment.restore_environment(saving.drive, save)
    after = {path.relative_to(saving.comfy).as_posix(): path.read_text() for path in saving.comfy.rglob("*") if path.is_file()}
    assert after == before and (saving.comfy / ".git/refs/tags").is_dir()
    assert not (runtime.paths.PRIVATE / "restore.tar.gz").exists()
    assert set(remembered) == set(save["parts"]) and all(remembered[name]["file"] == save["parts"][name]["file"] for name in remembered)
    runtime.filesystem.private_write(runtime.paths.PRIVATE / "saved-parts.json", json.dumps(remembered))
    assert runtime.environment.checkpoint(saving.config, force=True) is False  # Drive already has all of it.
    (saving.comfy / "user/default/workflows/first.json").write_text('{"edited": true}')
    assert runtime.environment.checkpoint(saving.config) is True and saving.sent() == ["user"]


def test_restore_refuses_parts_that_are_not_what_the_save_lists(saving):
    runtime.environment.checkpoint(saving.config)
    save = saving.latest()
    shutil.rmtree(runtime.paths.BASE / "environment")
    (runtime.paths.BASE / "environment").mkdir()
    for file, digest in (("../latest.json", "0" * 64), ("0" * 64 + ".tar.gz", "1" * 64), ("part.tar.gz", "part")):
        forged = json.loads(json.dumps(save))
        forged["parts"]["user"] = {"file": file, "sha256": digest}
        with pytest.raises(RuntimeError, match=re.escape(runtime.messages.t("setup.invalid_archive_name"))):
            runtime.environment.restore_environment(saving.drive, forged)
        assert list((runtime.paths.BASE / "environment").iterdir()) == []  # Checked before anything is unpacked.
    part = saving.drive / "parts" / save["parts"]["user"]["file"]
    part.write_bytes(part.read_bytes() + b"tampered")
    with pytest.raises(RuntimeError, match=re.escape(runtime.messages.t("setup.archive_sha256_mismatch"))):
        runtime.environment.restore_environment(saving.drive, save)
    assert not (saving.comfy / "user").exists()


def test_environment_saved_as_one_archive_is_restored_and_then_saved_in_parts(saving):
    # A save made before parts existed: one archive of everything, and a pointer to it.
    whole = saving.drive / "20260101T000000Z-0123456789ab.tar.gz"
    saving.drive.mkdir(parents=True, exist_ok=True)
    with tarfile.open(whole, "w:gz") as archive:
        for child in sorted((runtime.paths.BASE / "environment").iterdir()):
            archive.add(child, arcname=child.name, filter=runtime.environment.archive_filter)
    pointer = {"archive": whole.name, "sha256": runtime.filesystem.file_hash(whole), "python": "3.12", "saved_at": "2026-01-01T00:00:00Z"}
    (saving.drive / "latest.json").write_text(json.dumps(pointer))
    shutil.rmtree(runtime.paths.BASE / "environment")
    (runtime.paths.BASE / "environment").mkdir()
    assert runtime.environment.restore_environment(saving.drive, pointer) == {}
    assert (saving.comfy / "custom_nodes/NodeA/node.py").read_text() == "node a" and (saving.comfy / ".git/refs/tags").is_dir()
    assert not (saving.comfy / "models").exists()
    # The next save is in parts; the old archive stays as an older save until three newer ones exist.
    assert runtime.environment.checkpoint(saving.config, force=True) is True
    assert set(saving.latest()["parts"]) == {"core", "user", "state", "node/NodeA", "node/NodeB"} and whole.exists()
    for index in range(2):
        (saving.comfy / "user/default/workflows/first.json").write_text(json.dumps({"revision": index}))
        runtime.environment.checkpoint(saving.config)
        newest = max((saving.drive / "generations").iterdir(), key=lambda item: item.name)
        newest.rename(newest.with_name(f"2026020{index + 1}T000000Z-{newest.name[17:]}"))
    runtime.environment.discard_old_saves(saving.drive)
    assert not whole.exists() and len(list((saving.drive / "generations").iterdir())) == 3


def test_save_made_while_files_change_is_not_recorded(saving, monkeypatch):
    runtime.environment.checkpoint(saving.config)
    first = saving.latest()
    (saving.comfy / "custom_nodes/NodeA/node.py").write_text("being installed")
    packed = runtime.app_tree.app_action

    def install_continues(action, *args, **kwargs):
        result = packed(action, *args, **kwargs)
        if action == "archive":
            (saving.comfy / "custom_nodes/NodeA/more.py").write_text("arrived while packing")
        return result
    monkeypatch.setattr(runtime.app_tree, "app_action", install_continues)
    with pytest.raises(RuntimeError, match=re.escape(runtime.messages.t("environment.busy"))):
        runtime.environment.checkpoint(saving.config)
    assert saving.latest() == first  # Drive still points to the last complete save.
    monkeypatch.setattr(runtime.app_tree, "app_action", packed)
    assert runtime.environment.checkpoint(saving.config) is True and saving.sent() == ["node/NodeA"]
    assert "ComfyUI/custom_nodes/NodeA/more.py" in saving.members("node/NodeA")


@pytest.mark.parametrize("parts,component", [
    (("runtime.json",), "state"), (("requirements.lock.txt",), "state"),
    (("ComfyUI", "main.py"), "core"), (("ComfyUI", ".git", "objects", "pack", "x.pack"), "core"),
    (("ComfyUI", "custom_nodes", "websocket_image_save.py"), "core"),
    (("ComfyUI", "custom_nodes", "ComfyUI-Manager", "__init__.py"), "node/ComfyUI-Manager"),
    (("ComfyUI", "custom_nodes", ".disabled", "Old", "node.py"), "node/.disabled"),
    (("ComfyUI", "user", "default", "workflows", "a.json"), "user"), (("ComfyUI", "user", "comfyui.db"), "user"),
])
def test_each_file_belongs_to_one_part(parts, component):
    assert runtime.environment.component_of(parts) == component


@pytest.mark.parametrize("component", ["node/", "node/..", "node/a/b", "nodes", "", "user/../core"])
def test_only_known_parts_can_be_packed(saving, component):
    with pytest.raises(ValueError):
        runtime.app_tree.app_tree_action("archive", [component], None, io.BytesIO())


def test_a_ledger_model_is_fetched_from_its_url_and_checked_against_the_ledger(storage, monkeypatch):
    import hashlib
    data = b"model from the ledger"
    book = runtime.ledger.for_config(storage)
    book.record("loras/a.safetensors", "https://huggingface.co/a/b/resolve/" + "c" * 40 + "/a.safetensors",
                "https://huggingface.co/a/b/blob/main/a.safetensors", hashlib.sha256(data).hexdigest(), len(data))
    book.record("loras/bad.safetensors", "https://civitai.com/api/download/models/7", "", "0" * 64, len(data))
    notices = []
    fetcher = runtime.fetching.Fetcher(storage, notify=notices.append)
    opener, _ = fake_requests(monkeypatch, [{"data": data}])
    assert fetcher.ensure_local("loras/a.safetensors") == runtime.paths.BASE / "models/loras/a.safetensors"
    assert (runtime.paths.BASE / "models/loras/a.safetensors").read_bytes() == data
    assert opener.calls[0][0].endswith("/resolve/" + "c" * 40 + "/a.safetensors")
    assert [n["state"] for n in notices][0] == "running" and notices[-1]["state"] == "done" and notices[-1]["source"] == "url"
    # Already there: nothing is downloaded again.
    assert fetcher.ensure_local("loras/a.safetensors") and len(opener.calls) == 1
    # Not what the ledger says: nothing is kept, and with no copy on Drive the node is told why.
    fake_requests(monkeypatch, [{"data": data}])
    with pytest.raises(runtime.ledger.Failure, match=re.escape(runtime.messages.t("fetch.hash_mismatch"))):
        fetcher.ensure_local("loras/bad.safetensors")
    assert not (runtime.paths.BASE / "models/loras/bad.safetensors").exists() and notices[-1]["state"] == "failed"
    # A model on Drive whose URL fails is read from Drive as it is.
    on_drive = runtime.drive.drive_root(storage) / "models/loras/bad.safetensors"
    on_drive.parent.mkdir(parents=True, exist_ok=True)
    on_drive.write_bytes(data)
    fetcher = runtime.fetching.Fetcher({**storage, "model_source": "url"}, notify=notices.append)
    monkeypatch.setattr(fetcher, "_from_drive_copy", lambda *args: (_ for _ in ()).throw(OSError("no pread here")))
    fake_requests(monkeypatch, [{"data": data}])
    assert fetcher.ensure_local("loras/bad.safetensors") is None and notices[-1]["state"] == "fallback"


def test_a_fetch_that_would_fill_the_disk_is_not_tried(storage, monkeypatch):
    runtime.ledger.for_config(storage).record("checkpoints/huge.safetensors", "https://civitai.com/api/download/models/9", "", "", 10 ** 12)
    fetcher = runtime.fetching.Fetcher(storage)
    opener, _ = fake_requests(monkeypatch, [])
    monkeypatch.setattr(fetcher.tree, "free", lambda parts: 50 * 1024 ** 3)
    with pytest.raises(runtime.ledger.Failure, match="1000.0 GB|931.3 GB"):
        fetcher.ensure_local("checkpoints/huge.safetensors")
    assert not opener.calls


def load_model_hooks(monkeypatch, tmp_path, ledger_models, found):
    """model_hooks.py with stand-ins for ComfyUI's folder_paths and model management."""
    import importlib.util
    from types import ModuleType, SimpleNamespace
    runtime_models, view = tmp_path / "runtime-models", tmp_path / "view"
    (runtime_models / "loras").mkdir(parents=True)
    (view / "loras").mkdir(parents=True)
    mirror = tmp_path / "mirror.json"
    mirror.write_text(json.dumps({"version": 1, "models": ledger_models}))
    folder_paths = ModuleType("folder_paths")
    folder_paths.folder_names_and_paths = {"loras": ([str(runtime_models / "loras"), str(view / "loras")], {".safetensors"})}
    folder_paths.map_legacy = lambda name: name
    folder_paths.filter_files_extensions = lambda files, extensions: [f for f in files if Path(f).suffix in extensions]
    folder_paths.get_full_path = lambda folder, name: found.get(name)
    folder_paths.get_filename_list = lambda folder: ["local.safetensors"]
    management = ModuleType("comfy.model_management")
    management.processing_interrupted = lambda: False
    management.InterruptProcessingException = type("InterruptProcessingException", (Exception,), {})
    comfy = ModuleType("comfy")
    comfy.model_management = management
    for name, module in (("folder_paths", folder_paths), ("comfy", comfy), ("comfy.model_management", management)):
        monkeypatch.setitem(sys.modules, name, module)
    for name, value in (("MODELS", runtime_models), ("DRIVE_MODELS", view), ("LEDGER", mirror), ("HELPER", tmp_path / "helper.sock")):
        monkeypatch.setenv("COMFY_COLAB_" + name, str(value))
    spec = importlib.util.spec_from_file_location("model_hooks_under_test", ROOT / "runtime/model_hooks.py")
    hooks = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(hooks)
    hooks.install()
    return hooks, folder_paths, runtime_models, view


def test_comfyui_lists_ledger_models_and_asks_for_them_only_while_a_node_runs(tmp_path, monkeypatch):
    entry = {"url": "https://example/x", "size": 1}
    ledger_models = {"loras/ledger.safetensors": entry, "loras/gone.safetensors": {**entry, "removed": True},
                     "loras/notes.txt": entry, "vae/other.safetensors": entry, "../escape.safetensors": entry}
    found = {}
    hooks, folder_paths, runtime_models, view = load_model_hooks(monkeypatch, tmp_path, ledger_models, found)
    assert folder_paths.get_filename_list("loras") == ["ledger.safetensors", "local.safetensors"]
    asked = []
    monkeypatch.setattr(hooks, "fetch", lambda key, interrupted: asked.append(key) or "ok")
    # Listing and reading metadata outside a run: no download starts.
    assert folder_paths.get_full_path("loras", "ledger.safetensors") is None and asked == []
    results = []

    def node():
        found["on-drive.safetensors"] = str(view / "loras/on-drive.safetensors")
        results.append(folder_paths.get_full_path("loras", "ledger.safetensors"))
        results.append(folder_paths.get_full_path("loras", "on-drive.safetensors"))
        found["here.safetensors"] = str(runtime_models / "loras/here.safetensors")
        results.append(folder_paths.get_full_path("loras", "here.safetensors"))
        hooks.fetch = lambda key, interrupted: "fallback"
        results.append(folder_paths.get_full_path("loras", "on-drive.safetensors"))
    worker = threading.Thread(target=node, name="prompt_worker")
    worker.start()
    worker.join()
    assert results == [str(runtime_models / "loras/ledger.safetensors"), str(runtime_models / "loras/on-drive.safetensors"),
                       str(runtime_models / "loras/here.safetensors"), str(view / "loras/on-drive.safetensors")]
    assert asked == ["loras/ledger.safetensors", "loras/on-drive.safetensors"]  # Not for a model the runtime has.


def test_the_model_helper_gives_comfyui_only_fetching(storage, monkeypatch):
    monkeypatch.setattr(os, "geteuid", lambda: 0, raising=False)
    helper = runtime.helper.Helper(storage)
    assert set(helper.operations(0)) == {"download", "folders", "ledger", "ledger-remove", "notices", "fetch"}
    helper.app_uid = 999
    assert set(helper.operations(999)) == {"fetch"}
    assert helper.operations(1000) == {}
    # Notices are numbered, and only the latest are kept.
    for number in range(runtime.helper.NOTICES_KEPT + 5):
        helper.notices({"state": "running", "name": f"m{number}"})
    kept = helper.notices.after(0)
    assert kept["last"] == runtime.helper.NOTICES_KEPT + 5 and len(kept["notices"]) == runtime.helper.NOTICES_KEPT
    assert [n["name"] for n in helper.notices.after(kept["last"] - 2)["notices"]] == [
        f"m{runtime.helper.NOTICES_KEPT + 3}", f"m{runtime.helper.NOTICES_KEPT + 4}"]
    # The ledger as the page lists it, and removing from it keeps the entry, marked removed.
    runtime.ledger.for_config(storage).record("vae/v.safetensors", "https://civitai.com/api/download/models/3",
                                              "https://civitai.com/models/1?modelVersionId=3", "", 5)
    answers = []
    helper.ledger_listing({}, answers.append, threading.Event())
    assert answers[-1]["models"] == [{"key": "vae/v.safetensors", "page": "https://civitai.com/models/1?modelVersionId=3", "size": 5}]
    helper.ledger_remove({"key": "vae/v.safetensors"}, answers.append, threading.Event())
    assert answers[-1]["result"] == "ok" and runtime.ledger.for_config(storage).entries() == {}
    assert runtime.ledger.read_ledger(runtime.drive.drive_root(storage) / "model-sources.json")["vae/v.safetensors"]["removed"]
