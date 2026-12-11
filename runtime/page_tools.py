"""The Models button and the notices at the bottom right that the proxy adds to ComfyUI's page,
and the requests behind them and behind the stop dialog's ZIP download.

All of it is served by the proxy under /_colab/, behind the same sign-in as ComfyUI. The work
itself is the model helper's (helper.py); the proxy only passes requests on and remembers how
the one download the page started is going.
"""

import asyncio
import json
import queue
import threading
import time

from . import app_tree, commands, helper, paths
from .messages import t

MODELS_SCRIPT_PATH = "/_colab/models.js"
NOTICES_SCRIPT_PATH = "/_colab/notices.js"
REPOSITORY_URL = "https://github.com/NeviumX/ComfyUI-instance-on-colab"
BODY_LIMIT = 8192

SIZE_TEXT = r"""const sizeText = (bytes) => {
    const units = ["B", "KB", "MB", "GB", "TB"];
    let value = bytes || 0, unit = 0;
    while (value >= 1024 && unit < units.length - 1) { value /= 1024; unit++; }
    return (unit === 0 ? value : value.toFixed(1)) + " " + units[unit];
  };"""

# Opens a dialog just below the button that opened it, their right edges lined up, and closes it on a
# click outside. ComfyUI's CSS sets the margin of dialogs to 0, so the browser's own centring is not
# relied on: the place is set each time it opens. While canClose answers false, a click outside does
# nothing.
ANCHOR_POPUP = r"""const anchorPopup = (dialog, button, canClose = () => true) => {
    const GAP = 6, EDGE = 12;
    const place = () => {
      const rect = button.getBoundingClientRect();
      const top = Math.round(rect.bottom + GAP);
      const right = Math.max(EDGE, Math.round(document.documentElement.clientWidth - rect.right));
      Object.assign(dialog.style, {position: "fixed", margin: "0", inset: "auto", top: `${top}px`, right: `${right}px`,
        maxHeight: `calc(100vh - ${top + EDGE}px)`, overflow: "auto"});
    };
    window.addEventListener("resize", () => { if (dialog.open) place(); });
    // A click outside a modal dialog reaches the dialog itself. It closes only when pressed and released
    // outside, so selecting text in a field and dragging past the edge does not close it.
    const outside = (event) => {
      if (event.target !== dialog) return false;
      const rect = dialog.getBoundingClientRect();
      return event.clientX < rect.left || event.clientX > rect.right || event.clientY < rect.top || event.clientY > rect.bottom;
    };
    let pressedOutside = false;
    dialog.addEventListener("pointerdown", (event) => { pressedOutside = outside(event); });
    dialog.addEventListener("click", (event) => {
      if (pressedOutside && outside(event) && canClose()) dialog.close();
      pressedOutside = false;
    });
    return () => {
      place();
      if (!dialog.open) dialog.showModal();
    };
  };"""

GITHUB_MARK = ("M8 0C3.58 0 0 3.58 0 8c0 3.54 2.29 6.53 5.47 7.59.4.07.55-.17.55-.38 0-.19-.01-.82-.01-1.49-2.01.37-2.53-.49-2.69-.94-.09-.23-.48-.94-.82-1.13-.28-.15-.68-.52-.01-.53.63-.01 1.08.58 1.23.82.72 1.21 1.87.87 2.33.66.07-.52.28-.87.51-1.07-1.78-.2-3.64-.89-3.64-3.95 0-.87.31-1.59.82-2.15-.08-.2-.36-1.02.08-2.12 0 0 .67-.21 2.2.82.64-.18 1.32-.27 2-.27.68 0 1.36.09 2 .27 1.53-1.04 2.2-.82 2.2-.82.44 1.1.16 1.92.08 2.12.51.56.82 1.27.82 2.15 0 3.07-1.87 3.75-3.65 3.95.29.25.54.73.54 1.48 0 1.07-.01 1.93-.01 2.2 0 .21.15.46.55.38A8.013 8.013 0 0016 8c0-4.42-3.58-8-8-8z")

# The Models button, left of the stop button, and its dialog.
MODELS_SCRIPT = r"""(() => {
  if (window.top !== window || document.getElementById("colab-model-button")) return;
  const text = __TEXTS__;
  __SIZE_TEXT__
  __ANCHOR_POPUP__
  const post = (path, body) => fetch(path, {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(body || {})});
  const style = document.createElement("style");
  style.textContent = `
    #colab-model-button { position: fixed; top: 7px; right: 112px; z-index: 1000; font: 12px/1 system-ui, sans-serif;
      padding: 5px 10px; border-radius: 6px; border: 1px solid rgba(128, 128, 128, .5); background: rgba(30, 30, 30, .7);
      color: #ddd; cursor: pointer; opacity: .6; }
    #colab-model-button:hover, #colab-model-button:focus-visible { opacity: 1; color: #fff; border-color: #60a5fa; }
    #colab-model-dialog { font: 14px/1.6 system-ui, sans-serif; width: min(34rem, calc(100vw - 2rem)); padding: 1.25rem;
      border: 1px solid #555; border-radius: 10px; background: #202020; color: #eee; box-shadow: 0 12px 40px rgba(0, 0, 0, .6); }
    #colab-model-dialog::backdrop { background: rgba(0, 0, 0, .6); }
    #colab-model-dialog h2 { margin: 0 2.25rem .5rem 0; font-size: 1.1rem; }
    #colab-model-dialog .colab-model-repository { position: absolute; top: 1.1rem; right: 1.1rem; display: flex; color: #aaa; }
    #colab-model-dialog .colab-model-repository:hover, #colab-model-dialog .colab-model-repository:focus-visible { color: #fff; }
    #colab-model-dialog p { margin: 0 0 .75rem; }
    #colab-model-dialog label { display: block; margin: 0 0 .6rem; font-size: 12.5px; color: #bbb; }
    #colab-model-dialog input[type=text], #colab-model-dialog select { display: block; width: 100%; box-sizing: border-box;
      margin-top: .25rem; padding: .45rem .55rem; border-radius: 6px; border: 1px solid #666; background: #2b2b2b; color: #eee; font: 13px system-ui, sans-serif; }
    #colab-model-dialog fieldset { border: 1px solid #444; border-radius: 6px; margin: 0 0 .75rem; padding: .4rem .7rem; }
    #colab-model-dialog legend { font-size: 12.5px; color: #bbb; padding: 0 .3rem; }
    #colab-model-dialog fieldset label { display: flex; gap: .5rem; align-items: flex-start; margin: .3rem 0; color: #ddd; }
    #colab-model-dialog progress { width: 100%; height: 1rem; margin: .25rem 0; }
    #colab-model-dialog progress[hidden] { display: none; }
    #colab-model-dialog .colab-model-status { color: #fcd34d; white-space: pre-wrap; word-break: break-all; }
    #colab-model-dialog .colab-model-status:empty { display: none; }
    #colab-model-dialog .colab-model-actions { display: flex; gap: .5rem; justify-content: flex-end; }
    #colab-model-dialog button { font: inherit; padding: .5rem .9rem; border-radius: 6px; border: 1px solid #666;
      background: #333; color: #eee; cursor: pointer; }
    #colab-model-dialog button:hover:enabled { background: #444; }
    #colab-model-dialog button:disabled { opacity: .45; cursor: default; }
    #colab-model-dialog button.colab-model-primary { background: #2563eb; border-color: #2563eb; color: #fff; }
    #colab-model-dialog button.colab-model-primary:hover:enabled { background: #3b82f6; }
    #colab-model-dialog details { margin: 0 0 .75rem; font-size: 12.5px; }
    #colab-model-dialog summary { cursor: pointer; color: #bbb; }
    #colab-model-dialog details p { color: #999; margin: .3rem 0; }
    #colab-model-dialog ul { list-style: none; margin: 0; padding: 0; max-height: 12rem; overflow: auto; }
    #colab-model-dialog li { display: flex; gap: .5rem; align-items: center; justify-content: space-between; padding: .2rem 0;
      border-bottom: 1px solid #333; word-break: break-all; }
    #colab-model-dialog li button { flex: none; font-size: 12px; padding: .2rem .5rem; }
  `;
  const add = (parent, tag, content, name) => {
    const element = document.createElement(tag);
    if (content) element.textContent = content;
    if (name) element.className = name;
    if (tag === "button") element.type = "button";
    return parent.appendChild(element);
  };
  const field = (parent, label, input) => {
    add(parent, "label", label).appendChild(input);
    return input;
  };
  const dialog = document.createElement("dialog");
  dialog.id = "colab-model-dialog";
  add(dialog, "h2", text.title);
  add(dialog, "p", text.explain);
  const folder = field(dialog, text.folder, document.createElement("select"));
  const url = field(dialog, text.url, Object.assign(document.createElement("input"), {type: "text", spellcheck: false,
    placeholder: "https://huggingface.co/…/blob/main/…  /  https://civitai.com/models/…?modelVersionId=…"}));
  const filename = field(dialog, text.filename, Object.assign(document.createElement("input"), {type: "text", spellcheck: false}));
  const where = add(dialog, "fieldset");
  add(where, "legend", text.where);
  const choice = (value, label) => {
    const wrapper = add(where, "label");
    const radio = Object.assign(document.createElement("input"), {type: "radio", name: "colab-model-where", value});
    wrapper.append(radio, document.createTextNode(label));
    return radio;
  };
  const choices = [choice("runtime", text.whereRuntime), choice("ledger", text.whereLedger), choice("drive", text.whereDrive)];
  choices[2].checked = true;
  const ledger = add(dialog, "details");
  const ledgerTitle = add(ledger, "summary", text.ledger);
  add(ledger, "p", text.ledgerExplain);
  const ledgerList = add(ledger, "ul");
  const bar = add(dialog, "progress");
  bar.hidden = true;
  const status = add(dialog, "p", "", "colab-model-status");
  const actions = add(dialog, "div", "", "colab-model-actions");
  const cancel = add(actions, "button", text.cancelDownload);
  const close = add(actions, "button", text.close);
  const start = add(actions, "button", text.start, "colab-model-primary");
  cancel.hidden = true;
  const repository = "__REPOSITORY__";
  if (repository) {
    // Last in the dialog, so the keyboard reaches the fields first; shown in its top right corner.
    const link = add(dialog, "a", "", "colab-model-repository");
    link.href = repository;
    link.target = "_blank";
    link.rel = "noopener noreferrer";
    link.title = text.repository;
    link.setAttribute("aria-label", text.repository);
    const icon = document.createElementNS("http://www.w3.org/2000/svg", "svg");
    for (const [name, value] of [["viewBox", "0 0 16 16"], ["width", "20"], ["height", "20"], ["fill", "currentColor"], ["aria-hidden", "true"]]) {
      icon.setAttribute(name, value);
    }
    const mark = document.createElementNS("http://www.w3.org/2000/svg", "path");
    mark.setAttribute("d", "__GITHUB_MARK__");
    icon.appendChild(mark);
    link.appendChild(icon);
  }
  const button = document.createElement("button");
  button.id = "colab-model-button";
  button.type = "button";
  button.textContent = text.button;
  button.title = text.title;

  let timer = null;
  let downloading = false;  // While one runs, closing the dialog keeps its state to show again.
  const setRunning = (running) => {
    for (const input of [folder, url, filename, ...choices, start]) input.disabled = running;
    cancel.hidden = !running;
  };
  const show = (progress) => {
    const running = progress.state === "running";
    downloading = running;
    setRunning(running);
    if (running) {
      const label = progress.phase === "copy" ? text.copying : text.downloading;
      bar.hidden = false;
      if (progress.total) {
        bar.max = progress.total;
        bar.value = progress.received;
        status.textContent = `${label}: ${progress.name || ""}\n${(progress.received * 100 / progress.total).toFixed(1)}%  ` +
          `${sizeText(progress.received)} / ${sizeText(progress.total)}  ${sizeText(progress.speed)}/s`;
      } else {
        bar.removeAttribute("value");
        status.textContent = `${label}: ${progress.name || ""}\n${sizeText(progress.received)}  ${sizeText(progress.speed)}/s`;
      }
      return true;
    }
    bar.hidden = progress.state !== "done";
    if (progress.state === "done") { bar.max = 1; bar.value = 1; }
    if (progress.state === "failed") status.textContent = `${text.failed}: ${progress.message || ""}`;
    else if (progress.state === "cancelled") status.textContent = text.cancelled;
    else if (progress.state === "done") status.textContent = progress.message || "";
    if (progress.state === "done") loadLedger();
    return false;
  };
  const poll = async () => {
    clearTimeout(timer);
    try {
      const answer = await fetch("/_colab/models/download", {cache: "no-store"});
      if (answer.ok && show(await answer.json())) timer = setTimeout(poll, 1000);
    } catch (error) {
      timer = setTimeout(poll, 3000);
    }
  };
  const loadFolders = async () => {
    status.textContent = text.loading;
    try {
      const answer = await fetch("/_colab/models/folders", {cache: "no-store"});
      if (!answer.ok) throw new Error(answer.status);
      const listing = await answer.json();
      const current = folder.value;
      folder.replaceChildren(...listing.folders.map((name) => Object.assign(document.createElement("option"), {value: name, textContent: name})));
      folder.value = listing.folders.includes(current) ? current : (listing.folders.includes("checkpoints") ? "checkpoints" : listing.folders[0] || "");
      status.textContent = "";
    } catch (error) {
      status.textContent = text.loadFailed;
    }
  };
  const loadLedger = async () => {
    try {
      const answer = await fetch("/_colab/models/ledger", {cache: "no-store"});
      if (!answer.ok) throw new Error(answer.status);
      const listing = await answer.json();
      ledger.hidden = false;
      ledgerTitle.textContent = `${text.ledger} (${listing.models.length})`;
      ledgerList.replaceChildren();
      if (!listing.models.length) add(ledgerList, "li", text.ledgerEmpty);
      for (const model of listing.models) {
        const item = add(ledgerList, "li");
        const label = add(item, "span", `${model.key}  ${model.size ? sizeText(model.size) : ""}`);
        if (model.page) label.title = model.page;
        const remove = add(item, "button", text.remove);
        remove.addEventListener("click", async () => {
          remove.disabled = true;
          try {
            const result = await post("/_colab/models/ledger/remove", {key: model.key});
            if (!result.ok) throw new Error(result.status);
            await loadLedger();
          } catch (error) {
            status.textContent = text.removeFailed;
            remove.disabled = false;
          }
        });
      }
    } catch (error) {
      ledger.hidden = true;
    }
  };
  start.addEventListener("click", async () => {
    if (!url.value.trim()) {
      status.textContent = text.needUrl;
      return;
    }
    setRunning(true);
    try {
      const answer = await post("/_colab/models/download", {url: url.value.trim(), folder: folder.value, filename: filename.value.trim(),
        where: (choices.find((radio) => radio.checked) || choices[1]).value});
      if (answer.status === 409) throw new Error(text.busy);
      if (!answer.ok) throw new Error(text.failedToStart);
    } catch (error) {
      status.textContent = error.message || text.failedToStart;
      setRunning(false);
      return;
    }
    status.textContent = "";
    poll();
  });
  cancel.addEventListener("click", () => post("/_colab/models/cancel").catch(() => {}));
  close.addEventListener("click", () => dialog.close());
  dialog.addEventListener("close", () => {
    clearTimeout(timer);
    if (downloading) return;
    // A finished download's result goes with the dialog: it is not shown again after a reload.
    status.textContent = "";
    bar.hidden = true;
    post("/_colab/models/dismiss").catch(() => {});
  });
  // Keys pressed in the dialog are not ComfyUI shortcuts.
  dialog.addEventListener("keydown", (event) => event.stopPropagation());
  // A download goes on in the runtime, so a click outside that closes the dialog does not stop it.
  const open = anchorPopup(dialog, button);
  button.addEventListener("click", async () => {
    open();
    await loadFolders();
    loadLedger();
    poll();  // Also shows a download that went on while the dialog was closed.
  });
  const mount = () => {
    document.head.appendChild(style);
    document.body.append(button, dialog);
    // Beside the stop button, on its left.
    const place = () => {
      const stop = document.getElementById("colab-stop-button");
      if (stop) button.style.right = `${56 + stop.offsetWidth + 6}px`;
    };
    place();
    setTimeout(place, 1000);
  };
  if (document.body) mount(); else document.addEventListener("DOMContentLoaded", mount);
})();
"""

# How fetches of models and copies to Drive go, at the bottom right of the page.
NOTICES_SCRIPT = r"""(() => {
  if (window.top !== window || document.getElementById("colab-fetch-stack")) return;
  const text = __TEXTS__;
  __SIZE_TEXT__
  const style = document.createElement("style");
  style.textContent = `
    #colab-fetch-stack { position: fixed; right: 16px; bottom: 16px; z-index: 1100; display: flex; flex-direction: column;
      gap: 8px; width: min(24rem, calc(100vw - 32px)); font: 13px/1.5 system-ui, sans-serif; pointer-events: none; }
    #colab-fetch-stack .colab-fetch { pointer-events: auto; padding: .65rem .8rem; border-radius: 8px; border: 1px solid #555;
      background: rgba(32, 32, 32, .96); color: #eee; box-shadow: 0 6px 24px rgba(0, 0, 0, .5); }
    #colab-fetch-stack .colab-fetch-title { font-weight: 600; }
    #colab-fetch-stack .colab-fetch-name { color: #bbb; word-break: break-all; }
    #colab-fetch-stack .colab-fetch-detail { color: #bbb; white-space: pre-wrap; word-break: break-word; }
    #colab-fetch-stack .colab-fetch-detail:empty { display: none; }
    #colab-fetch-stack progress { width: 100%; height: .8rem; margin-top: .3rem; }
    #colab-fetch-stack progress[hidden] { display: none; }
    #colab-fetch-stack .colab-fetch.failed, #colab-fetch-stack .colab-fetch.backup_failed { border-color: #ef4444; }
    #colab-fetch-stack .colab-fetch.fallback { border-color: #f59e0b; }
    #colab-fetch-stack .colab-fetch.done, #colab-fetch-stack .colab-fetch.backed_up { border-color: #22c55e; }
  `;
  const stack = document.createElement("div");
  stack.id = "colab-fetch-stack";
  stack.setAttribute("role", "status");
  stack.setAttribute("aria-live", "polite");
  const cards = new Map();
  const card = (name) => {
    let entry = cards.get(name);
    if (!entry) {
      const element = stack.appendChild(document.createElement("div"));
      element.className = "colab-fetch";
      const title = element.appendChild(document.createElement("div"));
      title.className = "colab-fetch-title";
      const label = element.appendChild(document.createElement("div"));
      label.className = "colab-fetch-name";
      label.textContent = name;
      const bar = element.appendChild(document.createElement("progress"));
      const detail = element.appendChild(document.createElement("div"));
      detail.className = "colab-fetch-detail";
      entry = {element, title, bar, detail, timer: null};
      cards.set(name, entry);
    }
    clearTimeout(entry.timer);
    return entry;
  };
  const show = (data) => {
    if (!data.name) return;
    const entry = card(data.name);
    entry.element.className = "colab-fetch " + (data.state || "");
    if (data.state === "running") {
      entry.title.textContent = text[data.source] || "";
      entry.bar.hidden = false;
      if (data.total) {
        entry.bar.max = data.total;
        entry.bar.value = data.received;
        entry.detail.textContent = `${(data.received * 100 / data.total).toFixed(1)}%  ` +
          `${sizeText(data.received)} / ${sizeText(data.total)}  ${sizeText(data.speed)}/s`;
      } else {
        entry.bar.removeAttribute("value");
        entry.detail.textContent = `${sizeText(data.received)}  ${sizeText(data.speed)}/s`;
      }
      return;
    }
    entry.title.textContent = text[data.state] || data.state || "";
    entry.bar.hidden = data.state !== "done";
    if (data.state === "done") { entry.bar.max = 1; entry.bar.value = 1; }
    entry.detail.textContent = data.state === "done" || data.state === "backed_up" ? "" : (data.message || "");
    entry.timer = setTimeout(() => { entry.element.remove(); cards.delete(data.name); },
                             (["failed", "fallback", "backup_failed"].includes(data.state) ? 15 : 5) * 1000);
  };
  // Only what happens from now on: the first answer says where the notices are.
  let after = -1;
  const poll = async () => {
    try {
      const answer = await fetch("/_colab/notices?after=" + Math.max(after, 0), {cache: "no-store"});
      if (answer.ok) {
        const found = await answer.json();
        if (after >= 0) {
          // Of each model, its latest notice only.
          const latest = new Map();
          for (const notice of found.notices) latest.set(notice.name, notice);
          latest.forEach(show);
        }
        after = found.last;
      }
    } catch (error) {
      // Asked again below.
    }
    setTimeout(poll, cards.size ? 1000 : 2000);
  };
  const mount = () => {
    document.head.appendChild(style);
    document.body.appendChild(stack);
    poll();
  };
  if (document.body) mount(); else document.addEventListener("DOMContentLoaded", mount);
})();
"""


def models_script():
    texts = {
        "button": t("model_menu.button"),
        "title": t("model_menu.title"),
        "repository": t("model_menu.repository"),
        "explain": t("model_menu.explain"),
        "folder": t("model_menu.folder"),
        "url": t("model_menu.url"),
        "filename": t("model_menu.filename"),
        "where": t("model_menu.where"),
        "whereRuntime": t("model_menu.where_runtime"),
        "whereLedger": t("model_menu.where_ledger"),
        "whereDrive": t("model_menu.where_drive"),
        "start": t("model_menu.start"),
        "cancelDownload": t("model_menu.cancel_download"),
        "close": t("model_menu.close"),
        "loading": t("model_menu.loading"),
        "loadFailed": t("model_menu.load_failed"),
        "needUrl": t("model_menu.need_url"),
        "busy": t("model_menu.busy"),
        "failedToStart": t("model_menu.failed_to_start"),
        "downloading": t("model_menu.downloading"),
        "copying": t("model_menu.copying"),
        "failed": t("model_menu.failed"),
        "cancelled": t("model_menu.cancelled"),
        "ledger": t("model_menu.ledger"),
        "ledgerExplain": t("model_menu.ledger_explain"),
        "ledgerEmpty": t("model_menu.ledger_empty"),
        "remove": t("model_menu.remove"),
        "removeFailed": t("model_menu.remove_failed"),
    }
    repository = REPOSITORY_URL if REPOSITORY_URL.startswith("https://") else ""
    return (MODELS_SCRIPT.replace("__TEXTS__", json.dumps(texts)).replace("__SIZE_TEXT__", SIZE_TEXT)
            .replace("__ANCHOR_POPUP__", ANCHOR_POPUP)
            .replace('"__REPOSITORY__"', json.dumps(repository)).replace("__GITHUB_MARK__", GITHUB_MARK))


def notices_script():
    texts = {
        "url": t("notices.url"),
        "drive_api": t("notices.drive_api"),
        "drive_copy": t("notices.drive_copy"),
        "to_drive": t("notices.to_drive"),
        "done": t("notices.done"),
        "fallback": t("notices.fallback"),
        "failed": t("notices.failed"),
        "cancelled": t("notices.cancelled"),
        "backed_up": t("notices.backed_up"),
        "backup_failed": t("notices.backup_failed"),
    }
    return NOTICES_SCRIPT.replace("__TEXTS__", json.dumps(texts)).replace("__SIZE_TEXT__", SIZE_TEXT)


class Download:
    """The one download the page may run at a time, as the proxy follows it."""

    def __init__(self):
        self.call, self.thread, self.cancelled = None, None, False
        self.state = {"state": "idle"}

    def running(self):
        return self.thread is not None and self.thread.is_alive()

    def begin(self, request):
        call = helper.Call(request)
        self.call, self.cancelled = call, False
        self.state = {"state": "running", "received": 0, "total": 0}
        self.thread = threading.Thread(target=self.follow, args=(call,), name="download", daemon=True)
        self.thread.start()

    def follow(self, call):
        last = {"state": "running"}
        try:
            for answer in call.events():
                if answer.get("event") == "progress":
                    last = answer.get("data") or last
                    self.state = last
                elif answer.get("event") == "end":
                    self.state = {**last, "state": answer.get("state", "failed"), "message": answer.get("message", ""),
                                  "path": answer.get("path", "")}
                    return
        except Exception as failure:
            self.state = {**last, "state": "failed", "message": str(failure)}
            return
        # The helper ended the connection without a last answer.
        self.state = {**last, "state": "cancelled" if self.cancelled else "failed",
                      "message": t("model_menu.cancelled") if self.cancelled else t("model_menu.helper_gone")}

    def cancel(self):
        if self.running() and self.call is not None:
            self.cancelled = True
            self.call.close()  # The helper deletes the partial file and stops.


class QueueWriter:
    """What zipfile writes, handed on in pieces of 1 MiB. No seek: zipfile then writes for a stream."""

    def __init__(self, chunks):
        self.chunks, self.buffer, self.written = chunks, bytearray(), 0

    def write(self, data):
        self.buffer += data
        self.written += len(data)
        if len(self.buffer) >= 1024 * 1024:
            self.flush()
        return len(data)

    def tell(self):
        return self.written

    def flush(self):
        if self.buffer:
            self.chunks.put(bytes(self.buffer))
            self.buffer = bytearray()


def create_handlers():
    """{path: handler(request)} for the proxy, each an aiohttp coroutine. Runs in the proxy's process."""
    from aiohttp import web
    download = Download()

    def answer(data, status=200):
        return web.json_response(data, status=status, headers={"Cache-Control": "no-store"})

    def script(text):
        return web.Response(text=text, content_type="application/javascript", charset="utf-8",
                            headers={"Cache-Control": "no-store"})

    async def body(request):
        """The JSON object a POST sent. Only JSON: a form on another site cannot send that."""
        if request.method != "POST":
            raise web.HTTPMethodNotAllowed(request.method, ["POST"])
        if request.content_type != "application/json":
            raise web.HTTPUnsupportedMediaType()
        length = request.content_length
        if length is None or length > BODY_LIMIT:
            raise web.HTTPBadRequest()
        try:
            data = json.loads(await request.content.readexactly(length))
        except (asyncio.IncompleteReadError, ValueError):
            raise web.HTTPBadRequest() from None
        if not isinstance(data, dict):
            raise web.HTTPBadRequest()
        return data

    async def ask(request_to_helper):
        try:
            found = await asyncio.get_running_loop().run_in_executor(None, helper.first_answer, request_to_helper)
        except OSError:
            raise web.HTTPServiceUnavailable(text=t("model_menu.helper_gone")) from None
        if found is None:
            raise web.HTTPServiceUnavailable(text=t("model_menu.helper_gone"))
        return found

    async def models_js(request):
        return script(models_script())

    async def notices_js(request):
        return script(notices_script())

    async def folders(request):
        found = await ask({"op": "folders"})
        return answer({"folders": found.get("folders", []), "drive": found.get("drive", False)})

    async def model_download(request):
        if request.method != "POST":
            return answer(download.state)
        wanted = await body(request)
        if download.running():
            return answer({"error": "busy"}, 409)
        where = wanted.get("where")
        request_to_helper = {"op": "download", "where": where if where in ("runtime", "ledger", "drive") else "ledger",
                             **{name: str(wanted.get(name, ""))[:4000] for name in ("url", "folder", "filename")}}
        try:
            await asyncio.get_running_loop().run_in_executor(None, download.begin, request_to_helper)
        except OSError:
            return answer({"error": "the model helper is not running"}, 503)
        return answer({"state": "running"})

    async def cancel(request):
        await body(request)
        download.cancel()
        return answer({"state": "cancelling"})

    async def dismiss(request):
        await body(request)
        if not download.running():
            download.state = {"state": "idle"}
        return answer({"state": "idle"})

    async def ledger_listing(request):
        found = await ask({"op": "ledger"})
        return answer({"models": found.get("models", []), "available": True})

    async def ledger_remove(request):
        wanted = await body(request)
        key = wanted.get("key")
        if not isinstance(key, str) or (await ask({"op": "ledger-remove", "key": key})).get("result") != "ok":
            return answer({"error": "not in the ledger"}, 404)
        return answer({"removed": key})

    async def notices(request):
        try:
            after = int(request.query.get("after", "0"))
        except ValueError:
            raise web.HTTPBadRequest() from None
        try:
            found = await ask({"op": "notices", "after": after})
        except web.HTTPServiceUnavailable:
            return answer({"last": after, "notices": []})
        return answer({"last": found.get("last", 0), "notices": found.get("notices", [])})

    async def outputs(request):
        summary = await asyncio.get_running_loop().run_in_executor(None, app_tree.app_action, "output-summary")
        return answer(json.loads(summary))

    async def outputs_zip(request):
        """ComfyUI's outputs as one ZIP, packed by the application user as it is sent."""
        loop = asyncio.get_running_loop()
        summary = json.loads(await loop.run_in_executor(None, app_tree.app_action, "output-summary"))
        if not summary["files"]:
            return answer({"error": "no outputs"}, 404)
        response = web.StreamResponse(headers={
            "Content-Type": "application/zip", "Cache-Control": "no-store",
            "Content-Disposition": 'attachment; filename="' + time.strftime("comfyui-outputs-%Y%m%d-%H%M%S.zip") + '"'})
        if commands.drops_privileges():
            process = await asyncio.create_subprocess_exec(
                *commands.app_command(commands.own_command("app", paths.BASE, "zip-output")), env=commands.application_environment(),
                cwd=commands.OWN_DIRECTORY, stdin=asyncio.subprocess.DEVNULL, stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.DEVNULL)
            try:
                await response.prepare(request)
                while chunk := await process.stdout.read(1024 * 1024):
                    await response.write(chunk)
                await response.write_eof()
            finally:
                if process.returncode is None:
                    process.kill()
                await process.wait()
            return response
        chunks = queue.Queue(maxsize=16)
        done = object()

        def pack():
            writer = QueueWriter(chunks)
            try:
                app_tree.app_tree_action("zip-output", [], None, writer)
                writer.flush()
            finally:
                chunks.put(done)
        await response.prepare(request)
        worker = loop.run_in_executor(None, pack)
        try:
            while (chunk := await loop.run_in_executor(None, chunks.get)) is not done:
                await response.write(chunk)
        except (ConnectionResetError, asyncio.CancelledError):
            def drain():
                while chunks.get() is not done:
                    pass
            loop.run_in_executor(None, drain)
            raise
        await worker
        await response.write_eof()
        return response

    return {MODELS_SCRIPT_PATH: models_js, NOTICES_SCRIPT_PATH: notices_js,
            "/_colab/models/folders": folders, "/_colab/models/download": model_download,
            "/_colab/models/cancel": cancel, "/_colab/models/dismiss": dismiss,
            "/_colab/models/ledger": ledger_listing, "/_colab/models/ledger/remove": ledger_remove,
            "/_colab/notices": notices, "/_colab/outputs": outputs, "/_colab/outputs.zip": outputs_zip}
