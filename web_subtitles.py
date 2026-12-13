"""Local transparent subtitle page for an OBS browser source."""

import copy
import errno
import ipaddress
import json
import queue
import re
import socket
import struct
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

from subtitle_layout import layout_options

KEEPALIVE_SECONDS = 15
CLIENT_QUEUE_SIZE = 32
MAX_CLIENTS = 16
DEFAULT_PORT = 7355

_KEYFRAMES = """
@keyframes fade { from { opacity: 0; } to { opacity: 1; } }
@keyframes slide_left { from { opacity: 0; transform: translateX(-100%); } to { opacity: 1; transform: none; } }
@keyframes slide_right { from { opacity: 0; transform: translateX(100%); } to { opacity: 1; transform: none; } }
@keyframes slide_up { from { opacity: 0; transform: translateY(100%); } to { opacity: 1; transform: none; } }
@keyframes slide_down { from { opacity: 0; transform: translateY(-100%); } to { opacity: 1; transform: none; } }
@keyframes fade_out { from { opacity: 1; } to { opacity: 0; } }
@keyframes slide_left_out { from { opacity: 1; transform: none; } to { opacity: 0; transform: translateX(-100%); } }
@keyframes slide_right_out { from { opacity: 1; transform: none; } to { opacity: 0; transform: translateX(100%); } }
@keyframes slide_up_out { from { opacity: 1; transform: none; } to { opacity: 0; transform: translateY(-100%); } }
@keyframes slide_down_out { from { opacity: 1; transform: none; } to { opacity: 0; transform: translateY(100%); } }
""".strip()

_PAGE = r"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>LiveTranslate</title>
<style id="dyn"></style>
</head>
<body>
<div id="subs"></div>
<script id="boot" type="application/json">__BOOT__</script>
<script>
(function () {
  var boot = JSON.parse(document.getElementById("boot").textContent || "{}");
  var style = boot.style || {};
  var layout = boot.layout || {};
  var messages = boot.lines || [];
  var history = {};
  var hideTimer = null;
  var source = null;
  var subs = document.getElementById("subs");
  var SHRINK_MIN = 0.7;

  function limit() {
    var n = parseInt(style.sentences, 10);
    if (!n || n < 1) return 1;
    return n;
  }

  function textFor(msg, line) {
    if ((line.type || "original") === "translation") {
      var bag = msg.translations || {};
      if (line.lang && bag[line.lang]) return bag[line.lang];
      return msg.translation || "";
    }
    return msg.original || "";
  }

  function lineHeight(tx) {
    return parseFloat(getComputedStyle(tx).fontSize) * 1.3;
  }

  function lineCount(tx) {
    return Math.round(tx.offsetHeight / lineHeight(tx));
  }

  function fits(tx, text, n) {
    tx.textContent = text;
    return lineCount(tx) <= n;
  }

  function ellipsize(tx, text, n) {
    if (fits(tx, text, n)) return;
    var lo, hi, mid;
    if (layout.keep === "head") {
      lo = 0; hi = text.length;
      while (lo < hi) {
        mid = Math.ceil((lo + hi) / 2);
        if (fits(tx, text.slice(0, mid).replace(/\s+$/, "") + "...", n)) lo = mid; else hi = mid - 1;
      }
      tx.textContent = text.slice(0, lo).replace(/\s+$/, "") + "...";
    } else {
      lo = 0; hi = text.length;
      while (lo < hi) {
        mid = Math.floor((lo + hi) / 2);
        if (fits(tx, "..." + text.slice(mid).replace(/^\s+/, ""), n)) hi = mid; else lo = mid + 1;
      }
      tx.textContent = "..." + text.slice(lo).replace(/^\s+/, "");
    }
  }

  function fill(el, tx, text, li) {
    var n = layout.max_lines || 0;
    var mode = layout.mode || "wrap";
    tx.style.fontSize = "";
    if (mode === "rollup") {
      var before = tx.offsetHeight;
      tx.textContent = "";
      var parts = (history[li] || []).concat(text ? [text] : []);
      for (var i = 0; i < parts.length; i++) {
        var row = document.createElement("div");
        row.textContent = parts[i];
        tx.appendChild(row);
      }
      el.style.justifyContent = "flex-end";
      var grown = tx.offsetHeight - before;
      if (before > 0 && grown > 0 && tx.animate) {
        var shift = Math.min(grown, n * lineHeight(tx));
        tx.animate([{transform: "translateY(" + shift + "px)"}, {transform: "none"}],
                   {duration: 220, easing: "cubic-bezier(0.33, 1, 0.68, 1)"});
      }
      return;
    }
    tx.textContent = text;
    if (n && mode === "shrink" && lineCount(tx) > n) {
      var base = parseFloat(getComputedStyle(tx).fontSize);
      var k = 1;
      while (k > SHRINK_MIN + 1e-6 && lineCount(tx) > n) {
        k = Math.max(SHRINK_MIN, k - 0.05);
        tx.style.fontSize = (base * k) + "px";
      }
    }
    if (n && mode !== "wrap") ellipsize(tx, text, n);
    var over = n && lineCount(tx) > n;
    var grow = layout.grow || "center";
    if (over) el.style.justifyContent = layout.keep === "head" ? "flex-start" : "flex-end";
    else el.style.justifyContent = grow === "up" ? "flex-end" : grow === "down" ? "flex-start" : "center";
  }

  function render() {
    var n = limit();
    if (messages.length > n) messages = messages.slice(messages.length - n);
    var lines = style.lines || [];
    var seen = {};
    for (var li = 0; li < lines.length; li++) {
      var line = lines[li] || {};
      if (line.enabled === false) continue;
      seen[li] = true;
      var parts = [], ids = [], partial = false;
      for (var m = 0; m < messages.length; m++) {
        var t = textFor(messages[m], line);
        if (!t) continue;
        parts.push(t);
        ids.push(messages[m].id);
        partial = partial || !!messages[m].partial;
      }
      var text = parts.join(" | ");
      var key = ids.join(",");
      var el = subs.querySelector(".ln-" + li);
      if (!el) {
        el = document.createElement("div");
        el.className = "ln ln-" + li;
        var inner = document.createElement("div");
        inner.className = "tx";
        el.appendChild(inner);
        var next = null;
        for (var j = li + 1; j < lines.length && !next; j++) next = subs.querySelector(".ln-" + j);
        subs.insertBefore(el, next);
      }
      var tx = el.firstChild;
      if ((line.type || "original") === "translation" && line.lang) tx.lang = line.lang;
      else tx.removeAttribute("lang");
      var prev = el.getAttribute("data-text") || "";
      var growth = prev && text.indexOf(prev) === 0;
      if (layout.mode === "rollup" && prev && text !== prev && !growth) {
        history[li] = (history[li] || []).concat([prev]).slice(-8);
      }
      var anim = line.entry_animation || "none";
      var animate = anim !== "none" && layout.mode !== "rollup" && text && !partial &&
        key !== (el.getAttribute("data-ids") || "") && !growth;
      el.setAttribute("data-text", text);
      el.setAttribute("data-ids", key);
      el.classList.toggle("empty", !text && !(history[li] || []).length);
      fill(el, tx, text, li);
      if (animate) {
        el.classList.add("enter");
        el.style.animationName = "none";
        void el.offsetWidth;
        el.style.animationDuration = (parseInt(line.animation_duration, 10) || 300) + "ms";
        el.style.animationName = anim;
      }
    }
    var all = subs.querySelectorAll(".ln");
    for (var k = 0; k < all.length; k++) {
      var idx = parseInt(all[k].className.replace(/.*ln-(\d+).*/, "$1"), 10);
      if (!seen[idx]) all[k].remove();
    }
    subs.classList.toggle("blank", !subs.querySelector(".ln:not(.empty)"));
    subs.scrollTop = subs.scrollHeight;
  }

  function applyCss(css) {
    document.getElementById("dyn").textContent = css || "";
  }

  function show() {
    subs.classList.remove("hidden", "hiding");
    subs.style.animationName = "";
  }

  function armHide() {
    if (hideTimer) clearTimeout(hideTimer);
    show();
    var sec = parseFloat(style.auto_hide_timeout || 0);
    if (!sec || sec <= 0) return;
    hideTimer = setTimeout(function () {
      var anim = style.auto_hide_animation || "fade";
      var dur = parseInt(style.auto_hide_duration, 10) || 300;
      if (!anim || anim === "none") {
        subs.classList.add("hidden");
        return;
      }
      var outs = {
        fade: "fade_out",
        slide_left: "slide_left_out",
        slide_right: "slide_right_out",
        slide_up: "slide_up_out",
        slide_down: "slide_down_out"
      };
      subs.style.animationDuration = dur + "ms";
      subs.style.animationName = outs[anim] || "fade_out";
      subs.classList.add("hiding");
      setTimeout(function () { subs.classList.add("hidden"); }, dur);
    }, sec * 1000);
  }

  function upsert(ev) {
    if (ev.id === undefined || ev.id === null) return;
    var msg = null;
    for (var i = 0; i < messages.length; i++) {
      if (messages[i].id === ev.id) { msg = messages[i]; break; }
    }
    if (!msg) {
      msg = {id: ev.id, original: "", translation: "", partial: false, translations: {}};
      messages.push(msg);
    }
    if (!msg.translations) msg.translations = {};
    if (Object.prototype.hasOwnProperty.call(ev, "original")) msg.original = ev.original || "";
    if (Object.prototype.hasOwnProperty.call(ev, "translation")) {
      if (ev.lang) msg.translations[ev.lang] = ev.translation || "";
      else msg.translation = ev.translation || "";
    }
    if (Object.prototype.hasOwnProperty.call(ev, "partial")) msg.partial = !!ev.partial;
    render();
    armHide();
  }

  function onEvent(ev) {
    var msg;
    try { msg = JSON.parse(ev.data); } catch (e) { return; }
    if (!msg || !msg.type) return;
    if (msg.type === "upsert") upsert(msg);
    else if (msg.type === "clear") {
      messages = [];
      history = {};
      subs.textContent = "";
      render();
      if (hideTimer) clearTimeout(hideTimer);
      show();
    } else if (msg.type === "style") {
      style = msg.style || {};
      layout = msg.layout || {};
      history = {};
      subs.textContent = "";
      applyCss(msg.css || "");
      render();
    }
  }

  function connect() {
    if (source) source.close();
    source = new EventSource("/events");
    source.onmessage = onEvent;
    source.onerror = function () {
      if (source) source.close();
      setTimeout(connect, 1000);
    };
  }

  applyCss(boot.css || "");
  render();
  if (messages.length) armHide();
  connect();
})();
</script>
</body>
</html>
"""


def _as_int(value, default):
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _hex(value, fallback="#000000"):
    text = str(value or "").strip()
    if re.fullmatch(r"#?[0-9a-fA-F]{3}", text) or re.fullmatch(r"#?[0-9a-fA-F]{6}", text):
        if not text.startswith("#"):
            text = f"#{text}"
        if len(text) == 4:
            text = "#" + "".join(ch * 2 for ch in text[1:])
        return text.lower()
    return fallback


def _rgba(value, alpha_byte):
    hex_color = _hex(value).lstrip("#")
    r = int(hex_color[0:2], 16)
    g = int(hex_color[2:4], 16)
    b = int(hex_color[4:6], 16)
    alpha = max(0, min(255, _as_int(alpha_byte, 255))) / 255
    return f"rgba({r},{g},{b},{alpha:.3f})"


def _font_family(name):
    name = str(name or "").strip()
    if not name:
        return "sans-serif"
    lowered = name.lower()
    if lowered in {"sans-serif", "serif", "monospace", "cursive", "fantasy", "system-ui"}:
        return name
    generic = "sans-serif"
    if "sans" not in lowered and re.search(r"serif|song|ming|\bkai\b|times|georgia|roman", lowered):
        generic = "serif"
    safe = name.replace("\\", "\\\\").replace('"', '\\"')
    return f'"{safe}", {generic}'


def _line_css(index, line, layout):
    align = line.get("align") or "center"
    if align not in ("left", "center", "right"):
        align = "center"
    size = _as_int(line.get("font_size"), 24)
    rules = [
        f"font-family: {_font_family(line.get('font_family'))}",
        f"font-size: {size}pt",
        f"color: {_rgba(line.get('color') or '#FFFFFF', line.get('opacity', 255))}",
        f"text-align: {align}",
    ]
    n = layout["max_lines"]
    if n:
        rules.append(f"{'height' if layout['fixed'] else 'max-height'}: calc({size}pt * 1.3 * {n})")
    if line.get("outline_enabled", True):
        width = _as_int(line.get("outline_width"), 2)
        if width > 0:
            rules.append(f"-webkit-text-stroke: {width}px {_hex(line.get('outline_color') or '#000000')}")
            rules.append("paint-order: stroke fill")
    return f".ln-{index} {{ {'; '.join(rules)}; }}"


_ANCHOR = {"up": "flex-end", "center": "center", "down": "flex-start"}


def style_to_css(style):
    style = style or {}
    layout = layout_options(style)
    width = _as_int(style.get("window_width"), 1000)
    spacing = _as_int(style.get("line_spacing"), 8)
    radius = _as_int(style.get("border_radius"), 8)
    bg = _rgba(style.get("bg_color") or "#000000", style.get("bg_opacity", 0))
    parts = [
        _KEYFRAMES,
        "html { height: 100%; }",
        (
            "body { margin: 0; height: 100%; background: transparent; overflow: hidden; "
            f"display: flex; flex-direction: column; justify-content: {_ANCHOR[layout['grow']]}; }}"
        ),
        (
            "#subs { box-sizing: border-box; flex: none; "
            f"width: {width}px; max-width: 100%; max-height: 100%; margin: 0 auto; "
            f"overflow: hidden; background: {bg}; border-radius: {radius}px; "
            f"padding: 12px 16px; display: flex; flex-direction: column; gap: {spacing}px; }}"
        ),
        "#subs.blank { visibility: hidden; }",
        ".ln { display: flex; flex-direction: column; overflow: hidden; flex: none; }",
        "" if layout["fixed"] else ".ln.empty { display: none; }",
        (
            ".tx { flex: none; line-height: 1.3; white-space: pre-wrap; overflow-wrap: anywhere; "
            "line-break: strict; text-wrap: pretty; }"
        ),
        ".tx:lang(ko) { word-break: keep-all; }",
        ".ln.enter { animation-timing-function: cubic-bezier(0.33, 1, 0.68, 1); animation-fill-mode: both; }",
        "#subs.hiding { animation-timing-function: ease-in; animation-fill-mode: forwards; }",
        "#subs.hidden { visibility: hidden; }",
    ]
    for index, line in enumerate(style.get("lines") or []):
        if isinstance(line, dict) and line.get("enabled", True) is not False:
            parts.append(_line_css(index, line, layout))
    custom = str(style.get("obs_css") or "")
    custom = re.sub(r"</style", "", custom, flags=re.IGNORECASE)
    if custom.strip():
        parts.append(custom)
    return "\n".join(p for p in parts if p) + "\n"


def _json_embed(data):
    return json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")


def _offer(client_queue, item):
    try:
        client_queue.put_nowait(item)
        return
    except queue.Full:
        pass
    try:
        client_queue.get_nowait()
    except queue.Empty:
        pass
    try:
        client_queue.put_nowait(item)
    except queue.Full:
        pass


def _lan_ip():
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.connect(("8.8.8.8", 80))
        return sock.getsockname()[0]
    except OSError:
        return "127.0.0.1"
    finally:
        sock.close()


def _display_host(host):
    if host in ("0.0.0.0", "::", ""):
        return _lan_ip()
    return host or "127.0.0.1"


_LOOPBACK_NAMES = {"127.0.0.1", "localhost", "::1"}


def _host_name(header):
    header = (header or "").strip().lower()
    if header.startswith("["):
        return header[1:].split("]", 1)[0]
    if header.count(":") == 1:
        header = header.rsplit(":", 1)[0]
    return header.rstrip(".")


def _is_ip(name):
    try:
        ipaddress.ip_address(name)
    except ValueError:
        return False
    return True


def _host_allowed(header, bind_host):
    # Block DNS rebinding: only loopback names, or IP literals when bound to the LAN.
    name = _host_name(header)
    if not name:
        return False
    if name in _LOOPBACK_NAMES:
        return True
    if bind_host in _LOOPBACK_NAMES:
        return False
    return name == str(bind_host).lower() or _is_ip(name)


def _linger(httpd):
    try:
        httpd.socket.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
    except OSError:
        pass


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def do_GET(self):
        path = urlparse(self.path).path
        owner = self.server.owner
        if not _host_allowed(self.headers.get("Host"), owner.host):
            self.close_connection = True
            self._send(403, "text/plain; charset=utf-8", b"forbidden")
        elif path == "/":
            self._send(200, "text/html; charset=utf-8", owner.page().encode("utf-8"))
        elif path == "/state":
            body = json.dumps(owner.snapshot(), ensure_ascii=False).encode("utf-8")
            self._send(200, "application/json; charset=utf-8", body)
        elif path == "/events":
            self._events()
        else:
            self._send(404, "text/plain; charset=utf-8", b"not found")

    def _send(self, code, content_type, body):
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        if self.close_connection:
            self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(body)

    def _events(self):
        owner = self.server.owner
        client_queue = owner.register()
        if client_queue is None:
            self.close_connection = True
            self._send(503, "text/plain; charset=utf-8", b"too many clients")
            return
        try:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "keep-alive")
            self.end_headers()
            self.wfile.write(b": connected\n\n")
            self.wfile.flush()
        except OSError:
            owner.unregister(client_queue)
            self.close_connection = True
            return
        owner.stream(self, client_queue)

    def log_message(self, fmt, *args):
        return

    def address_string(self):
        return self.client_address[0]


class _HTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = False


class SubtitleServer:
    def __init__(self):
        self._lock = threading.Lock()
        self._stopped = threading.Event()
        self._clients = []
        self._messages = []
        self._style = {}
        self._httpd = None
        self._thread = None
        self._running_flag = False
        self._status = "stopped"
        self._host = "127.0.0.1"
        self._port = DEFAULT_PORT
        self._keepalive = float(KEEPALIVE_SECONDS)

    @property
    def running(self):
        return self._running_flag

    @property
    def status(self):
        return self._status

    @property
    def host(self):
        return self._host

    @property
    def port(self):
        return self._port

    @property
    def url(self):
        if not self._running_flag:
            return ""
        return f"http://{_display_host(self._host)}:{self._port}/"

    @property
    def client_count(self):
        with self._lock:
            return len(self._clients)

    def start(self, host="127.0.0.1", port=DEFAULT_PORT, keepalive=KEEPALIVE_SECONDS):
        self.stop()
        self._stopped.clear()
        self._keepalive = float(keepalive)
        try:
            httpd = _HTTPServer((host, int(port)), _Handler)
        except OSError as exc:
            self._host = host
            self._port = int(port)
            self._running_flag = False
            self._status = "port_in_use" if exc.errno in (errno.EADDRINUSE, 10048) else "error"
            return False
        httpd.owner = self
        self._httpd = httpd
        self._host = host
        self._port = int(httpd.server_address[1])
        self._thread = threading.Thread(target=self._serve, name="obs-subtitles", daemon=True)
        self._thread.start()
        self._running_flag = True
        self._status = "running"
        return True

    def _serve(self):
        httpd = self._httpd
        if httpd is None:
            return
        try:
            httpd.serve_forever(poll_interval=0.2)
        except OSError:
            pass

    def stop(self):
        self._stopped.set()
        with self._lock:
            clients = list(self._clients)
            httpd = self._httpd
            thread = self._thread
            self._httpd = None
            self._thread = None
            self._running_flag = False
            self._status = "stopped"
        for client_queue in clients:
            _offer(client_queue, None)
        if httpd is not None:
            httpd.shutdown()
            _linger(httpd)
            httpd.server_close()
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=3)
        for _ in range(50):
            if self.client_count == 0:
                break
            threading.Event().wait(0.02)

    def publish(self, event):
        if not isinstance(event, dict):
            return
        event = dict(event)
        with self._lock:
            self._apply_locked(event)
            clients = list(self._clients)
        for client_queue in clients:
            _offer(client_queue, event)

    def set_style(self, style):
        style = copy.deepcopy(style or {})
        with self._lock:
            self._style = style
            self._trim_locked()
            payload = {"type": "style", "style": style, "css": style_to_css(style), "layout": layout_options(style)}
            clients = list(self._clients)
        for client_queue in clients:
            _offer(client_queue, payload)

    def snapshot(self):
        with self._lock:
            return {
                "lines": [_copy_message(item) for item in self._messages],
                "style": copy.deepcopy(self._style),
                "css": style_to_css(self._style),
                "layout": layout_options(self._style),
            }

    def page(self):
        return _PAGE.replace("__BOOT__", _json_embed(self.snapshot()))

    def register(self):
        with self._lock:
            if len(self._clients) >= MAX_CLIENTS:
                return None
            client_queue = queue.Queue(maxsize=CLIENT_QUEUE_SIZE)
            self._clients.append(client_queue)
            return client_queue

    def unregister(self, client_queue):
        with self._lock:
            try:
                self._clients.remove(client_queue)
            except ValueError:
                pass

    def stream(self, handler, client_queue):
        try:
            while True:
                try:
                    item = client_queue.get(timeout=self._keepalive)
                except queue.Empty:
                    if self._stopped.is_set():
                        break
                    handler.wfile.write(b": keepalive\n\n")
                    handler.wfile.flush()
                    continue
                if item is None or self._stopped.is_set():
                    break
                payload = json.dumps(item, ensure_ascii=False, separators=(",", ":"))
                handler.wfile.write(f"data: {payload}\n\n".encode("utf-8"))
                handler.wfile.flush()
        except OSError:
            pass
        finally:
            handler.close_connection = True
            self.unregister(client_queue)

    def _apply_locked(self, event):
        kind = event.get("type")
        if kind == "clear":
            self._messages.clear()
            return
        if kind != "upsert":
            return
        if "id" not in event or event.get("id") is None:
            return
        message = None
        for item in self._messages:
            if item["id"] == event.get("id"):
                message = item
                break
        if message is None:
            message = {
                "id": event.get("id"),
                "original": "",
                "translation": "",
                "partial": False,
                "translations": {},
            }
            self._messages.append(message)
        if "original" in event:
            message["original"] = event.get("original") or ""
        if "translation" in event:
            text = event.get("translation") or ""
            lang = event.get("lang") or ""
            if lang:
                message.setdefault("translations", {})[lang] = text
            else:
                message["translation"] = text
        if "partial" in event:
            message["partial"] = bool(event.get("partial"))
        self._trim_locked()

    def _trim_locked(self):
        try:
            limit = int(self._style.get("sentences") or 1)
        except (TypeError, ValueError):
            limit = 1
        limit = max(1, limit)
        if len(self._messages) > limit:
            self._messages = self._messages[-limit:]


def _copy_message(message):
    copied = dict(message)
    if "translations" in copied:
        copied["translations"] = dict(copied["translations"])
    return copied
