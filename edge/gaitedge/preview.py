"""A live view of what the device sees, served as a web page.

The service runs as a system account with no access to a desktop, so it
cannot open a window on an attached screen. Instead it publishes the camera
image, with what it is doing drawn on, at ``http://<host>:<port>/``; a
launcher in the desktop session (``deploy/preview_kiosk.sh``) opens that page
when a monitor is connected.

It costs the camera loop very little: frames are downscaled and JPEG-encoded
at a few frames a second, not at the camera's rate, and only while someone is
watching. Recording always comes first.

By default it listens on 127.0.0.1 only, so the camera cannot be watched from
the network. ``preview.host: 0.0.0.0`` opens it to the local network, which is
handy for aiming a camera but should not be left on in a care setting.
"""
from __future__ import annotations

import json
import logging
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

import numpy as np

log = logging.getLogger("gaitedge")

PAGE = """<!doctype html>
<html><head><meta charset="utf-8"><title>gaitedge live view</title>
<meta name="viewport" content="width=device-width,initial-scale=1">
<style>
  html,body{margin:0;height:100%;background:#0e1a1f;color:#e8f0f2;
    font-family:Inter,-apple-system,"Segoe UI",sans-serif}
  .wrap{display:flex;flex-direction:column;height:100%}
  .bar{display:flex;gap:1.6rem;align-items:center;padding:.6rem 1.1rem;
    background:#13262d;font-size:.95rem;flex-wrap:wrap}
  .brand{font-weight:800;letter-spacing:.02em}
  .pill{padding:.15rem .6rem;border-radius:999px;font-weight:700;font-size:.85rem}
  .watch{background:#1f3b45;color:#9fd3cb}
  .rec{background:#b42318;color:#fff;animation:blink 1s steps(2,start) infinite}
  .on{background:#16443d;color:#9fe3d5} .off{background:#4a3d1c;color:#f3d38d}
  .paused{background:#5a2620;color:#ffc2b8}
  @keyframes blink{to{opacity:.55}}
  .muted{color:#8aa3aa}
  .stage{flex:1;display:flex;align-items:center;justify-content:center;min-height:0}
  img{max-width:100%;max-height:100%;object-fit:contain}
  .msg{color:#8aa3aa;font-size:1.1rem}
</style></head><body><div class="wrap">
  <div class="bar">
    <span class="brand">gaitedge</span>
    <span id="device" class="muted"></span>
    <span id="state" class="pill watch">connecting…</span>
    <span id="recmode" class="pill" title=""></span>
    <span id="health" class="pill watch" title=""></span>
    <span id="motion" class="muted"></span>
    <span id="queue" class="muted"></span>
    <span id="last" class="muted"></span>
    <a href="/walks" style="margin-left:auto;color:#9fd3cb">walks</a>
    <a href="/people" style="color:#9fd3cb">people</a>
    <a href="/calibrate" style="color:#9fd3cb">calibrate</a>
  </div>
  <div class="stage"><img id="feed" alt="live camera">
    <div id="msg" class="msg" style="display:none">Waiting for the camera service…</div></div>
</div>
<script>
const feed=document.getElementById('feed'), msg=document.getElementById('msg');
function connect(){feed.src='/stream?'+Date.now();}
feed.onload=()=>{msg.style.display='none';feed.style.display='';};
feed.onerror=()=>{feed.style.display='none';msg.style.display='';setTimeout(connect,2000);};
connect();
async function poll(){
  try{
    const s=await (await fetch('/status',{cache:'no-store'})).json();
    document.getElementById('device').textContent=s.device||'';
    const st=document.getElementById('state');
    if(s.calibrating){st.className='pill watch';st.textContent='lens calibration';}
    else if(s.recording){st.className='pill rec';st.textContent='● REC '+s.recording_s.toFixed(0)+' s';}
    else{st.className='pill watch';st.textContent=s.state||'watching';}
    const r=s.recording_status, rm=document.getElementById('recmode');
    if(r){
      const cls=r.now==='recording'?'on':r.now==='paused'||r.now==='camera off'?'paused':r.enabled?'on':'off';
      rm.className='pill '+cls;
      rm.textContent=r.enabled?(r.now==='paused'?'recording paused':'recording on · '+r.mode)
                              :'recording off · manual';
      rm.title=r.detail;
    }else{rm.textContent='';}
    const h=s.health, hp=document.getElementById('health');
    if(h){
      hp.className='pill '+(h.status==='ok'?'on':h.status==='error'?'paused':'off');
      hp.textContent='health '+h.status;
      hp.title=(h.issues||[]).map(i=>i.message).join('\\n');
    }else{hp.textContent='';}
    document.getElementById('motion').textContent=
      s.motion==null?'':'motion '+(100*s.motion).toFixed(1)+'%';
    const q=s.queue||{};
    document.getElementById('queue').textContent=
      'waiting '+((q.pending||0)+(q.processing||0))+' · done '+(q.done||0);
    document.getElementById('last').textContent=s.last_result?('last: '+s.last_result):'';
    if(q.processing)document.getElementById('queue').textContent+=' · analysing now';
  }catch(e){document.getElementById('state').textContent='service not running';}
  setTimeout(poll,1000);
}
poll();
</script></body></html>"""


class Preview:
    """Latest annotated frame plus status, served over HTTP."""

    def __init__(self, *, host: str = "127.0.0.1", port: int = 8080, fps: float = 8.0,
                 width: int = 960, status: Optional[Callable[[], dict]] = None,
                 get_routes: Optional[dict] = None, post_routes: Optional[dict] = None,
                 prefix_routes: Optional[dict] = None,
                 allow_remote_changes: bool = False):
        self.fps = float(fps)
        self.width = int(width)
        self._status_fn = status or (lambda: {})
        # Extra pages: path -> fn() -> (status, content type, body), and for
        # POST, fn(json body) -> (status, content type, body). Requests that
        # change something are only taken from the device itself unless
        # allowed: the view may be opened to the network to aim a camera, and
        # that should not let anyone on the network recalibrate it.
        self._get_routes = dict(get_routes or {})
        self._post_routes = dict(post_routes or {})
        # GET pages under a path prefix (e.g. one per walk): prefix ->
        # fn(Request) -> (status, content type, body[, extra headers]).
        self._prefix_routes = dict(prefix_routes or {})
        self._allow_remote_changes = allow_remote_changes
        #: The most recent full-size camera frame (a reference, not a copy).
        self.latest: Optional[np.ndarray] = None
        self._jpeg: Optional[bytes] = None
        self._cond = threading.Condition()
        self._last_encode = 0.0
        self._viewers = 0
        self._lock = threading.Lock()
        self._server = ThreadingHTTPServer((host, int(port)), self._handler())
        self._server.daemon_threads = True
        self.port = self._server.server_address[1]
        self._thread = threading.Thread(target=self._server.serve_forever,
                                        name="preview", daemon=True)
        self._thread.start()

    # -- fed by the camera loop ----------------------------------------------
    def offer(self, image: np.ndarray, *, recording_s: Optional[float] = None,
              motion: Optional[float] = None, banner: Optional[str] = None,
              draw: Optional[Callable[[np.ndarray, float], None]] = None) -> None:
        """Called for every camera frame; encodes only a few per second."""
        self.latest = image
        now = time.monotonic()
        # Nobody watching: no work at all. Otherwise at most `fps` encodes.
        if (self._viewers == 0 and self._jpeg is not None) or \
                now - self._last_encode < 1.0 / self.fps:
            return
        self._last_encode = now
        jpeg = _annotate_and_encode(image, self.width, recording_s, motion, banner, draw)
        with self._cond:
            self._jpeg = jpeg
            self._cond.notify_all()

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()

    # -- HTTP ------------------------------------------------------------------
    def _handler(self):
        preview = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):  # the service log is for walks, not page loads
                pass

            def do_GET(self):  # noqa: N802
                path = self.path.split("?")[0]
                if path == "/":
                    return self._send(200, "text/html; charset=utf-8", PAGE.encode())
                if path == "/status":
                    body = json.dumps(preview._status_fn(), default=str).encode()
                    return self._send(200, "application/json", body)
                if path == "/snapshot.jpg":
                    if preview._jpeg is None:
                        return self._send(503, "text/plain", b"no frame yet")
                    return self._send(200, "image/jpeg", preview._jpeg)
                if path == "/stream":
                    return self._stream()
                if path in preview._get_routes:
                    return self._send(*preview._get_routes[path]())
                for prefix, fn in preview._prefix_routes.items():
                    if path.startswith(prefix):
                        request = Request(path=path, rest=path[len(prefix):],
                                          headers=self.headers,
                                          local=_is_local(self.client_address[0]),
                                          query=_query(self.path))
                        return self._send(*fn(request))
                self._send(404, "text/plain", b"not found")

            def do_POST(self):  # noqa: N802
                path = self.path.split("?")[0]
                if path not in preview._post_routes:
                    return self._send(404, "text/plain", b"not found")
                if not (preview._allow_remote_changes or _is_local(self.client_address[0])):
                    return self._send(403, "application/json", json.dumps(
                        {"ok": False, "message": "changes can only be made from the "
                         "device itself (or set preview.allow_remote_changes)"}).encode())
                length = int(self.headers.get("Content-Length") or 0)
                if length > 1_000_000:
                    return self._send(413, "text/plain", b"too large")
                try:
                    body = json.loads(self.rfile.read(length) or b"{}")
                except ValueError:
                    return self._send(400, "text/plain", b"not JSON")
                try:
                    result = preview._post_routes[path](body)
                except Exception as exc:  # noqa: BLE001 - answer, do not drop fetch
                    log.exception("local page action %s failed", path)
                    result = (500, "application/json", json.dumps(
                        {"ok": False, "message": f"{type(exc).__name__}: {exc}"}).encode())
                self._send(*result)

            def _send(self, status, ctype, body, headers=None):
                self.send_response(status)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                for key, value in (headers or {}).items():
                    self.send_header(key, value)
                self.end_headers()
                try:
                    self.wfile.write(body)
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                    pass  # a video player that only wanted the first bytes

            def _stream(self):
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                with preview._lock:
                    preview._viewers += 1
                try:
                    last = None
                    while True:
                        with preview._cond:
                            preview._cond.wait_for(lambda: preview._jpeg is not last,
                                                   timeout=5.0)
                            jpeg = preview._jpeg
                        if jpeg is None or jpeg is last:
                            continue
                        last = jpeg
                        self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n"
                                         + f"Content-Length: {len(jpeg)}\r\n\r\n".encode()
                                         + jpeg + b"\r\n")
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                    pass
                finally:
                    with preview._lock:
                        preview._viewers -= 1

        return Handler


@dataclass
class Request:
    """What a prefix route is told about a GET request."""
    path: str
    rest: str            # the path after the route's prefix
    headers: Any         # the request headers (e.g. Range, for video seeking)
    local: bool          # from the device itself, not the network
    query: dict = field(default_factory=dict)   # ?a=1&b=2 -> {"a": "1", "b": "2"}


def _query(raw_path: str) -> dict:
    from urllib.parse import parse_qsl, urlsplit

    return dict(parse_qsl(urlsplit(raw_path).query))


def _is_local(address: str) -> bool:
    return address in ("127.0.0.1", "::1") or address.startswith("::ffff:127.")


def _annotate_and_encode(image: np.ndarray, width: int, recording_s: Optional[float],
                         motion: Optional[float], banner: Optional[str] = None,
                         draw: Optional[Callable[[np.ndarray, float], None]] = None) -> bytes:
    import cv2

    h, w = image.shape[:2]
    scale = 1.0
    if w > width:
        scale = width / w
        image = cv2.resize(image, (width, int(round(h * scale))),
                           interpolation=cv2.INTER_AREA)
    else:
        image = image.copy()
    if draw is not None:
        draw(image, scale)
    if banner:
        cv2.rectangle(image, (0, 0), (image.shape[1], 34), (20, 38, 45), -1)
        cv2.putText(image, banner, (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (230, 240, 240), 1, cv2.LINE_AA)
    if recording_s is not None:
        cv2.rectangle(image, (0, 0), (image.shape[1] - 1, image.shape[0] - 1),
                      (24, 35, 180), 6)
        label = f"REC {recording_s:4.0f} s"
        cv2.circle(image, (26, 30), 9, (24, 35, 220), -1)
        cv2.putText(image, label, (44, 39), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                    (255, 255, 255), 2, cv2.LINE_AA)
    if motion is not None:
        # A small meter of what the motion trigger sees, bottom left.
        bar = int(min(1.0, motion / 0.10) * 160)
        y = image.shape[0] - 18
        cv2.rectangle(image, (14, y - 8), (174, y + 2), (60, 60, 60), -1)
        cv2.rectangle(image, (14, y - 8), (14 + bar, y + 2), (99, 200, 160), -1)
        cv2.putText(image, "motion", (182, y + 2), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    (230, 230, 230), 1, cv2.LINE_AA)
    ok, buf = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 75])
    return buf.tobytes() if ok else b""
