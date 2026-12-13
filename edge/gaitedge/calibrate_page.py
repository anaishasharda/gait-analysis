"""The live view's calibration page: lens and floor marks, on the device's screen.

Served by :class:`~gaitedge.preview.Preview` at ``/calibrate`` while the
service runs, so it uses the camera exactly as it records -- same mode, same
resolution, same mounting -- without stopping anything. Changes are accepted
only from the device itself unless ``preview.allow_remote_changes`` is set.

The floor marks are stored as clicked, on the picture as the camera takes it.
Lens correction is applied to them when they are used, so recalibrating the
lens later does not mean marking the floor again.
"""
from __future__ import annotations

import json
import logging
from typing import TYPE_CHECKING

import numpy as np

from . import geometry

if TYPE_CHECKING:
    from .agent import Agent

log = logging.getLogger("gaitedge")


def routes(agent: "Agent") -> tuple[dict, dict]:
    page = _Page(agent)
    get = {"/calibrate": page.html, "/calibrate/state": page.state,
           "/calibrate/still.jpg": page.still, "/calibrate/check.jpg": page.check,
           "/calibrate/board.png": page.board}
    post = {"/calibrate/floor": page.save_floor, "/calibrate/floor/delete": page.delete_floor,
            "/calibrate/lens/start": page.lens_start, "/calibrate/lens/finish": page.lens_finish,
            "/calibrate/lens/cancel": page.lens_cancel,
            "/calibrate/lens/delete": page.delete_lens,
            "/calibrate/motion-region": page.save_motion_region,
            "/calibrate/motion-region/delete": page.delete_motion_region}
    return get, post


def _json(status: int, payload: dict):
    return status, "application/json", json.dumps(payload, default=str).encode()


class _Page:
    def __init__(self, agent: "Agent"):
        self.agent = agent
        self.settings = agent.settings

    # -- reads -----------------------------------------------------------------
    def html(self):
        return 200, "text/html; charset=utf-8", PAGE.encode()

    def state(self):
        size = self.agent.frame_size
        floor = lens = None
        try:
            f = geometry.load_floor(self.settings)
            floor = f.to_dict() if f else None
        except Exception as exc:  # noqa: BLE001
            floor = {"error": str(exc)}
        try:
            m = geometry.load_lens(self.settings)
            lens = {"summary": m.describe(), **m.to_dict()} if m else None
        except Exception as exc:  # noqa: BLE001
            lens = {"error": str(exc)}
        try:
            r = geometry.load_motion_region(self.settings)
            motion_region = r.to_dict() if r else None
            if r is not None:
                warning = r.view_warning(self.settings)
                if warning:
                    motion_region = {**motion_region, "warning": warning}
        except Exception as exc:  # noqa: BLE001
            motion_region = {"error": str(exc)}
        session = self.agent.lens_session
        return _json(200, {"width": size[0] if size else None,
                           "height": size[1] if size else None,
                           "floor": floor, "lens": lens,
                           "motion_region": motion_region,
                           "lens_session": session.status() if session else None,
                           "lens_result": getattr(self.agent, "lens_result", None),
                           "coverage_m": self.settings["processing.coverage_m"]})

    def still(self):
        frame = self.agent.preview_frame()
        if frame is None:
            return 503, "text/plain", b"no camera frame yet"
        return 200, "image/jpeg", _jpeg(frame, 90)

    def check(self):
        """The camera's picture with the saved floor's 0.5 m grid drawn on."""
        import cv2

        frame = self.agent.preview_frame()
        floor = geometry.load_floor(self.settings)
        if frame is None or floor is None:
            return 404, "text/plain", b"no floor marks saved"
        image = frame.copy()
        h, w = image.shape[:2]
        lens = _lens_or_none(self.settings, w, h)
        try:
            lines = floor.grid_lines(w, h, lens=lens, step_m=0.5)
        except Exception as exc:  # noqa: BLE001
            return 409, "text/plain", str(exc).encode()
        for line in lines:
            pts = line[np.isfinite(line).all(axis=1)].round().astype(np.int32)
            if len(pts) > 1:
                cv2.polylines(image, [pts], False, (0, 0, 0), 4, cv2.LINE_AA)
                cv2.polylines(image, [pts], False, (60, 220, 255), 2, cv2.LINE_AA)
        for label, (x, y) in zip("ABCD", np.asarray(floor.points) * (w, h)):
            cv2.circle(image, (int(x), int(y)), 9, (30, 60, 230), 2, cv2.LINE_AA)
            cv2.putText(image, label, (int(x) + 10, int(y) - 10), cv2.FONT_HERSHEY_SIMPLEX,
                        0.9, (30, 60, 230), 2, cv2.LINE_AA)
        return 200, "image/jpeg", _jpeg(image, 88)

    def board(self):
        import tempfile
        from pathlib import Path

        from .lens_session import checkerboard_png

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "board.png"
            checkerboard_png(path)
            return 200, "image/png", path.read_bytes()

    # -- floor -----------------------------------------------------------------
    def save_floor(self, body: dict):
        from gaitscreen.calibration.floor import FloorSetup
        from gaitscreen.calibration.model import CalibrationError

        size = self.agent.frame_size
        if not size:
            return _json(409, {"ok": False, "message": "the camera is not running yet"})
        w, h = size
        if not body.get("diagonal_m"):
            return _json(400, {"ok": False, "message": "Measure diagonal A-C; it must agree within about 2%."})
        if not body.get("test_walk_confirmed"):
            return _json(400, {"ok": False, "message": "Do the installer test walk and confirm it before saving."})
        try:
            setup = FloorSetup.from_pixels(
                body.get("points") or [], w, h, length_m=float(body.get("length_m") or 0),
                depth_m=float(body.get("depth_m") or 0),
                diagonal_m=float(body["diagonal_m"]) if body.get("diagonal_m") else None,
                lens=_lens_or_none(self.settings, w, h))
            setup.calibration_for(w, h, lens=_lens_or_none(self.settings, w, h))
            setup.body_height_near_frac = float(body["body_height_near_frac"]) if body.get("body_height_near_frac") else None
            setup.body_height_far_frac = float(body["body_height_far_frac"]) if body.get("body_height_far_frac") else None
            from datetime import datetime, timezone
            setup.validated_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
        except (CalibrationError, ValueError, TypeError) as exc:
            return _json(400, {"ok": False, "message": str(exc)})
        setup.save(geometry.floor_path(self.settings))
        self.agent.reset_trigger()
        log.info("floor marks saved: %s%s", setup.describe(),
                 f" ({setup.notes})" if setup.notes else "")
        return _json(200, {"ok": True, "message": f"Saved: {setup.describe()}. Used from the "
                           "next walk.", "warnings": [n for n in setup.notes.split("; ") if n]})

    def delete_floor(self, _body):
        geometry.floor_path(self.settings).unlink(missing_ok=True)
        log.info("floor marks removed")
        return _json(200, {"ok": True, "message": "Floor marks removed."})

    # -- motion region ---------------------------------------------------------
    def save_motion_region(self, body: dict):
        try:
            size = self.agent.frame_size
            region = geometry.MotionRegion.from_points(
                body.get("points") or [],
                camera_backend=str(self.settings["camera.backend"]),
                sensor_mode=str(self.settings["camera.sensor_mode"]),
                rotate=int(self.settings["camera.rotate"]),
                width=size[0] if size else int(self.settings["camera.width"]),
                height=size[1] if size else int(self.settings["camera.height"]))
        except (ValueError, TypeError) as exc:
            return _json(400, {"ok": False, "message": str(exc)})
        region.save(geometry.motion_region_path(self.settings))
        self.agent.reset_trigger()
        log.info("motion region saved: %s", region.describe())
        return _json(200, {
            "ok": True,
            "message": f"Saved motion region: {region.describe()}. Motion "
                       "outside it will not start a recording. The background "
                       "is relearning now; wait about 20 seconds before testing.",
            "motion_region": region.to_dict(),
        })

    def delete_motion_region(self, _body):
        geometry.motion_region_path(self.settings).unlink(missing_ok=True)
        self.agent.reset_trigger()
        log.info("motion region removed")
        return _json(200, {
            "ok": True,
            "message": "Motion region removed. The whole picture counts again. "
                       "The background is relearning now.",
        })

    # -- lens ------------------------------------------------------------------
    def lens_start(self, body: dict):
        from .lens_session import DEFAULT_PATTERN

        size = self.agent.frame_size
        if not size:
            return _json(409, {"ok": False, "message": "the camera is not running yet"})
        pattern = tuple(int(v) for v in (body.get("pattern") or DEFAULT_PATTERN))
        self.agent.start_lens_session(pattern)
        return _json(200, {"ok": True, "message": "Collecting. Recording is paused."})

    def lens_finish(self, _body):
        from gaitscreen.calibration.lens import GOOD_RMS_PX, MIN_COVERAGE

        session = self.agent.lens_session
        if session is None:
            return _json(409, {"ok": False, "message": "no lens calibration in progress"})
        self.agent.end_lens_session()
        try:
            model, problems, (before, after) = session.finish()
        except Exception as exc:  # noqa: BLE001
            return _json(400, {"ok": False, "message": str(exc)})
        result = {"summary": model.describe(), "problems": problems,
                  "bow_before_px": round(before, 1), "bow_after_px": round(after, 2)}
        # Saved despite small problems (better than none on a wide lens); not
        # when the fit is clearly wrong, which would make things worse.
        if model.error_px > 2 * GOOD_RMS_PX or model.coverage < 0.6 * MIN_COVERAGE:
            self.agent.lens_result = {**result, "saved": False}
            return _json(400, {"ok": False, "message": "Not saved: " + "; ".join(problems),
                               **result})
        model.save(geometry.lens_path(self.settings))
        self.agent.lens_result = {**result, "saved": True}
        log.info("lens calibration saved: %s", model.describe())
        return _json(200, {"ok": True, "message": "Saved. Used from the next walk.", **result})

    def lens_cancel(self, _body):
        session = self.agent.lens_session
        self.agent.end_lens_session()
        if session:
            session.cancel()
        return _json(200, {"ok": True, "message": "Cancelled. Recording resumed."})

    def delete_lens(self, _body):
        geometry.lens_path(self.settings).unlink(missing_ok=True)
        self.agent.lens_result = None
        log.info("lens calibration removed")
        return _json(200, {"ok": True, "message": "Lens correction removed."})


def _lens_or_none(settings, width: int, height: int):
    try:
        lens = geometry.load_lens(settings)
        if lens is not None:
            lens.scaled_to(width, height)
        return lens
    except Exception:  # noqa: BLE001 - a lens for another shape is simply not used
        return None


def _jpeg(image, quality: int) -> bytes:
    import cv2

    ok, buf = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return buf.tobytes() if ok else b""


PAGE = """<!doctype html>
<html><head><meta charset="utf-8"><title>gaitedge calibration</title>
<meta name="viewport" content="width=device-width,initial-scale=1">
<style>
  :root{--bg:#0e1a1f;--card:#13262d;--ink:#e8f0f2;--muted:#8aa3aa;--accent:#3fb6a8;--bad:#e06c5a;--warn:#e8a33d}
  body{margin:0;background:var(--bg);color:var(--ink);font-family:Inter,-apple-system,"Segoe UI",sans-serif}
  main{max-width:1200px;margin:0 auto;padding:1rem}
  a{color:var(--accent)} h1{font-size:1.4rem;margin:.3rem 0 1rem}
  .card{background:var(--card);border-radius:12px;padding:1rem 1.2rem;margin-bottom:1rem}
  h2{font-size:1.1rem;margin:0 0 .5rem} p,li{color:var(--muted);line-height:1.45}
  button{background:var(--accent);color:#04201c;border:0;border-radius:8px;padding:.5rem .9rem;font-weight:700;cursor:pointer;margin:.2rem .3rem .2rem 0}
  button.secondary{background:#24414b;color:var(--ink)} button:disabled{opacity:.4;cursor:default}
  input{background:#0b161a;color:var(--ink);border:1px solid #2b4a54;border-radius:6px;padding:.35rem;width:6rem}
  label{margin-right:1rem;color:var(--muted)}
  .stage{position:relative;display:inline-block;max-width:100%}
  .stage img{max-width:100%;display:block;border-radius:8px}
  .stage canvas{position:absolute;left:0;top:0;cursor:crosshair}
  .msg{margin:.5rem 0;font-weight:600} .ok{color:var(--accent)} .bad{color:var(--bad)} .warn{color:var(--warn)}
  .pill{display:inline-block;padding:.1rem .55rem;border-radius:999px;background:#24414b;margin-right:.4rem}
</style></head><body><main>
<h1>Calibration <a href="/" style="font-size:.9rem;margin-left:1rem">back to live view</a></h1>

<div class="card"><h2>1. Lens correction <span id="lensBadge" class="pill"></span></h2>
<p>Needed for wide-angle cameras (e.g. Camera Module 3 <em>Wide</em>); optional otherwise.
Do it once per camera, before marking the floor.
<a href="/calibrate/board.png" target="_blank">Print the checkerboard</a> at 100% and glue it flat to card.
Press <b>Start</b>, then hold the board up to the camera and move it slowly through the whole picture:
the four corners, along every edge, near and far, tilted. Hold it still for a moment in each place.
Recording pauses meanwhile.</p>
<div id="lensInfo" class="msg"></div>
<button id="lensStart">Start</button><button id="lensFinish" disabled>Finish and save</button>
<button id="lensCancel" class="secondary" disabled>Cancel</button>
<button id="lensDelete" class="secondary">Remove lens correction</button>
<div id="lensMsg" class="msg"></div></div>

<div class="card"><h2>2. Floor marks <span id="floorBadge" class="pill"></span></h2>
<p>Put four pieces of tape on the floor at the corners of a rectangle on the walking path:
as long along the walk as the picture shows, as deep as the strip people walk in.
Click them below in order: <b>A</b> near-left, <b>B</b> near-right, <b>C</b> far-right,
<b>D</b> far-left ("near" = closer to the camera). Measure the rectangle; the diagonal
(A to C) is required and must agree within about 2%. Do an installer test walk, note body height as a fraction of picture height at near and far edges, then confirm it.</p>
<div class="stage"><img id="still" alt="camera picture"><canvas id="marks"></canvas></div>
<div style="margin:.6rem 0">
<label>Length A&ndash;B (m) <input id="len" type="number" step="0.01" min="1"></label>
<label>Depth A&ndash;D (m) <input id="dep" type="number" step="0.01" min="0.3"></label>
<label>Diagonal A&ndash;C (m) <input id="diag" type="number" step="0.01"></label>
<label>Body height near (fraction) <input id="bodyNear" type="number" step="0.01" min="0.1" max="1"></label>
<label>Body height far (fraction) <input id="bodyFar" type="number" step="0.01" min="0.1" max="1"></label>
<label><input id="testWalk" type="checkbox"> Installer test walk confirmed</label></div>
<button id="refresh" class="secondary">Take a fresh picture</button>
<button id="undo" class="secondary">Undo last mark</button>
<button id="save">Save floor marks</button>
<button id="floorDelete" class="secondary">Remove floor marks</button>
<div id="floorMsg" class="msg"></div>
<div id="checkBox" style="display:none"><p>Check: the 0.5&nbsp;m grid should lie flat on the floor,
through the tape marks and parallel to the hallway. If it does not, the marks or measurements are off.</p>
<img id="check" style="max-width:100%;border-radius:8px"></div></div>
<div class="card"><h2>3. Motion region <span id="regionBadge" class="pill"></span></h2>
<p>Click around the part of the picture where a resident walks, in order, then save.
Include the resident's whole body, from head to feet. Leave out doors, windows, curtains
and TVs where you can: motion outside this outline will not start a recording.
If a light switches on and both inside and outside change heavily at once, that is
treated as a lighting change, not a walk, and the background relearns.
The start threshold is a share of this outline, so a smaller outline makes the same
person a larger share and the trigger more sensitive.
If no manual region is saved, the trigger region is derived from the floor rectangle plus about one stride at each end and body height. Manual region overrides it. Only the walking area is recorded; everything else is blacked out before saving. Saving or removing a region makes the background relearn,
so wait about 20 seconds before testing it.</p>
<div class="stage"><img id="regionStill" alt="camera picture for motion region">
<canvas id="regionMarks"></canvas></div>
<div style="margin:.6rem 0">
<button id="regionRefresh" class="secondary">Take a fresh picture</button>
<button id="regionUndo" class="secondary">Undo last point</button>
<button id="regionClear" class="secondary">Clear points</button>
<button id="regionSave">Save motion region</button>
<button id="regionDelete" class="secondary">Remove motion region</button></div>
<div id="regionMsg" class="msg"></div></div>
</main>
<script>
const $=id=>document.getElementById(id);
let pts=[], natural=[0,0], polling=null;
let regionPts=[], regionNatural=[0,0], savedRegion=null;
function say(el,text,cls){el.textContent=text||'';el.className='msg '+(cls||'');}
async function post(url,body){
  const r=await fetch(url,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body||{})});
  let j={};try{j=await r.json();}catch(e){}
  return {ok:r.ok&&j.ok!==false,...j};
}
function draw(){
  const img=$('still'),c=$('marks');c.width=img.clientWidth;c.height=img.clientHeight;
  const g=c.getContext('2d'),sx=c.width/natural[0],sy=c.height/natural[1];
  g.lineWidth=2;g.strokeStyle='#ffd166';g.fillStyle='#ffd166';g.font='bold 16px sans-serif';
  if(pts.length>1){g.beginPath();pts.forEach((p,i)=>i?g.lineTo(p[0]*sx,p[1]*sy):g.moveTo(p[0]*sx,p[1]*sy));
    if(pts.length==4)g.closePath();g.stroke();}
  pts.forEach((p,i)=>{g.beginPath();g.arc(p[0]*sx,p[1]*sy,6,0,7);g.fill();g.fillText('ABCD'[i],p[0]*sx+8,p[1]*sy-8);});
}
function loadStill(){const img=$('still');img.onload=()=>{natural=[img.naturalWidth,img.naturalHeight];draw();};
  img.src='/calibrate/still.jpg?'+Date.now();}
function drawRegion(){
  const img=$('regionStill'),c=$('regionMarks');
  c.width=img.clientWidth;c.height=img.clientHeight;
  const g=c.getContext('2d');
  function outline(points,colour,dashed){
    if(!points||points.length<2)return;
    g.save();g.lineWidth=3;g.strokeStyle=colour;g.fillStyle=colour;
    if(dashed)g.setLineDash([8,6]);
    g.beginPath();points.forEach((p,i)=>i?g.lineTo(p[0]*c.width,p[1]*c.height):g.moveTo(p[0]*c.width,p[1]*c.height));
    if(points.length>2)g.closePath();g.stroke();g.restore();
    points.forEach(p=>{g.beginPath();g.arc(p[0]*c.width,p[1]*c.height,5,0,7);g.fill();});
  }
  outline(savedRegion,'#8aa3aa',true);
  outline(regionPts,'#3fb6a8',false);
}
function loadRegionStill(){const img=$('regionStill');
  img.onload=()=>{regionNatural=[img.naturalWidth,img.naturalHeight];drawRegion();};
  img.src='/calibrate/still.jpg?'+Date.now();}
$('marks').onclick=e=>{if(pts.length>=4)return;const c=$('marks'),r=c.getBoundingClientRect();
  pts.push([(e.clientX-r.left)*natural[0]/c.width,(e.clientY-r.top)*natural[1]/c.height]);draw();};
$('undo').onclick=()=>{pts.pop();draw();};
$('refresh').onclick=()=>{loadStill();};
window.onresize=()=>{draw();drawRegion();};
$('save').onclick=async()=>{
  if(pts.length!=4)return say($('floorMsg'),'Click all four marks first (A, B, C, D).','bad');
  const j=await post('/calibrate/floor',{points:pts,length_m:+$('len').value,depth_m:+$('dep').value,
    diagonal_m:$('diag').value?+$('diag').value:null,
    body_height_near_frac:$('bodyNear').value?+$('bodyNear').value:null,
    body_height_far_frac:$('bodyFar').value?+$('bodyFar').value:null,
    test_walk_confirmed:$('testWalk').checked});
  say($('floorMsg'),j.message+(j.warnings&&j.warnings.length?' Note: '+j.warnings.join('; ')+'.':''),j.ok?'ok':'bad');
  if(j.ok){pts=[];draw();refresh();}
};
$('regionMarks').onclick=e=>{if(regionPts.length>=32)return;
  const c=$('regionMarks'),r=c.getBoundingClientRect();
  regionPts.push([(e.clientX-r.left)/c.width,(e.clientY-r.top)/c.height]);drawRegion();};
$('regionRefresh').onclick=()=>{loadRegionStill();};
$('regionUndo').onclick=()=>{regionPts.pop();drawRegion();};
$('regionClear').onclick=()=>{regionPts=[];drawRegion();};
$('regionSave').onclick=async()=>{
  if(regionPts.length<3)return say($('regionMsg'),'Click at least three points around the hallway first.','bad');
  const j=await post('/calibrate/motion-region',{points:regionPts});
  say($('regionMsg'),j.message,j.ok?'ok':'bad');
  if(j.ok){savedRegion=regionPts;regionPts=[];drawRegion();refresh();}
};
$('regionDelete').onclick=async()=>{
  if(!confirm('Remove the motion region? The whole picture will count again.'))return;
  const j=await post('/calibrate/motion-region/delete');
  say($('regionMsg'),j.message,j.ok?'ok':'bad');
  if(j.ok){savedRegion=null;regionPts=[];drawRegion();refresh();}
};
$('floorDelete').onclick=async()=>{if(!confirm('Remove the floor marks? Speed will fall back to the coverage length, if set.'))return;
  const j=await post('/calibrate/floor/delete');say($('floorMsg'),j.message,j.ok?'ok':'bad');refresh();};
$('lensStart').onclick=async()=>{const j=await post('/calibrate/lens/start');say($('lensMsg'),j.message,j.ok?'ok':'bad');refresh();};
$('lensCancel').onclick=async()=>{const j=await post('/calibrate/lens/cancel');say($('lensMsg'),j.message,j.ok?'ok':'bad');refresh();};
$('lensFinish').onclick=async()=>{say($('lensMsg'),'Working it out (can take a minute)...','');
  const j=await post('/calibrate/lens/finish');
  say($('lensMsg'),j.message+(j.summary?' '+j.summary+'.':'')+(j.bow_before_px!=null?' Straight lines bowed '+j.bow_before_px+' px before, '+j.bow_after_px+' px after.':'')+
    (j.problems&&j.problems.length?' Problems: '+j.problems.join('; '):''),j.ok?(j.problems&&j.problems.length?'warn':'ok'):'bad');refresh();};
$('lensDelete').onclick=async()=>{if(!confirm('Remove the lens correction?'))return;
  const j=await post('/calibrate/lens/delete');say($('lensMsg'),j.message,j.ok?'ok':'bad');refresh();};
async function refresh(){
  const s=await (await fetch('/calibrate/state',{cache:'no-store'})).json();
  $('lensBadge').textContent=s.lens?(s.lens.error?'unreadable':'saved'):'none';
  $('floorBadge').textContent=s.floor?(s.floor.error?'unreadable':'saved'):(s.coverage_m?'using coverage length':'none');
  $('regionBadge').textContent=s.motion_region?(s.motion_region.error?'unreadable':s.motion_region.warning?'camera view changed':'saved'):'whole picture';
  if(s.motion_region&&s.motion_region.warning)say($('regionMsg'),s.motion_region.warning+'. The whole picture counts until you mark it again.','bad');
  savedRegion=s.motion_region&&s.motion_region.points?s.motion_region.points:null;
  drawRegion();
  const ses=s.lens_session;
  $('lensStart').disabled=!!ses;$('lensCancel').disabled=!ses;$('lensFinish').disabled=!(ses&&ses.ready);
  if(ses){say($('lensInfo'),`${ses.views}/${ses.needed}+ views, picture covered ${Math.round(100*ses.coverage)}%. `+
     (ses.board_visible?'Board seen. ':'Board not seen. ')+ses.hint,ses.ready?'ok':'warn');
     if(!polling)polling=setInterval(refresh,1000);}
  else{if(polling){clearInterval(polling);polling=null;}
     say($('lensInfo'),s.lens&&s.lens.summary?'Current: '+s.lens.summary:'',''); }
  if(s.floor&&!s.floor.error){$('len').value=$('len').value||s.floor.length_m;$('dep').value=$('dep').value||s.floor.depth_m;
    if(s.floor.diagonal_m&&!$('diag').value)$('diag').value=s.floor.diagonal_m;
    $('checkBox').style.display='';$('check').src='/calibrate/check.jpg?'+Date.now();}
  else $('checkBox').style.display='none';
}
loadStill();loadRegionStill();refresh();
</script></body></html>"""
