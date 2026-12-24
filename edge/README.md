# gaitedge — the headless device

Runs on a Raspberry Pi 5 (8 GB) with a camera attached, with no screen. It
watches the camera, records each walk that passes, analyses it on the device
or sends it to a server for analysis, and uploads the result.

The gait analysis is **not** reimplemented here: it is the `gaitscreen`
package from the repository root, installed as a dependency. The device, the
server and the Streamlit app therefore all measure a walk identically.

```
 camera ──► trigger ──► recorder ──► queue (on disk) ──► worker ──► uploader ──► server
            motion       MKV with       survives          analyse here    retries,
            + pre-roll   real frame     power cuts        (local) or      idempotent
                         timestamps                       forward (remote)
```

## Can the Pi do the processing?

**Yes, with the `full` pose model** — measured on a Pi 5 below. The code
measures this on each device rather than assuming it. Run `gaitedge bench` once on each unit;
`processing.mode: auto` then uses its answer.

### What was measured (development laptop, Intel i5-1135G7, 4 cores / 8 threads)

| | heavy | **full** | lite |
|---|---|---|---|
| pose estimation | 23.8 frames/s | **56.7 frames/s** | 64.8 frames/s |
| a 40 s walk at 60 fps | 1.7 min | **0.7 min** | 0.6 min |
| measures like heavy? (one clip) | reference | **yes** — cadence ±0.5, timing variability ±0.24, time on both feet ±1.3 | borderline — variability +0.93 (limit 1.0), both-feet −1.9 (limit 2.0) |

* `full` measures nearly identically to `heavy` at 2.4x the speed. `lite`
  adds only 14% more speed and sits at the edge of the tolerances, so it is
  not worth it. **`full` is the default.**
* Whole-walk analysis (pose + camera-movement check + analysis) took 84 s
  for a 52 s, four-pass walk with `full` — about 1.5x the pose time alone.
* Video compression at 1280×720: H.264 195 frames/s, MJPEG 215 frames/s.

### Measured on a Raspberry Pi 5 (8 GB, Python 3.13)

`gaitedge bench` on the pilot device, with the comfortable-pace sample clip:

| | measured |
|---|---|
| H.264 recording, 1280×720 | **135 frames/s** — keeps up at 60 fps with room to spare |
| MJPEG recording, 1280×720 | 88 frames/s (slower than H.264 on the Pi; keep `h264`) |
| `heavy` pose estimation | 7.4 frames/s |
| **`full` pose estimation** | **23.9 frames/s** |
| `lite` pose estimation | 30.7 frames/s |

What that means in practice:

* **The Pi can do the processing.** With `full`, pose estimation for a 40 s
  walk takes about 50 s at 30 fps or 100 s at 60 fps; with the rest of the
  analysis, roughly 1.5–3 minutes a walk. `heavy` would take 4–8 minutes.
* **Recording keeps up**, even though the Pi 5 has no hardware H.264 encoder
  and compresses on the CPU. Record at 720p.
* **Analysis does not need to be real time.** Walks are recorded first and
  analysed afterwards, in a lower-priority process that pauses while a new
  walk is being recorded. Bursts queue on disk and drain afterwards. Watch
  `queue.pending` in the heartbeat.
* **Use the official active cooler.** Sustained inference throttles a bare
  Pi 5. The benchmark records the CPU temperature.
* **Send to a server instead (`processing.mode: remote`)** when one Pi serves
  a very busy corridor, when you want the `heavy` model, or when many cameras
  feed one site. The device code is identical either way; only the mode changes.

## Install on a Pi

Raspberry Pi OS **64-bit** (Bookworm). MediaPipe has no 32-bit ARM build.

```bash
git clone <this repository> ~/gait
sudo bash ~/gait/edge/deploy/install_pi.sh  # `bash` needed if the file is not executable
sudo nano /etc/gaitedge/edge.yaml           # device id, coverage_m, server_url, token
sudo -u gaitedge /opt/gaitedge/venv/bin/python -m gaitedge --config /etc/gaitedge/edge.yaml doctor
sudo -u gaitedge /opt/gaitedge/venv/bin/python -m gaitedge --config /etc/gaitedge/edge.yaml record --seconds 40
sudo -u gaitedge /opt/gaitedge/venv/bin/python -m gaitedge --config /etc/gaitedge/edge.yaml bench --clip <that walk> --accuracy
sudo systemctl start gaitedge && journalctl -u gaitedge -f
```

`doctor` checks, in pass/fail lines: libraries, the camera library, ffmpeg,
storage and free space, the pose model (downloaded on first use), that the
camera really delivers the frame rate set, the server, and the benchmark.

## Commands

| command | does |
|---|---|
| `run` | the service: watch, record, analyse or forward, upload |
| `bench --clip F [--accuracy]` | measure recording and analysis speed per model, compare their results, recommend local or remote |
| `record --seconds N` | record one walk now, ignoring the trigger |
| `process FILE [--out DIR]` | analyse any video now; writes `result.json` and `overlay.mp4` |
| `status` | queue, disk use, last benchmark |
| `doctor` | check the install end to end |
| `checkerboard --out board.png` | a board to print for lens calibration |
| `lens-calibrate [--video F]` | measure a wide lens (service stopped); or use `/calibrate` |

## How it behaves

* **When it records.** Background subtraction on a ~160-pixel thumbnail, with
  1.5 s of pre-roll so the first steps are kept. The clip stays open through
  8 s of stillness, because a walker turning at the end of the walkway is out
  of frame for several seconds: closing sooner split a four-pass pilot walk
  into four 2–4-stride clips, too short to measure step-to-step timing. The
  cost is that two people passing within 8 s share a clip.
* **Timing.** Every frame is written with its real capture time (the camera
  sensor's own timestamp on a Pi camera). A frame lost to a busy CPU becomes a
  visible gap, which the analysis already handles, rather than silently
  shortening every stride around it.
* **Power cuts.** Recordings are MKV, which stays readable up to the last
  frame written. The queue is folders moved atomically between states; on
  restart, interrupted analysis is redone and interrupted recordings are kept
  if long enough.
* **Disk.** Finished jobs are pruned past `keep_days` or `max_disk_gb`.
  Nothing undelivered is ever deleted: when undelivered walks fill the
  allowance, recording pauses instead.
* **Privacy.** A clip in which no gait could be measured (a door, someone
  pausing) is deleted on the device, not sent. Raw footage is deleted once the
  server has it (`keep_raw_after_upload: false`). What leaves the device by
  default is the result and the annotated replay.
* **Who walked.** The device describes the walker but does not name them:
  it holds no list of people (and so no faces of residents) to compare
  against. Each result carries an `identity` block — body proportions and,
  with `processing.identity: faces`, up to 8 face embeddings — computed by
  the same `gaitscreen.identity` code the app uses. The platform suggests who
  it was and staff confirm. Results are uploaded as `unassigned`, with only
  the absolute checks applied; personal-trend checks run once the walk has a
  person. The face pass adds ~15 s per walk on a laptop (it re-reads the
  video); expect a few times that on the Pi.
* **Face consent.** `faces` sends embeddings of whoever walked past, including
  people who have not consented; the platform keeps them only for people with
  consent recorded. Where that is not acceptable, set
  `processing.identity: walk` (body proportions only) or `off`.
* **No server configured.** Walks are analysed and kept on the device.

## Live view

The service publishes what the camera sees at `http://127.0.0.1:8080/`:
the image, a red border and `● REC` timer while a walk is being recorded,
the motion level the trigger is reacting to, the queue, the last result, and a
health pill (`ok`, `warning` or `error`; hover it for the issue list).
It encodes a few frames a second, and only while someone is watching.

* **On an attached monitor**, `install_pi.sh` adds
  `~/.config/autostart/gaitedge-preview.desktop` for the user who ran it. At
  desktop login it opens the view full screen if a monitor is connected, and
  does nothing otherwise. Alt+F4 closes it; `/opt/gaitedge/edge/deploy/preview_kiosk.sh`
  reopens it. (The service cannot open the window itself: it runs as a
  system account with no access to the desktop.)
* **From another computer**, set `preview.host: 0.0.0.0` and open
  `http://<pi>:8080`. Useful while aiming the camera; do not leave it open
  where people are filmed.
* `preview.enabled: false` turns it off.

**View-only maintenance mode.** `gaitedge run --view-only` serves the stored
walks and people pages and keeps cloud sync running without opening the
camera, for inspecting walks, confirming people groups, or clearing a sync
backlog while the camera is disconnected. Nothing new is recorded, the
device reports `view only` health, and the dashboard hides pause/resume and
restart actions. It is explicit only: a normal `gaitedge run` still fails
loudly if the camera cannot open, rather than silently hiding a broken
camera. Stop view-only with Ctrl+C, then start the normal service to record.

**Walks** (`/walks`, linked from the live view) shows what the device holds
and what it found, refreshed every few seconds and read straight from the
on-disk queue:

* queue counts, the walk being analysed with elapsed vs. expected time, the
  analysis backlog (from this device's own measured speed), storage against
  the allowance, and CPU temperature;
* every stored walk: when, state, length, dropped frames, headline, quality,
  valid strides, speed, cadence, analysis time;
* one walk in detail: the measure cards, recording feedback with fixes,
  flags, why measures are missing, history, files, the analysis log and the
  annotated replay (the replay only on the device itself or through a tunnel,
  as it shows a person);
* clips discarded since the service started because no gait was measured.

**People** (`/people`) groups the stored walks by face, so all the walks of
one person can be seen together: a face picture per group, how many walks and
when, and each walk's result with its annotated replay playing in place.

* Groups are suggestions, worked out afresh from the face embeddings already
  in each `result.json` (walks whose faces are, on average, at least as alike
  as the slider on the page). Nobody is named and no list of people is kept,
  so this does not change what the device holds about who walked.
* On the pilot office data (292 walks with faces) faces separated people only
  moderately: at the default 0.50 the largest groups were mostly one person
  with some look-alikes mixed in. Raise the slider to split mixed groups,
  lower it to join one person's split groups.
* Face pictures are cut from the walk's clip at the moment the face was
  found, shown only if that face matches the stored embedding, and cached in
  the walk's folder (`faces/`), so they are deleted with the walk.
* Faces are shown only on the device itself or through a tunnel, like the
  replay. With `processing.identity: walk` or `off` new walks add no faces.

## Remote dashboard (Firebase and Cloudinary)

With `cloud.enabled`, each analysed walk is sent to Firestore, with its
annotated replay going to Cloudinary. The device also writes its status every
minute and runs actions requested from the dashboard in `dashboard/`:

- pause or resume recording;
- restart the service;
- fetch recent logs;
- retry uploads;
- send older walks;
- delete a walk;
- clear all walks.

Raw clips, face data and body-proportion signatures stay on the device.
Setup, including the Firebase key and the security rules, is described in
`dashboard/README.md`. To test the settings, run
`sudo -u gaitedge /opt/gaitedge/venv/bin/python -m gaitedge --config /etc/gaitedge/edge.yaml cloud-check`.

On the walks page (`/walks`), each walk has a **Delete** button, and the list
has **Clear all walks** and **Pause recording** buttons. These, like
calibration, work only from the device itself. With cloud sync on, deleting
a walk also deletes the cloud copy. If the device is offline, the cloud
deletion is queued in `cloud_deletions.json` and carried out once it
reconnects.

## Health checks, heartbeat and remote access

The device reports health in three places: the live view health pill,
`GET /status` as `health`, and the heartbeat posted to the server. Health is
`ok`, `warning` or `error`, with an issue list. It covers camera frame age,
actual fps and picture size against settings, disk free space, recording
paused for disk, clock synchronization, calibration and motion-region
warnings, queue backlog, analysis failures, lighting resets, possible camera
bumps, last motion and last measured walk. Last motion and last walk persist
in `health.json` in the storage folder, so a restart does not reset the
no-motion clock.

Relevant settings are under `health:` in the YAML file:

* `heartbeat_s`: how often status is posted when a server is configured,
  and how often the optional ping watcher is pinged.
* `startup_grace_s`: first heartbeat and ping wait this long, so a crash
  loop never pings success. Three or more starts in 10 minutes are reported
  as a restart-loop error, and a camera that opens but never delivers a
  frame is reported stale after `camera_stale_s` plus 30 seconds.
* `ping_url`: optional Healthchecks-style URL such as
  `https://hc-ping.com/<uuid>`. Treat it as a secret. The device sends only
  device ID, health status and issue codes, with no upload token and no
  resident data. Serious `error` health uses the `/fail` URL; `warning`
  still pings success so it is logged without paging anyone.
* `camera_stale_s` and `camera_stale_action`: if no frame arrives for this
  long, report it (`alert`) or exit so systemd restarts the service
  (`restart`, for the Pi; a manually started laptop service will just stop).
* `analysis_timeout_s` and `max_analysis_attempts`: a hung analysis child is
  killed and retried; after the attempt limit the job is quarantined in
  `failed` instead of blocking the queue forever.
* `no_motion_alert_s`: warn if no motion is seen for this long. Set it per
  site or leave it empty; a quiet wing is not automatically a fault.
* `disk_free_min_gb`: warn below this much free space.

The heartbeat is the contract with whatever watches the fleet: a server, a
small monitoring endpoint, or an uptime service. That watcher must alert when
heartbeats stop, for example email after two or three missed beats and SMS
only as escalation. A device that has lost power or network cannot send its
own offline alert. Alert text should stay generic: device ID, site, problem
type and time, with no resident names or health data.

Before a pilot, create one watcher check per unit, set its period to
`health.heartbeat_s` and its grace period to two or three missed beats, add
email plus push recipients, put the ping URL in the Pi config, then test one
forced failure and one recovery. The response runbook is: alert, check the
unit through the SSH tunnel, inspect live feed, service status and logs, ask
the facility contact to check power or network if the Pi is unreachable, and
stop trusting measurements if the camera has moved until recalibration.

For remote checking, keep the preview local-only
(`preview.host: 127.0.0.1`, `allow_remote_changes: false`) and reach it
through SSH. On the same network:

```bash
ssh -L 8080:127.0.0.1:8080 anaisha@<pi-address>
# then open http://127.0.0.1:8080/ on the laptop
```

For a facility Pi reached from home, put the Pi and the operator laptop on
Tailscale or WireGuard before deployment, restrict access to the operator
devices and SSH port, use SSH keys, and get the facility's approval for
remote access in the pilot agreement. Then use the same SSH tunnel over the
private network name, for example `anaisha@cadencecare-hallway-1`. Check the
live feed, `/walks`, `/calibrate`, `systemctl status gaitedge`, recent
`journalctl -u gaitedge` output, and `doctor` if needed. If the camera has
moved, do not silently recalibrate and continue: floor marks, motion region
and speed calibration may all be invalid, so record the incident and
recalibrate properly with the facility.

## Calibrating a hallway

Two separate things, both done on site from the live view's **calibrate**
page (`http://127.0.0.1:8080/calibrate`, on the Pi's screen), with the
service running. Both are saved in the storage folder (`lens.json`,
`floor.json`) and apply from the next walk, without a restart. `doctor` and
`status` show what is in use.

**1. Lens correction (wide-angle cameras only).** A wide lens such as the
Camera Module 3 Wide (102 degrees across) bends straight lines and shrinks
things near the edges of the picture. Timing measures do not care; speed,
step lengths and body proportions do. On a simulated 100-degree lens a
walk's speed read **26% high** with the coverage-length method, and correct
after lens correction (`tests/test_lens_floor.py`; the real figure depends on
the lens, so measure yours).

* Open `calibrate`, print the checkerboard linked there at 100%, glue it
  flat to card. Its printed size does not matter.
* Press **Start** (recording pauses), hold the board up and move it slowly
  through the whole picture: the four corners, along every edge, near and
  far, tilted. The page says which areas are still missing. Press **Finish**.
* It fits two lens models and keeps the one that best predicts boards it was
  *not* fitted to, and reports that error (under 1 px is good). Lines that
  bowed before are shown straight after. A clearly bad fit is not saved.
* Once per camera; it survives moving the camera, but not changing the
  camera's resolution or mode. Correction is applied to the tracked
  landmarks, not the video, so it costs nothing per walk and recordings stay
  as captured; the annotated replay maps the skeleton back onto the picture.
* Without the service: `sudo systemctl stop gaitedge`, then
  `gaitedge lens-calibrate` (prints the same guidance), or record the board
  and run `gaitedge lens-calibrate --video board.mp4`.

**2. Floor marks.** The coverage length is one scale, right only on the taped
line; someone 30 cm off it, 2 m from the camera, reads 15% slow. Four marks
fix the whole floor plane, and speed is then taken from the feet wherever
they are in the marked area.

* Tape a rectangle on the walking path: as long as the picture shows, as
  deep as the strip people walk in. Measure length, depth and one diagonal;
  the diagonal must agree within about 2%.
* On the page, click the tape in order A near-left, B near-right, C
  far-right, D far-left; enter the sizes; do the installer test walk, note
  body height at near and far edges, confirm it, then save. Marks in the
  wrong order, crossed, or not a rectangle are refused with the reason.
* The rectangle is the trusted measurement area. A stride counts only when
  all three footfalls land inside it. The trigger region is derived from the
  rectangle plus about one stride at each end and body height; extensions are
  recorded for entry/exit context but never measured. A manually marked
  motion region overrides the derived trigger region.
* Privacy default: only the walking area is recorded; everything else in the
  picture is blacked out before anything is saved. The trigger still sees the
  whole frame so lighting changes can be told from a person. Lens
  calibration and calibration-page stills use the full picture.
* Check the 0.5 m grid drawn back onto the picture: it should lie on the
  floor, through the tape, parallel to the hallway.
* Re-mark after moving or knocking the camera. Do the lens first on a wide
  camera; if the lens is recalibrated later, the floor marks are corrected
  automatically.

Order of preference for speed: floor marks, then `processing.coverage_m`,
then none. Each result records which was used (`processing.geometry`).
Changes from other computers are refused unless
`preview.allow_remote_changes: true`.

## Upload API (what the server must implement)

Full contract in `gaitedge/uploader.py`; an executable reference in
`tools/dev_receiver.py`.

* `POST /api/v1/walks`, multipart: `manifest` (JSON) always; `result` +
  `overlay` when analysed on the device; `clip` (MKV, store unmodified — the
  timestamps inside are part of the measurement) when the server is to
  analyse it. Headers: `Authorization: Bearer <token>`, `X-Device-Id`,
  `Idempotency-Key: <job id>`.
* A repeated `Idempotency-Key` must be answered 200/409, never stored twice:
  a device that lost the reply sends again.
* 408, 429 and 5xx are retried with backoff (15 s doubling to 15 min); other
  4xx are permanent and not retried.
* `result` is `gaitedge.result/2`: as `/1`, plus `identity`
  (`signature` — view and body/gait traits; `faces` — list of `embedding`
  (128 floats, unit length), `score`, `size_px`, `t`; `seconds`; `error` if
  the pass failed). Signatures from the `full` model differ slightly from
  `heavy` (thigh-to-shin 0.941 vs 0.929 on one clip): keep one model per site.
* `POST /api/v1/devices/<id>/heartbeat`: JSON status every
  `health.heartbeat_s` seconds (default 5 minutes) — version, state,
  processing mode, queue depths, disk, CPU temperature, and the full
  `health` object described above. The server or watcher should alert on
  missed heartbeats and on `health.status` becoming `error`.

## Development without a Pi

```bash
cd edge
python tools/dev_receiver.py --port 8700 --store received --token devtoken   # one terminal
# edge.yaml with camera.backend: file and camera.source: ../app/samples/vishal_limping.mp4
PYTHONPATH="../src:." python -m gaitedge --config edge.yaml run
PYTHONPATH="../src:." python -m pytest tests
```

The `file` backend replays a recording with its real timestamps, so the whole
loop — trigger, recorder, queue, analysis, upload — runs on any computer.

## Not verified yet

* **Lens and floor calibration on real hardware.** Tested against simulated
  cameras with known geometry (lens recovered to ~0.1 px typical, floor
  distances to 5 mm) and the page end to end, but not yet with a real
  Camera Module 3 Wide or a real hallway. Do it once and compare a walked,
  measured distance before relying on it. The full-view sensor mode of that
  camera is believed to top out near 56 fps; `doctor` shows what you get.

* **Live camera recording on the Pi.** `install_pi.sh` and `bench` have run
  on a Pi 5; the `picamera2` capture path and the systemd service have not
  yet been confirmed recording real walks. `doctor` is the first thing to run
  on a new unit.
* **picamera2 alongside pip packages.** picamera2 comes from apt and the
  venv uses `--system-site-packages`; if pip's newer numpy clashes with an
  apt-built module, `doctor` will show it on the picamera2 line.
* **Model agreement** was checked on one pilot clip. Run
  `bench --accuracy` on a few walks from the real site before relying on
  `full`.
