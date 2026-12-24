# CadenceCare dashboard

A static web page for care staff and installers. It opens on **People**, with
**Walks** and **Devices** as secondary views:

- **people**: confirmed person groups, naming and room, last usable walk,
  baseline-forming progress, recent speed/cadence, and per-person trend dots;
- **walks** with their person, baseline/provisional state, results, measures,
  recording feedback and the annotated replay video;
- **devices**: health, recording state, queue, disk, CPU temperature, last
  walk, anything wrong, and actions such as pause/resume, restart, logs,
  retry uploads, send older walks, delete one walk, and clear all walks.

Slice 1 does not include an alerts workflow. The dashboard says plainly when
baselines are still forming and does not invent a decline alert.

The Pi writes its status and walks to Firestore, and uploads replay videos to
Cloudinary. The page asks a Pi to do something by adding a *command*. The Pi
checks for commands every 15 seconds, runs only the actions it knows, and
writes back the outcome under "Recent actions".

Deleting a walk removes it everywhere: on the Pi, in Firestore and in
Cloudinary. If the Pi is offline, the deletion waits and runs when it
reconnects. Restart, pause and log requests expire after 15 minutes, so an
old request doesn't fire unexpectedly.

## What leaves the Pi

| Sent | Not sent |
|---|---|
| Results: summary, measures, flags, recording feedback | The raw recording |
| Confirmed pseudonymous person-group id and person summary | Face pictures, face embeddings, and body-proportion signatures |
| Staff-entered display name and room | Unconfirmed local grouping suggestions |
| The annotated replay, with everything outside the walking area blacked out | The gait event list, analysis logs (unless you press "Get recent logs") |
| Device status and health |  |

Each replay gets an unguessable name in Cloudinary. A Cloudinary link still
works for anyone who has it, so don't share links outside the team. Firestore
only gives the links to signed-in staff accounts.

## One-time setup

You need a Google account for Firebase and a Cloudinary account. The free
plans are enough for a few devices.

### 1. Firebase project

1. Go to <https://console.firebase.google.com>, choose **Add project**, and
   name it (for example `gait-devices`). Analytics is not needed.
2. Go to **Build > Firestore Database > Create database**. Choose **production
   mode** and the location nearest you. The location can't be changed later.
3. Go to **Build > Authentication > Get started > Email/Password** and enable it.
   Under **Users > Add user**, create an account for each staff member.
4. Add the approved staff: **Firestore > Start collection** `staff`. For each
   staff member, add a document whose **Document ID is their User UID**, which
   is shown in the Authentication users list. It needs one field, for
   example `name: "Asha"`. Accounts not in `staff` can sign in but see nothing.
5. Go to **Project settings > General > Your apps > Add app > Web (</>)**.
   Keep the `firebaseConfig` values it shows: they become the `FIREBASE_*`
   environment variables in step 6. For local testing, copy `.env.example` to
   `.env`, fill it in, and run `node build.mjs`. `.env` and the generated
   `public/firebase-config.js` are ignored by git.

### 2. Firebase key for the Pi

**Project settings > Service accounts > Generate new private key** downloads
a JSON file. This file can write to the whole database, so treat it like a
password: never put it in git, email or chat.

Copy it to the Pi, then:

```bash
sudo mv firebase-service-account.json /etc/gaitedge/firebase-service-account.json
sudo chown root:gaitedge /etc/gaitedge/firebase-service-account.json
sudo chmod 640 /etc/gaitedge/firebase-service-account.json
```

### 3. Cloudinary

1. Sign up at <https://cloudinary.com>.
2. On the dashboard, open **API Keys** and note the **Cloud name**, **API key**
   and **API secret**.

### 4. Turn it on on each Pi

Add the following to `/etc/gaitedge/edge.yaml`, using
`sudo nano /etc/gaitedge/edge.yaml`:

```yaml
device:
  id: hallway-1            # unique per Pi; shown on the dashboard
  site: "Sunrise House, ground floor corridor"

cloud:
  enabled: true
  facility_id: pilot-1     # stable id for this facility; same on its devices
  service_account_file: /etc/gaitedge/firebase-service-account.json
  cloudinary:
    cloud_name: your-cloud-name
    api_key: "123456789012345"
    api_secret: "your-api-secret"
```

Then install the update, test and restart. Re-running the installer adds
the one new package, `google-auth`:

```bash
cd /home/admin/Desktop/gait && sudo bash edge/deploy/install_pi.sh
sudo -u gaitedge /opt/gaitedge/venv/bin/python -m gaitedge --config /etc/gaitedge/edge.yaml cloud-check
sudo systemctl restart gaitedge
```

`cloud-check` should print three `[ok ]` lines. To send walks recorded before
the cloud was set up, press **Send older walks** on the dashboard.

People do not appear from face matching in the cloud. First confirm a
suggested group on the device's local People page (`http://localhost:8080/people`
when using the local preview), entering the person's name and room there while
the face pictures are visible. After sync, the confirmed pseudonymous group
appears under **People** with that name and room; staff can correct them in
the dashboard later, and a newer dashboard correction is not overwritten by
device sync. Face pictures and face data remain on the device.

### 5. Publish the security rules

The rules live in Firebase whichever service hosts the page. **Publish them
before you put any data in.** Without them, Firestore's default rules decide
who can read it.

The simplest way is in the console. Open **Firestore Database > Rules**,
replace everything with the contents of `firestore.rules`, and press
**Publish**. Do this again whenever `firestore.rules` changes.

Or, on a laptop with Node.js:

```bash
npm install -g firebase-tools
firebase login
cd dashboard
firebase use --add                          # pick your project
firebase deploy --only firestore:rules,firestore:indexes
```

### 6. Publish the page on Vercel

The page is static files in `public/`. The one build step, `node build.mjs`,
writes `public/firebase-config.js` from environment variables and needs no
packages. `vercel.json` runs it, serves `public/`, and adds security headers
that stop the page being embedded in other sites or indexed by search engines.

Set these under **Project > Settings > Environment Variables** in Vercel,
for Production and Preview, with the values from step 1.5:

| Variable | From `firebaseConfig` |
|---|---|
| `FIREBASE_API_KEY` | `apiKey` |
| `FIREBASE_AUTH_DOMAIN` | `authDomain` |
| `FIREBASE_PROJECT_ID` | `projectId` |
| `FIREBASE_STORAGE_BUCKET` | `storageBucket` (optional) |
| `FIREBASE_MESSAGING_SENDER_ID` | `messagingSenderId` (optional) |
| `FIREBASE_APP_ID` | `appId` |
| `OFFLINE_AFTER_S` | optional, default 300 |

If one is missing, the build fails and names it. After changing a variable,
redeploy so the page picks it up.

**From GitHub (redeploys on every push):**

1. On <https://vercel.com>, go to **Add New > Project** and import the
   repository.
2. Set **Root Directory** to `dashboard`. Leave the Framework Preset as
   **Other**, and leave the build and output settings empty: `vercel.json`
   supplies them.
3. Add the environment variables above, then deploy. The page is live at `https://<name>.vercel.app`.

**Or from a laptop, without GitHub:**

```bash
npm install -g vercel
cd dashboard
vercel            # first time: log in, link or create the project, accept the defaults
vercel env add FIREBASE_API_KEY   # repeat for each variable above
vercel --prod     # publish
```

**Then, in Firebase:**

1. Go to **Authentication > Settings > Authorized domains > Add domain**, and
   add `<name>.vercel.app` plus any custom domain you give it. This lets
   sign-in pages and password-reset emails work from that address.
2. Optionally, lock the web API key to your site. In Google Cloud console,
   open **APIs & Services > Credentials**, choose the "Browser key", and
   under **Website restrictions** add `https://<name>.vercel.app/*`.

Environment variables keep the values out of git, but they are not secret:
the built `firebase-config.js` is served to every visitor. That is expected
for a Firebase web app: it names the project but grants nothing. Access comes from signing in plus the rules.

To use Firebase Hosting instead, fill in `.env` and run `firebase deploy`
from `dashboard/`. `firebase.json` runs `build.mjs` first.

Firestore may show a link to create an index the first time walks load. If
it does, open the link and wait a minute.

When updating an existing deployment for Slice 1, do all three of these:

1. **Republish `firestore.rules`** in Firebase, as in step 5. The People page
   needs collection-group read access, and staff naming needs the limited
   person-update rule.
2. **Deploy `firestore.indexes.json`** with
   `firebase deploy --only firestore:indexes`, or create the index from the
   link Firestore shows if the person page reports that one is required.
   Person detail reads walks by `person_group_id` across devices, which needs
   a collection-group index.
3. **Redeploy the dashboard** on Vercel or Firebase Hosting, as in step 6.
   Republishing rules alone does not update the page, and redeploying the page
   alone does not grant People access.

## Using it

- **People** is the staff triage queue, sorted by attention needed. Open a
  person to see one daily-median speed/cadence dot per day, with that day's
  range. A good day pools at least 6 strides across good walks, or has one
  walk with at least 4 strides, and counts only after that day ends.
  Baseline forms after 3 completed good days and uses
  the median of daily medians; recent change needs 3 good days within
  14 days. Hollow dots are today or days without enough pooled strides.
- Staff can edit only display name and room from the browser. They cannot
  create/delete people or edit walking measures, baselines, or summaries.
- **Walks** keeps the walk table and detail view, with Person and
  Baseline/provisional columns. Choose the device at the top of that view.
- **Devices** keeps the installer/admin view and recent actions.
- The **device cards** show each Pi. A Pi is marked **offline** if
  it hasn't reported for 5 minutes, which you can change with
  the `OFFLINE_AFTER_S` variable.
- **Pause recording** stops new recordings, while walks already recorded are
  still analysed. The pause survives a restart, and the Pi's walks page shows
  it too.
- **Restart service** restarts the gaitedge service; the Pi itself does not
  reboot. A walk being recorded is saved first.
- **Get recent logs** returns the last few hundred log lines under "Recent
  actions".
- **Clear all walks** asks you to type CLEAR. Walks being recorded or analysed
  at that moment are kept, and calibration and settings are never touched.

The same delete, clear and pause controls are on the Pi's own walks page
(`http://localhost:8080/walks`).

## Not covered

- **Alerts workflow** is not in Slice 1: no acknowledgement, resolution,
  notes, or sustained-change alerting yet.
- **Grouping correction** is not in Slice 1: no merge, split, move-walk, or
  visitor marking in the cloud dashboard. Confirm groups locally first.
- **Facility/role hardening** is not in Slice 1. Approved staff can read the
  pilot data; do not treat this as multi-facility access control.
- **Settings, calibration and software updates** can't be changed from the
  dashboard. Use SSH for those (see `edge/README.md`, "Health checks,
  heartbeat and remote access").
- **Rebooting the whole Pi** isn't possible from the dashboard: the service
  runs without root rights on purpose.
- **Alerts when a Pi goes offline** aren't built in. The dashboard shows it,
  but nobody is notified. Use `health.ping_url` with a Healthchecks-style
  service for that.
