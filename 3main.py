# -------------------------------------------------------------------
# Text-to-Video + Text-to-Audio Generation Server (UI + API)
# Upgrades: structured logging, background job manager, SSE progress
# -------------------------------------------------------------------

import os
import json
import uuid
from datetime import datetime
from typing import List, Dict, Optional
import webbrowser
import threading
import time
import gc
import asyncio
import logging
import sqlite3
try:
    import torch
except Exception:
    torch = None
import numpy as np
import soundfile as sf
try:
    from moviepy.editor import ImageSequenceClip
except Exception:
    ImageSequenceClip = None

# FastAPI imports (used later in the file)
from fastapi import FastAPI, Request, Form, UploadFile, File, BackgroundTasks, APIRouter, HTTPException, Depends
from fastapi.responses import HTMLResponse, RedirectResponse, StreamingResponse, JSONResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles

# Root and output directories
ROOT_DIR = os.path.dirname(__file__)
OUTPUTS_DIR = os.path.join(ROOT_DIR, "outputs")
OUTPUT_VIDEO_DIR = os.path.join(OUTPUTS_DIR, "video")
OUTPUT_AUDIO_DIR = os.path.join(OUTPUTS_DIR, "audio")
VIDEO_MODELS_DIR = os.path.join(ROOT_DIR, "models")
PRESETS_FILE = os.path.join(ROOT_DIR, "presets.txt")
SAMPLE_RATE = 22050

os.makedirs(OUTPUT_VIDEO_DIR, exist_ok=True)
os.makedirs(OUTPUT_AUDIO_DIR, exist_ok=True)

# Device detection
device = "cuda" if (torch is not None and torch.cuda.is_available()) else "cpu"

# Basic structured logging
logger = logging.getLogger("t2v")
logger.setLevel(logging.INFO)
logs_dir = os.path.join(ROOT_DIR, "logs")
os.makedirs(logs_dir, exist_ok=True)
fh = logging.FileHandler(os.path.join(logs_dir, "server.log"))
sh = logging.StreamHandler()
fmt = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
fh.setFormatter(fmt)
sh.setFormatter(fmt)
if not logger.handlers:
    logger.addHandler(fh)
    logger.addHandler(sh)

logger.info("Logger initialized. Device: %s", device)

# In-memory job store for background generation jobs
JOB_STORE = {}

# SSE event sequencing and history for resume support
EVENT_SEQ = 0
EVENT_HISTORY = []  # list of {'seq': int, 'payload': dict}
# Allow override via environment variable; default to 10000 for a larger resume window
try:
    EVENT_HISTORY_MAX = int(os.environ.get('EVENT_HISTORY_MAX', '10000'))
except Exception:
    EVENT_HISTORY_MAX = 10000
logger.info("SSE event history max set to %d", EVENT_HISTORY_MAX)

# Jobs DB for simple persistence
JOB_DB = os.path.join(ROOT_DIR, "jobs.db")


def init_job_db():
    conn = sqlite3.connect(JOB_DB)
    try:
        cur = conn.cursor()
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS jobs (
                job_id TEXT PRIMARY KEY,
                state_json TEXT,
                updated_at TEXT
            )
            """
        )
        # table to persist SSE event history so clients can resume after restarts
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS events (
                seq INTEGER PRIMARY KEY,
                payload_json TEXT NOT NULL,
                created_at TEXT
            )
            """
        )
        conn.commit()
    finally:
        conn.close()


def save_job_state(job_id: str):
    state = JOB_STORE.get(job_id)
    if state is None:
        return
    conn = sqlite3.connect(JOB_DB)
    try:
        cur = conn.cursor()
        cur.execute(
            "INSERT OR REPLACE INTO jobs (job_id, state_json, updated_at) VALUES (?, ?, datetime('now'))",
            (job_id, json.dumps(state, ensure_ascii=False))
        )
        conn.commit()
    finally:
        conn.close()


def load_jobs_from_db():
    if not os.path.exists(JOB_DB):
        return
    conn = sqlite3.connect(JOB_DB)
    try:
        cur = conn.cursor()
        cur.execute("SELECT job_id, state_json FROM jobs")
        rows = cur.fetchall()
        for job_id, state_json in rows:
            try:
                state = json.loads(state_json)
                # If a job was running when server stopped, mark as failed/recovered
                if state.get('status') == 'running':
                    state['status'] = 'failed'
                    state['message'] = 'Server restarted while job was running'
                    state['error'] = state.get('error') or 'Server restart'
                JOB_STORE[job_id] = state
            except Exception:
                continue
    finally:
        conn.close()


def persist_event_to_db(seq: int, payload: dict):
    """Persist a single SSE event (by sequence) into the events table."""
    try:
        conn = sqlite3.connect(JOB_DB)
        cur = conn.cursor()
        cur.execute(
            "INSERT OR REPLACE INTO events (seq, payload_json, created_at) VALUES (?, ?, datetime('now'))",
            (seq, json.dumps(payload, ensure_ascii=False))
        )
        conn.commit()
    except Exception:
        logger.exception("Failed to persist SSE event %s", seq)
    finally:
        try:
            conn.close()
        except Exception:
            pass


def load_events_from_db():
    """Load recent events from the DB into in-memory EVENT_HISTORY and restore EVENT_SEQ."""
    global EVENT_HISTORY, EVENT_SEQ
    if not os.path.exists(JOB_DB):
        return
    try:
        conn = sqlite3.connect(JOB_DB)
        cur = conn.cursor()
        cur.execute("SELECT seq, payload_json FROM events ORDER BY seq ASC")
        rows = cur.fetchall()
        if not rows:
            EVENT_HISTORY = []
            EVENT_SEQ = 0
            return

        # Keep only the last EVENT_HISTORY_MAX entries
        rows_to_keep = rows[-EVENT_HISTORY_MAX:]
        EVENT_HISTORY = []
        for seq, payload_json in rows_to_keep:
            try:
                payload = json.loads(payload_json)
            except Exception:
                payload = {}
            EVENT_HISTORY.append({'seq': seq, 'payload': payload})

        # Restore EVENT_SEQ to the highest seq
        EVENT_SEQ = max(r[0] for r in rows) if rows else 0
        logger.info("Loaded %d persisted SSE events, EVENT_SEQ=%d", len(EVENT_HISTORY), EVENT_SEQ)
    except Exception:
        logger.exception("Failed to load events from DB")
    finally:
        try:
            conn.close()
        except Exception:
            pass


def append_event(payload: dict):
    """Append an event to in-memory history and persist it to the DB.

    Payload can be any JSON-serializable dict. The function assigns a new
    sequence number and persists the event for resume/replay.
    """
    global EVENT_SEQ, EVENT_HISTORY
    try:
        EVENT_SEQ += 1
        seq = EVENT_SEQ
        ev = {'seq': seq, 'payload': payload}
        EVENT_HISTORY.append(ev)
        try:
            persist_event_to_db(seq, payload)
            trim_events_in_db_if_needed()
        except Exception:
            logger.exception("Failed to persist event %s", seq)
        # trim in-memory history
        if len(EVENT_HISTORY) > EVENT_HISTORY_MAX:
            EVENT_HISTORY.pop(0)
        return seq
    except Exception:
        logger.exception("append_event failed")
        return None


def trim_events_in_db_if_needed():
    """Trim oldest events in DB to keep at most EVENT_HISTORY_MAX rows."""
    try:
        conn = sqlite3.connect(JOB_DB)
        cur = conn.cursor()
        cur.execute("SELECT COUNT(*) FROM events")
        total = cur.fetchone()[0]
        if total > EVENT_HISTORY_MAX:
            to_delete = total - EVENT_HISTORY_MAX
            # Delete the oldest `to_delete` rows
            cur.execute(
                "DELETE FROM events WHERE seq IN (SELECT seq FROM events ORDER BY seq ASC LIMIT ?)",
                (to_delete,)
            )
            conn.commit()
    except Exception:
        logger.exception("Failed to trim events in DB")
    finally:
        try:
            conn.close()
        except Exception:
            pass

# Initialize jobs DB and load existing job states
init_job_db()
load_jobs_from_db()
# Load persisted SSE events so clients can resume after restarts
try:
    load_events_from_db()
except Exception:
    logger.exception("Failed to initialize persisted event history")

# Global model placeholders
video_pipe = None
current_video_model_name = None
stt_model = None

# Optional imports for model libraries (may not be installed in this environment)
try:
    from diffusers import DiffusionPipeline
except Exception:
    DiffusionPipeline = None

try:
    from faster_whisper import WhisperModel
except Exception:
    WhisperModel = None

try:
    from moviepy.editor import VideoFileClip, AudioFileClip
except Exception:
    VideoFileClip = None
    AudioFileClip = None

def unload_video_model():
    global video_pipe
    try:
        video_pipe = None
    except Exception:
        pass

def resolve_video_model_id(name: str) -> str:
    # Simple resolver: if passed a path-like name, return it; otherwise return as-is
    return name

def generate_audio(text, history_prompt=None):
    """Generate audio from text using a lightweight local TTS fallback.

    This implementation tries to use `pyttsx3` to synthesize speech to a WAV
    file and returns a numpy array of samples. It's a pragmatic fallback so the
    rest of the pipeline can be exercised locally without heavy ML models.
    """
    try:
        import pyttsx3
    except Exception:
        raise NotImplementedError("No TTS backend available. Install 'pyttsx3' to enable local TTS.")

    # Create a temporary output path
    timestamp = make_timestamp()
    out_wav = os.path.join(OUTPUT_AUDIO_DIR, f"tts-{timestamp}.wav")

    engine = pyttsx3.init()
    # Save the spoken text to a wav file
    engine.save_to_file(text, out_wav)
    engine.runAndWait()

    # Load via soundfile to return a numpy array of samples
    try:
        audio_array, sr = sf.read(out_wav)
        # Ensure sample rate matches expected SAMPLE_RATE; if not, resample
        if sr != SAMPLE_RATE:
            try:
                # Use numpy-based resampling if librosa not available (simple linear)
                import librosa
                audio_array = librosa.resample(audio_array.astype(float), orig_sr=sr, target_sr=SAMPLE_RATE)
            except Exception:
                # As a fallback, ignore and return at original sr (caller may handle)
                pass
        return audio_array
    except Exception as e:
        raise RuntimeError(f"Failed to read TTS output: {e}")

OUTPUT_COMBINED_DIR = os.path.join(OUTPUTS_DIR, "combined")
os.makedirs(OUTPUT_COMBINED_DIR, exist_ok=True)
sh.setFormatter(fmt)
if not logger.handlers:
    logger.addHandler(fh)
    logger.addHandler(sh)

logger.info("Logger initialized. Device: %s", device)


def get_stt_model(size: str = "small"):
    """Lazy-load and return the Whisper STT model (faster-whisper).

    Model is loaded onto the same `device` used for other pipelines.
    """
    global stt_model
    try:
        if 'stt_model' in globals() and stt_model is not None:
            return stt_model
    except Exception:
        pass

    # If the faster-whisper import failed at module import time, provide a clear error
    if WhisperModel is None:
        msg = (
            "faster-whisper is not available in this Python environment. "
            "Install it in the project's venv with: `pip install faster-whisper`."
        )
        logger.error("STT unavailable: %s", msg)
        raise ImportError(msg)

    try:
        logger.info("Loading STT model size=%s on device=%s", size, ("cuda" if device == "cuda" else "cpu"))
        model_device = "cuda" if device == "cuda" else "cpu"
        # WhisperModel will download weights on first use if needed
        m = WhisperModel(size, device=model_device)
        globals()['stt_model'] = m
        logger.info("STT model loaded")
        return m
    except Exception as e:
        logger.exception("Failed to load STT model: %s", e)
        raise


def list_video_models() -> List[str]:
    """
    Lists available video models from /models.
    Filters out folders that are not video models.
    A video model folder must contain a 'model_index.json' file.
    """
    if not os.path.isdir(VIDEO_MODELS_DIR):
        return []

    names = []
    for entry in sorted(os.listdir(VIDEO_MODELS_DIR)):
        path = os.path.join(VIDEO_MODELS_DIR, entry)

        # Skip non-model folders
        if entry.lower() in ["audio", "video", "__pycache__"]:
            continue

        # A valid diffusion model folder contains model_index.json
        model_index = os.path.join(path, "model_index.json")
        if os.path.isdir(path) and os.path.exists(model_index):
            names.append(entry)

    # Fallback HF models if none found
    if not names:
        names = [
            "damo-vilab/text-to-video-ms-1.7b",
            "cerspense/zeroscope_v2_576w"
        ]

    return names


def load_video_model(model_name: str):
    """
    Loads a video model, offloading any previous one first.
    """
    global video_pipe, current_video_model_name

    unload_video_model()

    model_id = resolve_video_model_id(model_name)
    print(f"[Video] Loading model: {model_id}")

    try:
        pipe = DiffusionPipeline.from_pretrained(
            model_id,
            torch_dtype=torch.float16,
            variant="fp16"
        )
        if device == "cuda":
            pipe = pipe.to("cuda")
        video_pipe = pipe
        current_video_model_name = model_name
        logger.info("[Video] Model loaded successfully: %s", model_name)
    except Exception as e:
        logger.exception("[Video] Failed to load model: %s", e)
        video_pipe = None


# -------------------------------------------------------------------
# Preset handling
# -------------------------------------------------------------------

def load_presets() -> List[Dict]:
    presets: List[Dict] = []
    if not os.path.exists(PRESETS_FILE):
        return presets
    with open(PRESETS_FILE, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split("|")
            if len(parts) != 5:
                continue
            name, vp, vn, ap, an = parts
            presets.append({
                "name": name,
                "video_prompt": vp,
                "video_negative": vn,
                "audio_prompt": ap,
                "audio_negative": an
            })
    return presets


def save_preset(name: str, vp: str, vn: str, ap: str, an: str) -> None:
    line = f"{name}|{vp}|{vn}|{ap}|{an}\n"
    with open(PRESETS_FILE, "a", encoding="utf-8") as f:
        f.write(line)


# -------------------------------------------------------------------
# Utility: timestamped filenames
# -------------------------------------------------------------------

def make_timestamp() -> str:
    return datetime.now().strftime("%m-%d-%Y-%H-%M-%S")


def dedupe_by_id(list_of_dicts, id_key='id'):
    """Remove duplicate items from a list of dicts based on id_key, preserving order.

    Returns a new list with first occurrences kept.
    """
    seen = set()
    out = []
    for item in list_of_dicts:
        if not isinstance(item, dict):
            continue
        item_id = item.get(id_key)
        if item_id is None:
            out.append(item)
            continue
        if item_id in seen:
            continue
        seen.add(item_id)
        out.append(item)
    return out


# -------------------------------------------------------------------
# FastAPI app and static mounting
# -------------------------------------------------------------------

app = FastAPI()


@app.middleware("http")
async def enforce_local_only(request: Request, call_next):
    """Reject non-loopback clients unless ALLOW_REMOTE env var is truthy.

    This protects the server from being used remotely by mistake. It allows
    the usual loopback addresses and TestClient usage.
    """
    allow_remote = os.environ.get("ALLOW_REMOTE", "0").lower() in ("1", "true", "yes")
    if allow_remote:
        return await call_next(request)

    # best-effort client host
    host = None
    try:
        client = request.client
        host = client.host if client else None
    except Exception:
        host = None

    # Allow local test client and common loopback addresses
    allowed_hosts = {"127.0.0.1", "::1", "localhost", "testclient"}
    if host is None or host in allowed_hosts or (isinstance(host, str) and host.startswith("127.")):
        return await call_next(request)

    # Deny remote access
    logger.warning("Blocked remote request from %s to %s", host, request.url.path)
    return JSONResponse({"error": "Server is local-only. Set ALLOW_REMOTE=1 to override."}, status_code=403)

# --- Routers for modular organization (keeps implementations in this file but
# registers logical groups so we can later split into modules) ---
index_router = APIRouter()
models_router = APIRouter(prefix="")
generate_router = APIRouter(prefix="")
preset_router = APIRouter(prefix="")
stt_router = APIRouter(prefix="")
events_router = APIRouter(prefix="")
def require_admin_access(request: Request):
    """Dependency that allows admin access either from loopback OR when a valid ADMIN_TOKEN is provided.

    Behavior:
    - If the request originates from loopback (localhost/127.x/::1), allow.
    - Otherwise, if environment `ADMIN_TOKEN` is set, require the header
      `X-ADMIN-TOKEN: <token>` or `Authorization: Bearer <token>`.
    - If neither condition is met, raise HTTP 403.
    """
    # allow TestClient and local loopback addresses
    try:
        client = request.client
        host = client.host if client else None
    except Exception:
        host = None

    allowed_local = {"127.0.0.1", "::1", "localhost"}
    if host is None or host in allowed_local or (isinstance(host, str) and host.startswith("127.")):
        return True

    # Not local: check token if configured
    token = os.environ.get("ADMIN_TOKEN")
    if not token:
        logger.warning("Blocked remote admin access from %s (no ADMIN_TOKEN configured)", host)
        raise HTTPException(status_code=403, detail="Admin endpoints are local-only")

    # Accept either X-ADMIN-TOKEN or Authorization: Bearer <token>
    header_token = request.headers.get("x-admin-token")
    if header_token and header_token == token:
        return True

    auth = request.headers.get("authorization") or ""
    if auth.lower().startswith("bearer "):
        bearer = auth.split(None, 1)[1].strip()
        if bearer == token:
            return True

    logger.warning("Blocked remote admin access from %s: invalid/missing token", host)
    raise HTTPException(status_code=403, detail="Admin access requires valid ADMIN_TOKEN")


admin_router = APIRouter(prefix="/admin", dependencies=[Depends(require_admin_access)])

app.mount(
    "/outputs",
    StaticFiles(directory=OUTPUTS_DIR),
    name="outputs"
)

# Serve static assets (JS/CSS)
app.mount(
    "/static",
    StaticFiles(directory=os.path.join(ROOT_DIR, "static")),
    name="static"
)


def get_persisted_events(limit: int = 100):
    """Return recent persisted events from the DB ordered by seq ascending."""
    out = []
    try:
        if not os.path.exists(JOB_DB):
            return out
        conn = sqlite3.connect(JOB_DB)
        cur = conn.cursor()
        cur.execute("SELECT seq, payload_json, created_at FROM events ORDER BY seq DESC LIMIT ?", (limit,))
        rows = cur.fetchall()
        # return in ascending order
        for seq, payload_json, created_at in reversed(rows):
            try:
                payload = json.loads(payload_json)
            except Exception:
                payload = {}
            out.append({"seq": seq, "payload": payload, "created_at": created_at})
    except Exception:
        logger.exception("Failed to read persisted events")
    finally:
        try:
            conn.close()
        except Exception:
            pass
    return out


def purge_persisted_events(keep: int = 0):
    """Purge persisted events, optionally keeping the newest `keep` events."""
    if not os.path.exists(JOB_DB):
        return 0
    deleted = 0
    try:
        conn = sqlite3.connect(JOB_DB)
        cur = conn.cursor()
        if keep <= 0:
            cur.execute("DELETE FROM events")
            deleted = cur.rowcount
        else:
            # Delete all but the newest `keep` entries
            cur.execute("SELECT COUNT(*) FROM events")
            total = cur.fetchone()[0]
            if total > keep:
                to_delete = total - keep
                cur.execute("DELETE FROM events WHERE seq IN (SELECT seq FROM events ORDER BY seq ASC LIMIT ?)", (to_delete,))
                deleted = cur.rowcount
        conn.commit()
    except Exception:
        logger.exception("Failed to purge persisted events")
    finally:
        try:
            conn.close()
        except Exception:
            pass
    return deleted

# -------------------------------------------------------------------
# HTML UI builder (dark green + gold, presets below prompts)
# -------------------------------------------------------------------

def build_index_html(video_models, current_vm, presets: List[Dict]):
    # Build a clean HTML page and include external JS for STT (served from /static)
    presets_json = json.dumps(presets, ensure_ascii=False)
    current_model_json = json.dumps(current_vm)

    html = """
<!DOCTYPE html>
<html>
<head>
  <meta charset="utf-8">
  <title>Text-to-Video + Text-to-Audio Generator</title>
    <link rel="stylesheet" href="/static/css/main.css">
</head>
<body>
  <div style="display:flex;justify-content:space-between;align-items:center">
    <div>
      <h1>Text-to-Video + Text-to-Audio Generator</h1>
      <div class="small">Local UI • Diffusers + Bark</div>
    </div>
    <div style="text-align:right">
    <div>GPU: <span id="gpuStatus"><!--GPU_STATUS--></span></div>
      <div class="small">Current video model: <span id="currentModelLabel"></span></div>
    </div>
  </div>

  <div class="section">
    <h2>Model Selection</h2>
    <form action="/set_models" method="post">
      <label for="video_model">Video Model</label>
            <select id="video_model" name="video_model">
                <!--VIDEO_OPTIONS-->
            </select>
      <button type="submit">Load Model</button>
      <div class="small">Models are discovered from the <code>models/</code> directory.</div>
    </form>
  </div>

  <div class="section">
    <h2>Generate Video + Audio</h2>
    <form id="generateForm" action="/generate" method="post">
      <h3>Video Prompt</h3>
      <textarea id="video_prompt" name="video_prompt" rows="4" placeholder="Describe the scene..."></textarea>
      <h3>Audio Prompt</h3>
      <textarea id="audio_prompt" name="audio_prompt" rows="3" placeholder="What should the narrator say?"></textarea>

      <div style="margin-top:8px">
        <button type="submit">Generate</button>
      </div>
    </form>
  </div>

  <div class="section">
    <h2>Voice Input (Local STT)</h2>
    <div style="display:flex;gap:8px;align-items:center">
      <button id="startMicBtn" type="button" class="btn-inline" onclick="startRecording()">Start Mic</button>
      <button id="stopSendMicBtn" type="button" class="btn-inline" onclick="stopAndSend()" disabled>Stop & Send</button>
      <label class="small" style="margin-left:8px">STT Model:</label>
      <select id="sttModelSize" style="width:160px">
        <option value="small">small</option>
        <option value="medium">medium</option>
        <option value="large">large</option>
      </select>
      <div class="small" style="margin-left:12px">Uses local faster-whisper model on server</div>
    </div>
  </div>

  <div class="section">
    <h2>Presets</h2>
    <label for="preset_name">Preset Name</label>
    <input id="preset_name" type="text" placeholder="My cinematic shot...">
    <div style="margin-top:8px">
      <button id="savePresetBtn" class="btn-inline" type="button">Save Current Prompt as Preset</button>
    </div>
    <div id="presetsList" class="presets-container" style="margin-top:8px"></div>
  </div>

    <div class="section">
        <h2>Jobs</h2>
        <div id="jobsContainer" class="jobs-container">
            <div class="small">No jobs yet.</div>
        </div>
    </div>

        <script>const PRESETS = <!--PRESETS_JSON-->; const currentModelName = <!--CURRENT_MODEL_JSON-->;</script>
    <script src="/static/js/stt.js"></script>
    <script src="/static/js/main.js"></script>
</body>
</html>
"""

    # Safely inject JSON and dynamic bits without making the whole string an f-string
    html = html.replace("<!--PRESETS_JSON-->", presets_json)
    html = html.replace("<!--CURRENT_MODEL_JSON-->", current_model_json)
    html = html.replace("<!--GPU_STATUS-->", ('CUDA' if device == 'cuda' else 'CPU'))
    video_options = ''.join([f'<option value="{m}"{" selected" if m==current_vm else ""}>{m}</option>' for m in video_models])
    html = html.replace("<!--VIDEO_OPTIONS-->", video_options)

    return html


# -------------------------------------------------------------------
# Homepage
# -------------------------------------------------------------------

@app.get("/")
async def index(request: Request):
    global current_video_model_name

    # Discover models from ./models/
    video_models = list_video_models()
    if not video_models:
        video_models = [
            "damo-vilab/text-to-video-ms-1.7b",
            "cerspense/zeroscope_v2_576w"
        ]

    # Ensure current model is valid
    if current_video_model_name not in video_models:
        current_video_model_name = video_models[0]

    # Load full presets
    presets = load_presets()

    # Build UI
    html = build_index_html(video_models, current_video_model_name, presets)
    return HTMLResponse(html)

# Register the same function on the index router for modular access
index_router.add_api_route("/", index, methods=["GET"])

# -------------------------------------------------------------------
# Model switching endpoint (reload immediately)
# -------------------------------------------------------------------

@models_router.post("/set_models")
async def set_models(video_model: str = Form(...)):
    global current_video_model_name

    try:
        load_video_model(video_model)
        return RedirectResponse("/", status_code=303)
    except Exception as e:
        logger.exception("Error in set_models: %s", e)
        return HTMLResponse(
            f"""
            <html>
            <body>
                <p>Error loading model: {str(e)}</p>
                <a href="/">Return</a>
            </body>
            </html>
            """
        )


# -------------------------------------------------------------------
# Video generation
# -------------------------------------------------------------------

def generate_video_from_text(prompt: str, negative: str, seconds: int, fps: int) -> str:
    if video_pipe is None:
        raise RuntimeError("Video model not loaded")

    num_frames = seconds * fps
    timestamp = make_timestamp()
    out_path = os.path.join(OUTPUT_VIDEO_DIR, f"video-{timestamp}.mp4")

    logger.info("[Video] Generating %d frames at %d FPS", num_frames, fps)

    with torch.autocast(device_type="cuda", enabled=(device == "cuda")):
        result = video_pipe(
            prompt=prompt,
            negative_prompt=negative,
            num_frames=num_frames
        )
        frames = result.frames

    clip = ImageSequenceClip(frames, fps=fps)
    clip.write_videofile(out_path, codec="libx264", audio=False)

    return out_path


# -------------------------------------------------------------------
# Audio generation (Bark)
# -------------------------------------------------------------------

def generate_audio_from_text(prompt: str, voice_preset: str, target_duration: float) -> str:
    timestamp = make_timestamp()
    out_path = os.path.join(OUTPUT_AUDIO_DIR, f"audio-{timestamp}.wav")

    logger.info("[Audio] Generating Bark audio with preset %s", voice_preset)

    audio_array = generate_audio(
        text=prompt,
        history_prompt=voice_preset
    )

    current_duration = audio_array.shape[0] / SAMPLE_RATE

    if current_duration > target_duration:
        max_samples = int(target_duration * SAMPLE_RATE)
        audio_array = audio_array[:max_samples]
    else:
        pad_samples = int((target_duration - current_duration) * SAMPLE_RATE)
        if pad_samples > 0:
            silence = np.zeros(pad_samples, dtype=audio_array.dtype)
            audio_array = np.concatenate([audio_array, silence])

    sf.write(out_path, audio_array, SAMPLE_RATE)
    return out_path


# -------------------------------------------------------------------
# Mux audio + video
# -------------------------------------------------------------------

def mux_audio_video(video_path: str, audio_path: str) -> str:
    timestamp = make_timestamp()
    out_path = os.path.join(OUTPUT_COMBINED_DIR, f"combined-{timestamp}.mp4")

    logger.info("[Mux] Combining audio + video")

    video_clip = VideoFileClip(video_path)
    audio_clip = AudioFileClip(audio_path)

    audio_clip = audio_clip.set_duration(video_clip.duration)
    final_clip = video_clip.set_audio(audio_clip)

    final_clip.write_videofile(out_path, codec="libx264", audio_codec="aac")

    video_clip.close()
    audio_clip.close()
    final_clip.close()

    return out_path


# -------------------------------------------------------------------
# Generate endpoint
# -------------------------------------------------------------------

@generate_router.post("/generate")
async def generate(
    video_prompt: str = Form(...),
    video_negative: str = Form(""),
    audio_prompt: str = Form(...),
    audio_negative: str = Form(""),
    video_seconds: int = Form(4),
    fps: int = Form(8),
    voice_preset: str = Form("v2/en_speaker_6")
):
    """Starts a background generation job and returns a progress page that
    connects to an SSE endpoint to display real-time progress.
    """
    job_id = str(uuid.uuid4())
    JOB_STORE[job_id] = {
        "status": "queued",
        "progress": 0,
        "message": "Queued",
        "result": None,
        "error": None,
        "cancel_requested": False
    }
    # persist initial job state
    try:
        save_job_state(job_id)
    except Exception:
        logger.debug("Could not persist initial job state for %s", job_id)

    params = {
        "video_prompt": video_prompt,
        "video_negative": video_negative,
        "audio_prompt": audio_prompt,
        "audio_negative": audio_negative,
        "video_seconds": video_seconds,
        "fps": fps,
        "voice_preset": voice_preset
    }

    # Launch background thread to do the heavy work
    thread = threading.Thread(target=_run_generation_job, args=(job_id, params), daemon=True)
    thread.start()

    # Return a small progress UI that subscribes to SSE
    progress_html = f"""
    <html>
    <body>
        <h2>Generation In Progress</h2>
        <div id="status">Queued</div>
        <div style="margin-top:8px; width:100%; background:#222; height:18px; border-radius:6px;">
            <div id="bar" style="width:0%; height:100%; background:#1db954; border-radius:6px;"></div>
        </div>
        <div style="margin-top:8px;" id="links"></div>
        <script>
            const evt = new EventSource('/events/{job_id}');
            evt.onmessage = function(e) {{
                try {{
                    const data = JSON.parse(e.data);
                    document.getElementById('status').textContent = data.message || data.status;
                    const pct = data.progress || 0;
                    document.getElementById('bar').style.width = pct + '%';
                    if (data.status === 'completed') {{
                        const links = data.result || {{}};
                        const linksDiv = document.getElementById('links');
                        linksDiv.innerHTML = `
                            <p><a href="${{links.video}}" target="_blank">Raw Video</a></p>
                            <p><a href="${{links.audio}}" target="_blank">Raw Audio</a></p>
                            <p><a href="${{links.combined}}" target="_blank">Final Combined Video</a></p>
                            <br><a href="/">Back</a>
                        `;
                        evt.close();
                    }} else if (data.status === 'failed') {{
                        const linksDiv = document.getElementById('links');
                        linksDiv.innerHTML = `<p style='color:#ff6666;'>Error: ${{data.error}}</p><a href='/'>Back</a>`;
                        evt.close();
                    }}
                }} catch(err) {{ console.error(err); }}
            }};
        </script>
    </body>
    </html>
    """
    return HTMLResponse(progress_html)


@generate_router.post('/cancel_job')
async def cancel_job_endpoint(job_id: str = Form(...)):
    """Request cancellation for a running/queued job."""
    state = JOB_STORE.get(job_id)
    if state is None:
        return JSONResponse({"ok": False, "error": "Job not found"}, status_code=404)
    if state.get('status') in ('completed', 'failed', 'cancelled'):
        return JSONResponse({"ok": False, "error": "Job already finished"}, status_code=400)
    state['cancel_requested'] = True
    state['message'] = 'Cancellation requested'
    try:
        save_job_state(job_id)
    except Exception:
        logger.debug("Failed to persist cancel request for %s", job_id)
    return JSONResponse({"ok": True})


def _run_generation_job(job_id: str, params: Dict):
    logger.info("Job %s started", job_id)
    JOB_STORE[job_id]['status'] = 'running'
    JOB_STORE[job_id]['message'] = 'Starting generation'
    try:
        save_job_state(job_id)
    except Exception:
        logger.debug("Failed to persist job start for %s", job_id)
    try:
        JOB_STORE[job_id]['progress'] = 5
        try:
            save_job_state(job_id)
        except Exception:
            pass

        # Video generation
        JOB_STORE[job_id]['message'] = 'Generating video frames'
        try:
            save_job_state(job_id)
        except Exception:
            pass
        video_path = generate_video_from_text(
            prompt=params['video_prompt'],
            negative=params['video_negative'],
            seconds=int(params['video_seconds']),
            fps=int(params['fps'])
        )
        # honor cancellation request after video generation
        if JOB_STORE[job_id].get('cancel_requested'):
            JOB_STORE[job_id]['status'] = 'cancelled'
            JOB_STORE[job_id]['message'] = 'Cancelled by user'
            try:
                save_job_state(job_id)
            except Exception:
                pass
            logger.info("Job %s cancelled after video generation", job_id)
            return
        JOB_STORE[job_id]['progress'] = 50
        try:
            save_job_state(job_id)
        except Exception:
            pass

        # Determine duration
        temp_clip = VideoFileClip(video_path)
        vid_duration = temp_clip.duration
        temp_clip.close()

        JOB_STORE[job_id]['message'] = 'Generating audio'
        try:
            save_job_state(job_id)
        except Exception:
            pass
        audio_path = generate_audio_from_text(
            prompt=params['audio_prompt'],
            voice_preset=params['voice_preset'],
            target_duration=vid_duration
        )
        # honor cancellation request after audio generation
        if JOB_STORE[job_id].get('cancel_requested'):
            JOB_STORE[job_id]['status'] = 'cancelled'
            JOB_STORE[job_id]['message'] = 'Cancelled by user'
            try:
                save_job_state(job_id)
            except Exception:
                pass
            logger.info("Job %s cancelled after audio generation", job_id)
            return
        JOB_STORE[job_id]['progress'] = 80
        try:
            save_job_state(job_id)
        except Exception:
            pass

        JOB_STORE[job_id]['message'] = 'Muxing audio and video'
        try:
            save_job_state(job_id)
        except Exception:
            pass
        combined_path = mux_audio_video(video_path, audio_path)

        rel_video = f"/outputs/video/{os.path.basename(video_path)}"
        rel_audio = f"/outputs/audio/{os.path.basename(audio_path)}"
        rel_combined = f"/outputs/combined/{os.path.basename(combined_path)}"

        JOB_STORE[job_id]['status'] = 'completed'
        JOB_STORE[job_id]['progress'] = 100
        JOB_STORE[job_id]['message'] = 'Completed'
        JOB_STORE[job_id]['result'] = {
            'video': rel_video,
            'audio': rel_audio,
            'combined': rel_combined
        }
        try:
            save_job_state(job_id)
        except Exception:
            pass
        logger.info("Job %s completed", job_id)

    except Exception as e:
        logger.exception("Job %s failed: %s", job_id, e)
        JOB_STORE[job_id]['status'] = 'failed'
        JOB_STORE[job_id]['error'] = str(e)
        JOB_STORE[job_id]['message'] = 'Failed: ' + str(e)



# -------------------------------------------------------------------
# Load preset endpoint (JSON for JS)
# -------------------------------------------------------------------

@preset_router.post("/load_preset")
async def load_preset_endpoint(preset_name: str = Form(...)):
    presets = load_presets()
    match = None

    for p in presets:
        if p["name"] == preset_name:
            match = p
            break

    if match is None:
        return JSONResponse({"ok": False, "error": "Preset not found"}, status_code=404)

    return JSONResponse({"ok": True, "preset": match})


# -------------------------------------------------------------------
# Save preset endpoint (JSON for JS)
# -------------------------------------------------------------------

@preset_router.post("/save_preset")
async def save_preset_endpoint(
    preset_name: str = Form(...),
    video_prompt: str = Form(""),
    video_negative: str = Form(""),
    audio_prompt: str = Form(""),
    audio_negative: str = Form("")
):
    if not preset_name.strip():
        return JSONResponse(
            {"ok": False, "error": "Preset name cannot be empty."},
            status_code=400
        )

    save_preset(
        preset_name.strip(),
        video_prompt,
        video_negative,
        audio_prompt,
        audio_negative
    )

    return JSONResponse({"ok": True})


# ------------------
# Admin endpoints for persisted SSE events
# ------------------


@admin_router.get('/events')
async def admin_list_events(limit: int = 200):
    """Return recent persisted SSE events from the DB for debugging/inspection."""
    limit = min(max(1, int(limit)), 10000)
    events = get_persisted_events(limit=limit)
    return JSONResponse({"ok": True, "count": len(events), "events": events})


@admin_router.post('/events/purge')
async def admin_purge_events(keep: int = Form(0)):
    """Purge persisted events. If `keep` > 0, keep the newest `keep` events."""
    try:
        keep = int(keep)
    except Exception:
        keep = 0
    deleted = purge_persisted_events(keep=keep)
    # also trim in-memory history to match
    if keep <= 0:
        EVENT_HISTORY.clear()
    else:
        # keep newest `keep` in-memory
        if len(EVENT_HISTORY) > keep:
            EVENT_HISTORY = EVENT_HISTORY[-keep:]
    return JSONResponse({"ok": True, "deleted": deleted})


@admin_router.get('/events/info')
async def admin_events_info():
    """Return simple info about the event history and sequence."""
    return JSONResponse({
        "ok": True,
        "event_seq": EVENT_SEQ,
        "in_memory_history": len(EVENT_HISTORY),
        "event_history_max": EVENT_HISTORY_MAX
    })


# ------------------
# Model checklist + fetch endpoints
# ------------------


@admin_router.get('/models/list')
async def admin_models_list():
    """Return candidate video models to download or prepare locally."""
    try:
        models = list_video_models()
    except Exception:
        models = []
    return JSONResponse({"ok": True, "models": models})


@models_router.get('/models/list')
async def public_models_list():
    """Public endpoint for the main UI to fetch current model list.

    This allows the web UI to refresh model options dynamically when new
    local models are downloaded.
    """
    try:
        models = list_video_models()
    except Exception:
        models = []
    return JSONResponse({"ok": True, "models": models})


def _safe_model_dir_name(model_id: str) -> str:
    # convert HF repo id or folder-like name into a safe folder name
    return model_id.replace('/', '__').replace(':', '__')


def download_model_from_hf(model_id: str, dest_root: str) -> str:
    """Attempt to download a model from Hugging Face Hub into dest_root/<safe_name>.

    Returns path on success or raises an exception.
    """
    try:
        from huggingface_hub import snapshot_download
    except Exception:
        raise RuntimeError("Please install 'huggingface_hub' to enable model downloads: pip install huggingface-hub")

    safe_name = _safe_model_dir_name(model_id)
    dest = os.path.join(dest_root, safe_name)
    os.makedirs(dest, exist_ok=True)

    # snapshot_download supports local_dir in newer versions; fall back to cache_dir
    try:
        snapshot_download(repo_id=model_id, local_dir=dest)
    except TypeError:
        # older signature
        snapshot_download(repo_id=model_id, cache_dir=dest)

    return dest


@admin_router.post('/models/fetch')
async def admin_models_fetch(model_id: str = Form(...)):
    """Trigger a background download of a model from Hugging Face Hub into `models/`.

    This runs in a background thread; the endpoint returns immediately with a message.
    """
    # validate input
    if not model_id or not model_id.strip():
        return JSONResponse({"ok": False, "error": "model_id required"}, status_code=400)

    model_id = model_id.strip()

    # Create a lightweight job entry so clients can track progress via /jobs or SSE
    job_id = f"fetch-{uuid.uuid4().hex}"
    JOB_STORE[job_id] = {
        "status": "queued",
        "progress": 0,
        "message": f"Queued download for {model_id}",
        "result": None,
        "error": None,
        "cancel_requested": False
    }
    try:
        save_job_state(job_id)
    except Exception:
        logger.debug("Could not persist fetch job %s", job_id)

    def _task_fetch(jid, mid):
        try:
            JOB_STORE[jid]['status'] = 'running'
            JOB_STORE[jid]['progress'] = 1
            JOB_STORE[jid]['message'] = f"Downloading {mid}"
            try:
                save_job_state(jid)
            except Exception:
                pass
            append_event({'type': 'model_download', 'model_id': mid, 'status': 'started', 'job_id': jid})

            # perform download (may raise)
            dest = download_model_from_hf(mid, VIDEO_MODELS_DIR)

            JOB_STORE[jid]['progress'] = 100
            JOB_STORE[jid]['status'] = 'completed'
            JOB_STORE[jid]['message'] = f"Downloaded to {dest}"
            JOB_STORE[jid]['result'] = {'path': dest}
            try:
                save_job_state(jid)
            except Exception:
                pass

            append_event({'type': 'model_download', 'model_id': mid, 'status': 'completed', 'job_id': jid, 'dest': dest})
            # Also notify models changed so UI can refresh
            append_event({'type': 'models_changed'})
        except Exception as e:
            logger.exception("Model fetch failed: %s", e)
            JOB_STORE[jid]['status'] = 'failed'
            JOB_STORE[jid]['error'] = str(e)
            JOB_STORE[jid]['message'] = 'Download failed'
            try:
                save_job_state(jid)
            except Exception:
                pass
            append_event({'type': 'model_download', 'model_id': mid, 'status': 'failed', 'job_id': jid, 'error': str(e)})

    threading.Thread(target=_task_fetch, args=(job_id, model_id), daemon=True).start()

    return JSONResponse({"ok": True, "message": f"Download job started for {model_id}", "job_id": job_id})


# Jobs listing endpoint for frontend
@generate_router.get('/jobs')
async def list_jobs():
    # Return jobs as a list with job_id included
    out = []
    for jid, state in JOB_STORE.items():
        s = dict(state)
        s['job_id'] = jid
        out.append(s)
    # sort by progress/status for nicer display (queued->running->completed)
    def rank(st):
        order = {'queued': 0, 'running': 1, 'cancelled': 2, 'failed': 3, 'completed': 4}
        return (order.get(st.get('status'), 99), -int(st.get('progress', 0)))
    out.sort(key=rank)
    return JSONResponse(out)


# -------------------------------------------------------------------
# Server-Sent Events endpoint for job progress
# -------------------------------------------------------------------


@stt_router.post('/stt')
async def stt_endpoint(file: UploadFile = File(...), model_size: str = Form("small")):
    """Accepts an uploaded audio file (webm/wav/ogg) and returns a transcription
    using faster-whisper. The model is lazy-loaded on first request.
    """
    temp_name = f"stt_{uuid.uuid4().hex}"
    # Preserve extension if provided
    filename = getattr(file, 'filename', '') or f"{temp_name}.wav"
    _, ext = os.path.splitext(filename)
    if not ext:
        ext = '.wav'
    temp_path = os.path.join(OUTPUTS_DIR, f"{temp_name}{ext}")

    # Quick availability check to give a helpful error to clients
    if WhisperModel is None:
        return JSONResponse({
            "error": "STT backend (faster-whisper) is not installed in the server environment. Install with `pip install faster-whisper` and restart the server."},
            status_code=501)

    try:
        content = await file.read()
        with open(temp_path, 'wb') as f:
            f.write(content)

        model = get_stt_model(model_size)
        # faster-whisper returns segments generator and info; use it to assemble text
        segments, info = model.transcribe(temp_path, beam_size=5)
        text = " ".join([seg.text for seg in segments])

        # If the client also sent JSON segments (e.g., multiple transcribed chunks),
        # attempt to dedupe them. Clients may include a form field 'segments_json'.
        # This is optional and defensive: we won't require it.
        try:
            # attempt to read an optional form part 'segments_json'
            # (some clients may send it as a second form field)
            # Note: FastAPI does not parse extra form fields automatically here,
            # so this block is best-effort and will usually be skipped.
            pass
        except Exception:
            pass

        return JSONResponse({"text": text})

    except Exception as e:
        logger.exception("STT endpoint failed: %s", e)
        return JSONResponse({"error": str(e)}, status_code=500)

    finally:
        try:
            if os.path.exists(temp_path):
                os.remove(temp_path)
        except Exception:
            pass

@events_router.get('/events/{job_id}')
async def events(request: Request, job_id: str):
    async def event_generator():
        while True:
            if await request.is_disconnected():
                break
            state = JOB_STORE.get(job_id)
            if state is None:
                yield f"data: {json.dumps({'status':'unknown','message':'Job not found'})}\n\n"
                break
            # Send current state as JSON
            payload = {
                'status': state.get('status'),
                'progress': state.get('progress', 0),
                'message': state.get('message'),
                'result': state.get('result'),
                'error': state.get('error')
            }
            yield f"data: {json.dumps(payload)}\n\n"
            if state.get('status') in ('completed', 'failed'):
                break
            await asyncio.sleep(1)

    return StreamingResponse(event_generator(), media_type='text/event-stream')


@events_router.get('/events/all')
async def events_all(request: Request):
    """Stream the full JOB_STORE as JSON snapshots for live UI updates."""
    async def event_generator_all():
        global EVENT_SEQ, EVENT_HISTORY
        prev = {}
        first = True
        # Check for Last-Event-ID header to attempt resume
        try:
            last_id_hdr = request.headers.get('last-event-id') or request.headers.get('last_event_id')
            last_id = int(last_id_hdr) if last_id_hdr is not None else None
        except Exception:
            last_id = None

        # If client provided a Last-Event-ID, attempt to replay history
        if last_id is not None and EVENT_HISTORY:
            # find all events with seq > last_id
            to_replay = [e for e in EVENT_HISTORY if e['seq'] > last_id]
            if to_replay:
                for ev in to_replay:
                    try:
                        seq = ev['seq']
                        pdata = ev['payload']
                        yield f"id: {seq}\n"
                        yield f"data: {json.dumps(pdata, ensure_ascii=False)}\n\n"
                    except Exception:
                        continue
                # After replay, set first=False so we continue streaming deltas
                first = False

        while True:
            if await request.is_disconnected():
                break
            try:
                # current snapshot
                curr = {}
                for jid, state in JOB_STORE.items():
                    # Keep only the fields relevant for UI diffs
                    s = {
                        'status': state.get('status'),
                        'progress': int(state.get('progress', 0) or 0),
                        'message': state.get('message'),
                        'result': state.get('result')
                    }
                    curr[jid] = s

                if first:
                    # send full snapshot on first connect
                    out = []
                    for jid, s in curr.items():
                        item = dict(s)
                        item['job_id'] = jid
                        out.append(item)
                    payload = {'type': 'full', 'jobs': out}
                    # assign sequence
                    EVENT_SEQ += 1
                    seq = EVENT_SEQ
                    ev = {'seq': seq, 'payload': payload}
                    EVENT_HISTORY.append(ev)
                    # persist and trim in DB as well
                    try:
                        persist_event_to_db(seq, payload)
                        trim_events_in_db_if_needed()
                    except Exception:
                        logger.exception("Failed to persist/trim event %s", seq)
                    # trim in-memory history
                    if len(EVENT_HISTORY) > EVENT_HISTORY_MAX:
                        EVENT_HISTORY.pop(0)
                    prev = curr
                    first = False
                    yield f"id: {seq}\n"
                    yield f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"
                else:
                    # compute deltas: added/updated and removed
                    added_or_updated = []
                    removed = []

                    # detect added or changed
                    for jid, s in curr.items():
                        ps = prev.get(jid)
                        if ps is None or ps != s:
                            item = dict(s)
                            item['job_id'] = jid
                            added_or_updated.append(item)

                    # detect removed
                    for jid in list(prev.keys()):
                        if jid not in curr:
                            removed.append(jid)

                    if added_or_updated or removed:
                        payload = {'type': 'delta', 'added_or_updated': added_or_updated, 'removed': removed}
                        # assign sequence
                        EVENT_SEQ += 1
                        seq = EVENT_SEQ
                        ev = {'seq': seq, 'payload': payload}
                        EVENT_HISTORY.append(ev)
                        # persist event and trim persisted history
                        try:
                            persist_event_to_db(seq, payload)
                            trim_events_in_db_if_needed()
                        except Exception:
                            logger.exception("Failed to persist/trim event %s", seq)
                        if len(EVENT_HISTORY) > EVENT_HISTORY_MAX:
                            EVENT_HISTORY.pop(0)
                        prev = curr
                        yield f"id: {seq}\n"
                        yield f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"
                    else:
                        # heartbeat comment to keep connection alive
                        yield ": heartbeat\n\n"

            except Exception:
                yield f"data: {json.dumps({'error':'failed to serialize jobs'})}\n\n"
            await asyncio.sleep(1)

    return StreamingResponse(event_generator_all(), media_type='text/event-stream')


# Include routers into the main app
app.include_router(index_router)
app.include_router(models_router)
app.include_router(generate_router)
app.include_router(preset_router)
app.include_router(stt_router)
app.include_router(events_router)
app.include_router(admin_router)


@admin_router.get('/')
async def admin_index():
    # Redirect to the static admin HTML page
    return RedirectResponse('/static/admin.html')


# Global exception handlers
@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException):
    logger.warning("HTTPException: %s %s", exc.status_code, exc.detail)
    return JSONResponse({"error": exc.detail}, status_code=exc.status_code)


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    logger.exception("Unhandled exception: %s", exc)
    return JSONResponse({"error": "Internal server error", "detail": str(exc)}, status_code=500)


# -------------------------------------------------------------------
# Run server
# -------------------------------------------------------------------

if __name__ == "__main__":
    import uvicorn

    def open_browser():
        # Give Uvicorn time to start
        time.sleep(2)
        url = "http://localhost:7860"

        try:
            # Windows Chrome path
            chrome_path = "C:/Program Files/Google/Chrome/Application/chrome.exe"

            # Register Chrome as a browser option
            webbrowser.register(
                'chrome',
                None,
                webbrowser.BackgroundBrowser(chrome_path)
            )

            # Try opening Chrome specifically
            webbrowser.get('chrome').open(url)
            print("[Browser] Chrome opened successfully.")

        except Exception as e:
            print(f"[Browser] Chrome not found or failed ({e}). Falling back to default browser.")
            webbrowser.open(url)

    # Launch browser in background thread
    threading.Thread(target=open_browser).start()

    print("[Server] Starting Text-to-Video + Text-to-Audio Generator...")
    uvicorn.run("3main:app", host="127.0.0.1", port=7860, reload=True)
