# -------------------------------------------------------------------
# Text-to-Video + Text-to-Audio Generation Server (UI + API)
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

import torch
from fastapi import FastAPI, Form, Request
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles

from diffusers import DiffusionPipeline
from moviepy.editor import ImageSequenceClip, AudioFileClip, VideoFileClip

from bark import SAMPLE_RATE, generate_audio
import soundfile as sf
import numpy as np

# -------------------------------------------------------------------
# Paths, config, and basic setup
# -------------------------------------------------------------------

current_video_model_name = None
video_pipe = None  # global video pipeline

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(ROOT_DIR, "models")          # <-- your models/ root
VIDEO_MODELS_DIR = MODELS_DIR                          # use models/ directly
AUDIO_MODELS_DIR = os.path.join(MODELS_DIR, "audio")

OUTPUTS_DIR = os.path.join(ROOT_DIR, "outputs")
OUTPUT_AUDIO_DIR = os.path.join(OUTPUTS_DIR, "audio")
OUTPUT_VIDEO_DIR = os.path.join(OUTPUTS_DIR, "video")
OUTPUT_COMBINED_DIR = os.path.join(OUTPUTS_DIR, "combined")

PRESETS_FILE = os.path.join(ROOT_DIR, "prompts.txt")
CONFIG_FILE = os.path.join(ROOT_DIR, "config.json")

os.makedirs(VIDEO_MODELS_DIR, exist_ok=True)
os.makedirs(AUDIO_MODELS_DIR, exist_ok=True)
os.makedirs(OUTPUT_AUDIO_DIR, exist_ok=True)
os.makedirs(OUTPUT_VIDEO_DIR, exist_ok=True)
os.makedirs(OUTPUT_COMBINED_DIR, exist_ok=True)

if not os.path.exists(PRESETS_FILE):
    with open(PRESETS_FILE, "w", encoding="utf-8") as f:
        f.write("")

device = "cuda" if torch.cuda.is_available() else "cpu"

# -------------------------------------------------------------------
# Config handling
# -------------------------------------------------------------------

def load_config() -> Dict:
    if not os.path.exists(CONFIG_FILE):
        return {
            "last_video_model": None,
            "voice_preset": "v2/en_speaker_6"
        }
    try:
        with open(CONFIG_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {
            "last_video_model": None,
            "voice_preset": "v2/en_speaker_6"
        }


def save_config(cfg: Dict) -> None:
    with open(CONFIG_FILE, "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=4)


config = load_config()

# -------------------------------------------------------------------
# Model listing and loading
# -------------------------------------------------------------------

def resolve_video_model_id(name: str) -> str:
    """
    Resolves a model folder name or HuggingFace ID into a usable model_id.
    Local folders take priority. HF IDs are passed through unchanged.
    """
    local_path = os.path.join(VIDEO_MODELS_DIR, name)
    if os.path.isdir(local_path):
        return local_path

    # Allow direct HF model IDs
    return name


def unload_video_model():
    """
    Safely offload the current model to CPU and free this process's GPU memory.
    This does NOT reset the GPU or affect other processes (Chrome, games, etc.).
    """
    global video_pipe
    try:
        if video_pipe is not None:
            print("[Video] Unloading previous model...")
            try:
                video_pipe.to("cpu")
            except Exception as e:
                print(f"[Video] Error moving model to CPU: {e}")
            del video_pipe
            video_pipe = None
    except Exception as e:
        print(f"[Video] Error unloading model: {e}")

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print("[Video] Previous model unloaded.")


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
        print("[Video] Model loaded successfully.")
    except Exception as e:
        print(f"[Video] Failed to load model: {e}")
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


# -------------------------------------------------------------------
# FastAPI app and static mounting
# -------------------------------------------------------------------

app = FastAPI()

app.mount(
    "/outputs",
    StaticFiles(directory=OUTPUTS_DIR),
    name="outputs"
)

# -------------------------------------------------------------------
# HTML UI builder (dark green + gold, presets below prompts)
# -------------------------------------------------------------------

def build_index_html(video_models, current_vm, presets: List[Dict]):
    # NOTE: normal triple-quoted string, not f-string.
    html = """
<!DOCTYPE html>
<html>
<head>
<meta charset="UTF-8">
<title>Text-to-Video + Text-to-Audio Generator</title>

<style>
    :root {
        --bg: #050b09;
        --panel: #0f1f18;
        --panel-alt: #12251d;
        --text: #e0e0e0;
        --muted: #a0a0a0;
        --accent: #1db954;        /* dark green primary */
        --accent-hover: #25d366;
        --accent-press: #158f3f;
        --accent-gold: #f0c674;   /* gold secondary */
        --border: #264334;
        --danger: #ff5555;
    }

    * {
        box-sizing: border-box;
    }

    body {
        background-color: var(--bg);
        color: var(--text);
        font-family: "Segoe UI", Arial, sans-serif;
        margin: 16px;
    }

    h1, h2, h3 {
        color: var(--accent-gold);
        margin-bottom: 8px;
    }

    h1 {
        font-size: 26px;
        margin-bottom: 16px;
    }

    h2 {
        font-size: 20px;
        border-bottom: 1px solid var(--border);
        padding-bottom: 4px;
        margin-bottom: 12px;
    }

    h3 {
        font-size: 16px;
        margin-top: 12px;
        margin-bottom: 4px;
    }

    textarea, input, select {
        width: 100%;
        background-color: var(--panel-alt);
        color: var(--text);
        border: 1px solid var(--border);
        border-radius: 6px;
        padding: 6px;
        font-size: 14px;
    }

    textarea:focus, input:focus, select:focus {
        outline: 1px solid var(--accent);
        border-color: var(--accent);
    }

    label {
        font-size: 13px;
        color: var(--muted);
        display: block;
        margin-top: 8px;
        margin-bottom: 2px;
    }

    button {
        background-color: var(--accent);
        color: #000;
        border: none;
        border-radius: 6px;
        padding: 8px 14px;
        font-size: 14px;
        cursor: pointer;
        margin-top: 8px;
    }

    button:hover {
        background-color: var(--accent-hover);
    }

    button:active {
        background-color: var(--accent-press);
    }

    button.secondary {
        background-color: transparent;
        color: var(--accent-gold);
        border: 1px solid var(--accent-gold);
    }

    button.secondary:hover {
        background-color: rgba(240, 198, 116, 0.1);
    }

    button.danger {
        background-color: var(--danger);
        color: #fff;
    }

    .section {
        background-color: var(--panel);
        border: 1px solid var(--border);
        padding: 16px;
        margin-bottom: 16px;
        border-radius: 10px;
    }

    .row {
        display: flex;
        gap: 16px;
    }

    .col {
        flex: 1;
    }

    a {
        color: var(--accent-gold);
    }

    a:hover {
        color: var(--accent-hover);
    }

    .small {
        font-size: 12px;
        color: var(--muted);
    }

    .presets-container {
        max-height: 220px;
        overflow-y: auto;
        border: 1px solid var(--border);
        border-radius: 8px;
        padding: 8px;
        background-color: var(--panel-alt);
    }

    .preset-item {
        display: flex;
        align-items: center;
        justify-content: space-between;
        padding: 4px 0;
        border-bottom: 1px solid #1b3025;
        font-size: 13px;
    }

    .preset-item:last-child {
        border-bottom: none;
    }

    .preset-name {
        color: var(--accent-gold);
        font-weight: 500;
        margin-right: 8px;
        overflow: hidden;
        text-overflow: ellipsis;
        white-space: nowrap;
    }

    .preset-buttons {
        display: flex;
        gap: 6px;
        flex-shrink: 0;
    }

    .preset-buttons button {
        padding: 4px 8px;
        font-size: 12px;
        margin-top: 0;
    }

    .top-bar {
        display: flex;
        justify-content: space-between;
        align-items: baseline;
        gap: 12px;
        flex-wrap: wrap;
    }

    .top-bar-right {
        font-size: 12px;
        color: var(--muted);
        text-align: right;
    }

    .inline {
        display: inline-block;
    }

    .spacer {
        height: 8px;
    }
</style>

</head>
<body>

<div class="top-bar">
    <div>
        <h1>Text-to-Video + Text-to-Audio Generator</h1>
        <div class="small">Local UI • Dark Green + Gold • Diffusers + Bark</div>
    </div>
    <div class="top-bar-right">
        <div>GPU: <span id="gpuStatus">""" + ("CUDA" if device == "cuda" else "CPU") + """</span></div>
        <div class="small">Current video model: <span id="currentModelLabel"></span></div>
    </div>
</div>

<div class="section">
    <h2>Model Selection</h2>
    <form action="/set_models" method="post">
        <label for="video_model">Video Model</label>
        <select name="video_model" id="video_model">
"""

    # Insert model list safely
    for m in video_models:
        selected = "selected" if m == current_vm else ""
        html += f'<option value="{m}" {selected}>{m}</option>'

    html += """
        </select>
        <button type="submit">Load Model</button>
        <div class="small">Models are discovered from the <code>models/</code> directory. A valid model folder must contain <code>model_index.json</code>.</div>
    </form>
</div>

<div class="section">
    <h2>Generate Video + Audio</h2>

    <form id="generateForm" action="/generate" method="post">

        <h3>Video Prompt</h3>
        <textarea id="video_prompt" name="video_prompt" rows="4" placeholder="Describe the scene you want to see..."></textarea>

        <h3>Video Negative Prompt</h3>
        <textarea id="video_negative" name="video_negative" rows="3" placeholder="Things to avoid in the video (optional)..."></textarea>

        <h3>Audio Prompt</h3>
        <textarea id="audio_prompt" name="audio_prompt" rows="3" placeholder="What should the narrator or voice say..."></textarea>

        <h3>Audio Negative Prompt</h3>
        <textarea id="audio_negative" name="audio_negative" rows="2" placeholder="Things to avoid in the audio (optional)..."></textarea>

        <div class="row">
            <div class="col">
                <label for="video_seconds">Video Length (seconds)</label>
                <input type="number" id="video_seconds" name="video_seconds" value="4" min="1" max="30">
            </div>
            <div class="col">
                <label for="fps">FPS</label>
                <input type="number" id="fps" name="fps" value="8" min="1" max="30">
            </div>
            <div class="col">
                <label for="voice_preset">Voice Preset</label>
                <select id="voice_preset" name="voice_preset">
                    <option value="v2/en_speaker_6">Male 1</option>
                    <option value="v2/en_speaker_9">Female 1</option>
                    <option value="v2/en_speaker_1">Narrator</option>
                </select>
            </div>
        </div>

        <button type="submit" style="margin-top: 14px;">Generate</button>
        <div class="small">The pipeline will generate video frames, synthesize Bark audio, and then mux them into a final combined MP4.</div>
    </form>
</div>

<div class="section">
    <h2>Presets (Save & Reuse Prompts)</h2>

    <label for="preset_name">Preset Name</label>
    <input type="text" id="preset_name" placeholder="My cinematic forest shot...">

    <div class="spacer"></div>

    <button id="savePresetBtn" class="secondary">Save Current Prompt as Preset</button>
    <div class="small">Saves the current video/audio prompts and negatives into <code>prompts.txt</code>.</div>

    <div style="margin-top: 12px; margin-bottom: 6px;">
        <span class="small">Saved Presets</span>
    </div>

    <div id="presetsList" class="presets-container">
        <!-- Filled by JavaScript -->
    </div>

    <div class="small" style="margin-top: 6px;">
        Click <b>Insert</b> to load a preset into the prompt fields. Presets are stored locally on disk.
    </div>
</div>

<script>
    // Presets data injected from backend
    const PRESETS = 
"""

    # Inject presets as JSON
    html += json.dumps(presets, ensure_ascii=False, indent=2)

    html += """;

    const currentModelName = """ + json.dumps(current_vm) + """;

    function populatePresetsList() {
        const listEl = document.getElementById('presetsList');
        listEl.innerHTML = '';

        if (!PRESETS || PRESETS.length === 0) {
            const empty = document.createElement('div');
            empty.className = 'small';
            empty.textContent = 'No presets saved yet.';
            listEl.appendChild(empty);
            return;
        }

        PRESETS.forEach(p => {
            const row = document.createElement('div');
            row.className = 'preset-item';

            const nameSpan = document.createElement('div');
            nameSpan.className = 'preset-name';
            nameSpan.title = p.name;
            nameSpan.textContent = p.name;

            const btns = document.createElement('div');
            btns.className = 'preset-buttons';

            const insertBtn = document.createElement('button');
            insertBtn.type = 'button';
            insertBtn.textContent = 'Insert';
            insertBtn.addEventListener('click', () => {
                insertPresetIntoFields(p);
            });

            btns.appendChild(insertBtn);
            row.appendChild(nameSpan);
            row.appendChild(btns);
            listEl.appendChild(row);
        });
    }

    function insertPresetIntoFields(preset) {
        const vp = document.getElementById('video_prompt');
        const vn = document.getElementById('video_negative');
        const ap = document.getElementById('audio_prompt');
        const an = document.getElementById('audio_negative');

        if (vp) vp.value = preset.video_prompt || '';
        if (vn) vn.value = preset.video_negative || '';
        if (ap) ap.value = preset.audio_prompt || '';
        if (an) an.value = preset.audio_negative || '';
    }

    async function saveCurrentPreset() {
        const nameInput = document.getElementById('preset_name');
        const vp = document.getElementById('video_prompt');
        const vn = document.getElementById('video_negative');
        const ap = document.getElementById('audio_prompt');
        const an = document.getElementById('audio_negative');

        const name = (nameInput.value || '').trim();
        if (!name) {
            alert('Preset name cannot be empty.');
            return;
        }

        const formData = new FormData();
        formData.append('preset_name', name);
        formData.append('video_prompt', vp ? vp.value : '');
        formData.append('video_negative', vn ? vn.value : '');
        formData.append('audio_prompt', ap ? ap.value : '');
        formData.append('audio_negative', an ? an.value : '');

        try {
            const resp = await fetch('/save_preset', {
                method: 'POST',
                body: formData
            });

            if (!resp.ok) {
                alert('Failed to save preset.');
                return;
            }

            const data = await resp.json();
            if (data && data.ok) {
                // Simple strategy: reload page to refresh PRESETS list
                window.location.reload();
            } else {
                alert('Failed to save preset.');
            }
        } catch (e) {
            console.error(e);
            alert('Error while saving preset.');
        }
    }

    document.addEventListener('DOMContentLoaded', () => {
        populatePresetsList();
        const label = document.getElementById('currentModelLabel');
        if (label) {
            label.textContent = currentModelName || 'None';
        }

        const saveBtn = document.getElementById('savePresetBtn');
        if (saveBtn) {
            saveBtn.addEventListener('click', (ev) => {
                ev.preventDefault();
                saveCurrentPreset();
            });
        }
    });
</script>

</body>
</html>
"""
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

# -------------------------------------------------------------------
# Model switching endpoint (reload immediately)
# -------------------------------------------------------------------

@app.post("/set_models")
async def set_models(video_model: str = Form(...)):
    global current_video_model_name

    try:
        load_video_model(video_model)
        return RedirectResponse("/", status_code=303)
    except Exception as e:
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

    print(f"[Video] Generating {num_frames} frames at {fps} FPS")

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

    print(f"[Audio] Generating Bark audio with preset {voice_preset}")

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

    print("[Mux] Combining audio + video")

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

@app.post("/generate")
async def generate(
    video_prompt: str = Form(...),
    video_negative: str = Form(""),
    audio_prompt: str = Form(...),
    audio_negative: str = Form(""),
    video_seconds: int = Form(4),
    fps: int = Form(8),
    voice_preset: str = Form("v2/en_speaker_6")
):
    try:
        print("[Generate] Starting generation pipeline")

        video_path = generate_video_from_text(
            prompt=video_prompt,
            negative=video_negative,
            seconds=video_seconds,
            fps=fps
        )

        temp_clip = VideoFileClip(video_path)
        vid_duration = temp_clip.duration
        temp_clip.close()

        audio_path = generate_audio_from_text(
            prompt=audio_prompt,
            voice_preset=voice_preset,
            target_duration=vid_duration
        )

        combined_path = mux_audio_video(video_path, audio_path)

        rel_video = f"/outputs/video/{os.path.basename(video_path)}"
        rel_audio = f"/outputs/audio/{os.path.basename(audio_path)}"
        rel_combined = f"/outputs/combined/{os.path.basename(combined_path)}"

        return HTMLResponse(
            f"""
            <html>
            <body>
                <h2>Generation Complete</h2>
                <p><a href="{rel_video}" target="_blank">Raw Video</a></p>
                <p><a href="{rel_audio}" target="_blank">Raw Audio</a></p>
                <p><a href="{rel_combined}" target="_blank">Final Combined Video</a></p>
                <br>
                <a href="/">Back</a>
            </body>
            </html>
            """
        )

    except Exception as e:
        return HTMLResponse(
            f"""
            <html>
            <body>
                <h2>Error</h2>
                <p>{str(e)}</p>
                <a href="/">Back</a>
            </body>
            </html>
            """
        )


# -------------------------------------------------------------------
# Load preset endpoint (JSON for JS)
# -------------------------------------------------------------------

@app.post("/load_preset")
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

@app.post("/save_preset")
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
