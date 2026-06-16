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
# HTML UI builder
# -------------------------------------------------------------------

def build_index_html(video_models, current_vm, presets):
    # IMPORTANT:
    # This HTML block is a NORMAL triple-quoted string, NOT an f-string.
    # This prevents Python from interpreting CSS variables like --bg as Python variables.
    html = """
<!DOCTYPE html>
<html>
<head>
<meta charset="UTF-8">
<title>Text-to-Video + Text-to-Audio Generator</title>

<style>
    :root {
        --bg: #0f0f0f;
        --panel: #1a1a1a;
        --text: #e0e0e0;
        --accent: #c45cff;
        --accent-hover: #d98cff;
        --accent-press: #a23acc;
        --border: #333;
    }

    body {
        background-color: var(--bg);
        color: var(--text);
        font-family: "Segoe UI", Arial, sans-serif;
        margin: 16px;
    }

    h1, h2, h3 {
        color: var(--accent);
        margin-bottom: 8px;
    }

    textarea, input, select {
        width: 100%;
        background-color: var(--panel);
        color: var(--text);
        border: 1px solid var(--accent);
        border-radius: 6px;
        padding: 6px;
        font-size: 14px;
    }

    button {
        background-color: var(--accent);
        color: black;
        border: none;
        border-radius: 6px;
        padding: 8px 14px;
        font-size: 14px;
        cursor: pointer;
        margin-top: 6px;
    }

    button:hover {
        background-color: var(--accent-hover);
    }

    button:active {
        background-color: var(--accent-press);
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
        color: var(--accent);
    }

    a:hover {
        color: var(--accent-hover);
    }

    ul li code {
        color: var(--accent);
    }
</style>

</head>
<body>

<h1>Text-to-Video + Text-to-Audio Generator</h1>

<div class="section">
    <h2>Model Selection</h2>
    <form action="/set_models" method="post">
        <label for="video_model">Video Model:</label>
        <select name="video_model" id="video_model">
"""

    # Insert model list safely
    for m in video_models:
        selected = "selected" if m == current_vm else ""
        html += f'<option value="{m}" {selected}>{m}</option>'

    html += """
        </select>
        <button type="submit">Load Model</button>
    </form>
</div>

<div class="section">
    <h2>Presets</h2>
    <ul>
"""

    # Insert presets (names only)
    for p in presets:
        html += f"<li><code>{p}</code></li>"

    html += """
    </ul>
</div>
<div class="section">
    <h2>Generate Video + Audio</h2>

    <form action="/generate" method="post">

        <h3>Video Prompt</h3>
        <textarea name="video_prompt" rows="4"></textarea>

        <h3>Video Negative Prompt</h3>
        <textarea name="video_negative" rows="3"></textarea>

        <h3>Audio Prompt</h3>
        <textarea name="audio_prompt" rows="3"></textarea>

        <h3>Audio Negative Prompt</h3>
        <textarea name="audio_negative" rows="2"></textarea>

        <label>Video Length (seconds):</label>
        <input type="number" name="video_seconds" value="4">

        <label>FPS:</label>
        <input type="number" name="fps" value="8">

        <label>Voice Preset:</label>
        <select name="voice_preset">
            <option value="v2/en_speaker_6">Male 1</option>
            <option value="v2/en_speaker_9">Female 1</option>
            <option value="v2/en_speaker_1">Narrator</option>
        </select>

        <button type="submit">Generate</button>
    </form>
</div>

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

    # Load preset names
    presets = load_presets()
    preset_names = [p["name"] for p in presets]

    # Build UI
    html = build_index_html(video_models, current_video_model_name, preset_names)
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
# Load preset endpoint
# -------------------------------------------------------------------

@app.post("/load_preset")
async def load_preset(preset_name: str = Form(...)):
    presets = load_presets()
    match = None

    for p in presets:
        if p["name"] == preset_name:
            match = p
            break

    if match is None:
        return HTMLResponse(
            f"""
            <html>
            <body>
                <h2>Preset Not Found</h2>
                <p>No preset named '{preset_name}' exists.</p>
                <a href="/">Back</a>
            </body>
            </html>
            """
        )

    # Build a form that auto-fills the fields
    return HTMLResponse(
        f"""
        <html>
        <body>
            <h2>Preset Loaded: {preset_name}</h2>

            <form method="post" action="/generate">
                <h3>Video Prompt</h3>
                <textarea name="video_prompt" rows="4" style="width:100%;">{match["video_prompt"]}</textarea><br><br>

                <h3>Video Negative Prompt</h3>
                <textarea name="video_negative" rows="3" style="width:100%;">{match["video_negative"]}</textarea><br><br>

                <h3>Audio Prompt</h3>
                <textarea name="audio_prompt" rows="3" style="width:100%;">{match["audio_prompt"]}</textarea><br><br>

                <h3>Audio Negative Prompt</h3>
                <textarea name="audio_negative" rows="2" style="width:100%;">{match["audio_negative"]}</textarea><br><br>

                <label>Video Length (seconds):</label>
                <input type="number" name="video_seconds" value="4"><br><br>

                <label>FPS:</label>
                <input type="number" name="fps" value="8"><br><br>

                <label>Voice Preset:</label>
                <select name="voice_preset">
                    <option value="v2/en_speaker_6">Male 1</option>
                    <option value="v2/en_speaker_9">Female 1</option>
                    <option value="v2/en_speaker_1">Narrator</option>
                </select><br><br>

                <button type="submit">Generate</button>
            </form>

            <br>
            <a href="/">Back</a>
        </body>
        </html>
        """
    )


# -------------------------------------------------------------------
# Save preset endpoint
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
        return HTMLResponse(
            """
            <html>
            <body>
                <h2>Error</h2>
                <p>Preset name cannot be empty.</p>
                <a href="/">Back</a>
            </body>
            </html>
            """
        )

    save_preset(
        preset_name.strip(),
        video_prompt,
        video_negative,
        audio_prompt,
        audio_negative
    )

    return HTMLResponse(
        f"""
        <html>
        <body>
            <h2>Preset Saved</h2>
            <p>Preset '{preset_name}' saved successfully.</p>
            <a href="/">Back</a>
        </body>
        </html>
        """
    )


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
    uvicorn.run("2main:app", host="127.0.0.1", port=7860, reload=True)
