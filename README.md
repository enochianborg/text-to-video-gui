# Text-To-Video-GUI — Local-Only Server

This project runs a local Text-to-Video + Text-to-Audio server with a browser UI.
It is designed to be used on the same machine where it runs (local-only) to avoid
accidentally exposing large model endpoints or local files.

## Quick start (Windows PowerShell)

1. Verify dependencies:

```powershell
.venv\Scripts\python.exe install_check.py
```

2. (Optional) Run the installer helper:

```powershell
.venv\Scripts\python.exe install.py
# or, for some older NVIDIA GPUs:
.venv\Scripts\python.exe install-maxwell52.py
```

3. Start the server (local-only):

```powershell
# From the project root
.venv\Scripts\python.exe -m uvicorn 3main:app --host 127.0.0.1 --port 7860
# or use the runner which attempts to open a browser:
.venv\Scripts\python.exe 3main.py
```

## Local-only behavior and `ALLOW_REMOTE`

- By default the server accepts requests only from loopback addresses (`localhost`, `127.0.0.1`, `::1`).
  This prevents accidental exposure of endpoints and files.

- If you intentionally need to allow remote access (not recommended), set the environment variable `ALLOW_REMOTE=1` before starting the server. Example (PowerShell):

```powershell
$env:ALLOW_REMOTE = '1'
.venv\Scripts\python.exe -m uvicorn 3main:app --host 0.0.0.0 --port 7860
```

> Warning: enabling remote access without authentication or network protections can expose your machine. Prefer SSH port forwarding, firewall rules, or adding token/password protection if you must allow remote access.

## Admin UI

- A small admin UI is available locally at `http://localhost:7860/admin`. It lists persisted SSE event history and provides purge controls. Admin endpoints are restricted to loopback clients by default.

## Security recommendations

- Keep this server behind your local firewall and avoid exposing it publicly.
- If remote access is required, use SSH tunnels or add authentication (token or Basic Auth).

If you want, I can add token-based admin auth or a troubleshooting section — tell me which you'd prefer.
