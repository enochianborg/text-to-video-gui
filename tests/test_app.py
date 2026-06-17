import runpy
from fastapi.testclient import TestClient

# Use runpy to load the app from the script (filename starts with a digit)
mod = runpy.run_path("3main.py")
app = mod.get("app")
client = TestClient(app)


def test_index_ok():
    r = client.get("/")
    assert r.status_code == 200
    assert "Text-to-Video" in r.text


def test_stt_missing_file():
    # POST without file should return 422 Unprocessable Entity
    r = client.post("/stt", data={"model_size": "small"})
    assert r.status_code == 422


def test_cancel_nonexistent_job():
    r = client.post("/cancel_job", data={"job_id": "no-such-job"})
    assert r.status_code == 404
