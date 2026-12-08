"""Integration tests exercising the full upload -> detect -> remove ->
download flow through Flask's test client (no real network/server needed).
"""
from __future__ import annotations

import io
import zipfile


def _upload(client, filename, data, mimetype="image/png"):
    return client.post(
        "/api/upload",
        data={"files": (io.BytesIO(data), filename, mimetype)},
        content_type="multipart/form-data",
    )


def test_health_check(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.get_json() == {"status": "ok"}


def test_upload_valid_png(client, sample_png_bytes):
    response = _upload(client, "photo.png", sample_png_bytes)
    assert response.status_code == 201
    body = response.get_json()["files"][0]
    assert body["success"] is True
    assert body["format"] == "png"
    assert body["width"] == 300
    assert body["height"] == 200


def test_upload_rejects_spoofed_extension(client, sample_png_bytes):
    response = _upload(client, "photo.jpg", sample_png_bytes, mimetype="image/jpeg")
    assert response.status_code == 201  # batch-style: 201 with a per-file failure
    body = response.get_json()["files"][0]
    assert body["success"] is False
    assert "error" in body


def test_upload_rejects_empty_batch(client):
    response = client.post("/api/upload", data={}, content_type="multipart/form-data")
    assert response.status_code == 400


def test_detect_and_remove_flow(client, watermarked_png_bytes):
    upload_resp = _upload(client, "watermarked.png", watermarked_png_bytes)
    file_id = upload_resp.get_json()["files"][0]["file_id"]

    detect_resp = client.post("/api/detect", json={"file_id": file_id})
    assert detect_resp.status_code == 200
    detection = detect_resp.get_json()
    assert detection["found"] is True
    assert detection["candidates"][0]["confidence"] > 0

    remove_resp = client.post(
        "/api/remove",
        json={"file_id": file_id, "mask": detection["mask_preview"], "output_format": "png"},
    )
    assert remove_resp.status_code == 201
    result = remove_resp.get_json()
    assert result["format"] == "png"
    assert result["width"] == 300
    assert result["height"] == 200

    download_resp = client.get(result["download_url"])
    assert download_resp.status_code == 200
    assert download_resp.data[:8] == b"\x89PNG\r\n\x1a\n"  # PNG magic bytes


def test_detect_finds_repeated_tiled_watermark(client, tiled_watermark_png_bytes):
    """Regression test: a low-alpha watermark stamped many times across the
    whole image (not just one corner) must be recognized as a repeated
    pattern and the mask must cover multiple instances, not just one."""
    upload_resp = _upload(client, "tiled.png", tiled_watermark_png_bytes)
    file_id = upload_resp.get_json()["files"][0]["file_id"]

    detect_resp = client.post("/api/detect", json={"file_id": file_id})
    assert detect_resp.status_code == 200
    detection = detect_resp.get_json()

    assert detection["found"] is True
    assert detection["tiled"] is True
    assert len(detection["candidates"]) >= 3
    assert all(c["type"] == "tiled" for c in detection["candidates"])


def test_remove_without_mask_rejected(client, sample_png_bytes):
    upload_resp = _upload(client, "plain.png", sample_png_bytes)
    file_id = upload_resp.get_json()["files"][0]["file_id"]

    response = client.post("/api/remove", json={"file_id": file_id})
    assert response.status_code == 400


def test_detect_unknown_file_id_returns_404(client):
    response = client.post("/api/detect", json={"file_id": "does-not-exist"})
    assert response.status_code == 404


def test_batch_partial_success(client, watermarked_png_bytes, sample_png_bytes):
    wm_id = _upload(client, "wm.png", watermarked_png_bytes).get_json()["files"][0]["file_id"]
    plain_id = _upload(client, "plain.png", sample_png_bytes).get_json()["files"][0]["file_id"]

    response = client.post("/api/batch", json={"file_ids": [wm_id, plain_id]})
    assert response.status_code == 200
    results = {r["file_id"]: r for r in response.get_json()["results"]}

    assert results[wm_id]["success"] is True
    assert results[plain_id]["success"] is False
    assert "manually" in results[plain_id]["error"].lower()


def test_download_all_returns_valid_zip(client, watermarked_png_bytes):
    file_id = _upload(client, "wm.png", watermarked_png_bytes).get_json()["files"][0]["file_id"]
    batch_resp = client.post("/api/batch", json={"file_ids": [file_id]})
    result_id = batch_resp.get_json()["results"][0]["result_id"]

    response = client.get(f"/api/download-all?ids={result_id}")
    assert response.status_code == 200
    assert response.mimetype == "application/zip"

    archive = zipfile.ZipFile(io.BytesIO(response.data))
    assert archive.testzip() is None  # None means no corrupt entries
    assert len(archive.namelist()) == 1


def test_download_all_missing_ids_rejected(client):
    response = client.get("/api/download-all")
    assert response.status_code == 400


def test_download_nonexistent_result_returns_404(client):
    response = client.get("/api/download/does-not-exist")
    assert response.status_code == 404
