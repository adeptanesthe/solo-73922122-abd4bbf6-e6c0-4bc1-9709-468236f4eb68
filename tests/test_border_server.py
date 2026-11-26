"""End-to-end API tests for the border ornament cross-check."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from werkzeug.datastructures import MultiDict

from app import server
from app.core import CalibrationConflictError


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(server, "DATA_ROOT", tmp_path / "data")
    monkeypatch.setattr(server, "store", server.JobStore(tmp_path / "data"))
    server.app.config.update(TESTING=True)
    return server.app.test_client()


def png_bytes(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr, mode="L").save(buf, format="PNG")
    return buf.getvalue()


def make_set(n=4, h=64, w=64, offsets=(0, 12, -9, 5), seed=1):
    rng = np.random.default_rng(seed)
    base = 120 + rng.normal(0, 4, (h, w))
    out = []
    for off in offsets[:n]:
        img = np.clip(np.rint(base + off + rng.normal(0, 0.8, (h, w))), 0, 255).astype(np.uint8)
        out.append(img)
    return out


def upload_and_composite(client, imgs):
    r = client.post("/api/jobs")
    jid = r.get_json()["job_id"]
    data = MultiDict([("images", (io.BytesIO(png_bytes(a)), f"img_{i}.png"))
                      for i, a in enumerate(imgs)])
    resp = client.post(f"/api/jobs/{jid}/images", data=data, content_type="multipart/form-data")
    assert resp.status_code == 200
    client.post(f"/api/jobs/{jid}/annotation",
                json={"calib": [4, 4, 60, 30], "boxes": [None] * len(imgs)})
    return jid


BORDER_RECT = [4, 40, 64, 52]  # width 60 -> 4 units of 15 px, height 12


def test_border_full_lifecycle_and_exclusion(client):
    jid = upload_and_composite(client, make_set())

    r = client.post(f"/api/jobs/{jid}/border",
                    json={"rect": BORDER_RECT, "unit_width": 15, "tolerance": 6, "excluded": []})
    assert r.status_code == 200
    b = r.get_json()["state"]["border"]
    assert b["n_units"] == 4 and b["excluded"] == []
    assert len(b["cells"]) == 4 and b["cells"][1][0] == 19
    totals = b["stats"]["total"]
    assert totals["ok"] + totals["review"] + totals["diff"] == 4 * 12 * 15

    # Overlay is an RGB PNG the same size as the base map.
    ov = client.get(f"/api/jobs/{jid}/border-overlay.png")
    assert ov.status_code == 200
    assert Image.open(io.BytesIO(ov.data)).mode == "RGB"

    # Move unit 2 out of the reference list: it stays in the per-unit table.
    r2 = client.post(f"/api/jobs/{jid}/border",
                     json={"rect": BORDER_RECT, "unit_width": 15, "tolerance": 6, "excluded": [1]})
    b2 = r2.get_json()["state"]["border"]
    assert b2["excluded"] == [1] and len(b2["stats"]["per_unit"]) == 4
    assert "参照单元 3" in b2["message"]

    # DELETE withdraws the overlay and the state no longer carries a border.
    r3 = client.delete(f"/api/jobs/{jid}/border")
    assert r3.get_json()["state"]["border"] is None
    assert client.get(f"/api/jobs/{jid}/border-overlay.png").status_code == 404


def test_border_requires_composite_and_validates(client):
    # No images at all -> 400.
    jid = client.post("/api/jobs").get_json()["job_id"]
    r = client.post(f"/api/jobs/{jid}/border",
                    json={"rect": BORDER_RECT, "unit_width": 15, "tolerance": 6})
    assert r.status_code == 400

    jid = upload_and_composite(client, make_set())
    bad_payloads = [
        {"rect": [4, 40, 64, 52], "unit_width": 14, "tolerance": 6},      # not divisible
        {"rect": [4, 40, 34, 52], "unit_width": 15, "tolerance": 6},      # 2 units
        {"rect": [4, 40, 64, 52], "unit_width": 5, "tolerance": 6},       # 12 units
        {"rect": [4, 40, 64, 52], "unit_width": 15, "tolerance": 300},    # tolerance
        {"rect": [4, 40, 64, 52], "unit_width": 15, "tolerance": 6,
         "excluded": [0, 1, 2, 3]},                                        # all excluded
        {"rect": [4, 40, 64, 52], "unit_width": 15, "tolerance": 6,
         "excluded": [9]},                                                 # index out of range
    ]
    for payload in bad_payloads:
        r = client.post(f"/api/jobs/{jid}/border", json=payload)
        assert r.status_code == 400, payload


def test_border_incrementally_refreshes_after_annotation_change(client):
    jid = upload_and_composite(client, make_set())
    r = client.post(f"/api/jobs/{jid}/border",
                    json={"rect": BORDER_RECT, "unit_width": 15, "tolerance": 6, "excluded": []})
    before = r.get_json()["state"]["border"]["stats"]["total"]

    # An occlusion box change outside the border band triggers an incremental
    # composite; the border check refreshes but its verdicts must be unchanged.
    r2 = client.post(f"/api/jobs/{jid}/annotation",
                     json={"calib": [4, 4, 60, 30],
                           "boxes": [None, [2, 2, 8, 8], None, None]})
    assert r2.get_json()["mode"] == "incremental"
    b = r2.get_json()["state"]["border"]
    assert b is not None
    assert "增量刷新" in b["message"]
    assert b["stats"]["total"] == before

    # A box that covers part of the border band changes base-map pixels there,
    # so the incremental border re-judgement must move those pixels to review.
    r3 = client.post(f"/api/jobs/{jid}/annotation",
                     json={"calib": [4, 4, 60, 30],
                           "boxes": [[4, 42, 20, 50], None, None, None]})
    assert r3.get_json()["mode"] == "incremental"
    b3 = r3.get_json()["state"]["border"]
    unit0 = b3["stats"]["per_unit"][0]
    assert unit0["review"] > 0


def test_conflict_keeps_previous_border_overlay(client):
    jid = upload_and_composite(client, make_set())
    client.post(f"/api/jobs/{jid}/border",
                json={"rect": BORDER_RECT, "unit_width": 15, "tolerance": 6, "excluded": [1]})
    good_overlay = client.get(f"/api/jobs/{jid}/border-overlay.png").data
    good_state = client.get(f"/api/jobs/{jid}/state").get_json()["border"]

    original = server.core.solve_offsets

    def boom(n, edges):
        raise CalibrationConflictError("模拟冲突")

    server.core.solve_offsets = boom
    try:
        r = client.post(f"/api/jobs/{jid}/annotation",
                        json={"calib": [4, 4, 60, 30],
                              "boxes": [[1, 1, 8, 8], None, None, None]})
    finally:
        server.core.solve_offsets = original

    assert r.status_code == 409 and r.get_json()["conflict"] is True
    kept = r.get_json()["state"]["border"]
    assert kept["excluded"] == [1]
    assert kept["stats"]["total"] == good_state["stats"]["total"]
    assert client.get(f"/api/jobs/{jid}/border-overlay.png").data == good_overlay


def test_replacing_photos_withdraws_border(client):
    jid = upload_and_composite(client, make_set())
    client.post(f"/api/jobs/{jid}/border",
                json={"rect": BORDER_RECT, "unit_width": 15, "tolerance": 6})
    imgs2 = make_set(seed=9)
    data = MultiDict([("images", (io.BytesIO(png_bytes(a)), f"img_{i}.png"))
                      for i, a in enumerate(imgs2)])
    r = client.post(f"/api/jobs/{jid}/images", data=data, content_type="multipart/form-data")
    assert r.status_code == 200
    st = r.get_json()
    assert st["border"] is None and st["has_composite"] is False
    assert client.get(f"/api/jobs/{jid}/border-overlay.png").status_code == 404


def test_sample_workflow_includes_border_draft(client, monkeypatch):
    sample_dir = Path(__file__).resolve().parent.parent / "samples"
    monkeypatch.setattr(server, "SAMPLE_DIR", sample_dir)
    jid = client.post("/api/jobs").get_json()["job_id"]
    st = client.post(f"/api/jobs/{jid}/samples").get_json()
    assert st["border_draft"]["unit_width"] == 32
    assert st["border"] is None  # draft is suggested but not applied yet

    client.post(f"/api/jobs/{jid}/annotation",
                json={"calib": st["calib"], "boxes": st["boxes"]})
    draft = st["border_draft"]
    r = client.post(f"/api/jobs/{jid}/border",
                    json={"rect": draft["rect"], "unit_width": draft["unit_width"],
                          "tolerance": draft["tolerance"], "excluded": []})
    assert r.status_code == 200
    b = r.get_json()["state"]["border"]
    assert b["n_units"] == 7
    # Unit 5 (index 4) carries the foreign motif -> it dominates the diff count.
    per_unit = b["stats"]["per_unit"]
    assert per_unit[4]["diff"] > 100
    assert all(per_unit[i]["diff"] < 10 for i in (0, 1, 5, 6))
