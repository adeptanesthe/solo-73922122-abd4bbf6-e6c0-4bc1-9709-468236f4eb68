"""Flask web service for the mural-restoration base-map builder."""

from __future__ import annotations

import io
import json
import os
import threading
import uuid
from pathlib import Path

import numpy as np
from flask import (
    Flask,
    abort,
    jsonify,
    request,
    send_file,
    send_from_directory,
)
from PIL import Image

from . import border, core
from .border import (
    LABEL_DIFF,
    LABEL_OK,
    LABEL_OUTSIDE,
    LABEL_REVIEW,
    BorderValidationError,
)
from .core import (
    CalibrationConflictError,
    MAX_IMAGES,
    MIN_IMAGES,
    SUPPORTED_FORMAT,
    SUPPORTED_MODES,
    ValidationError,
)

DATA_ROOT = Path(os.environ.get("APP_DATA", Path(__file__).resolve().parent.parent / "data"))
SAMPLE_DIR = Path(os.environ.get("APP_SAMPLES", Path(__file__).resolve().parent.parent / "samples"))

app = Flask(__name__, static_folder="static", static_url_path="/static")
app.config["MAX_CONTENT_LENGTH"] = 32 * 1024 * 1024  # 32 MB total request


def _load_png(data: bytes) -> np.ndarray:
    """Decode an uploaded PNG, enforcing 8-bit grayscale and size limits."""
    try:
        im = Image.open(io.BytesIO(data))
        im.load()
    except Exception as exc:  # Pillow raises a variety of error types
        raise ValidationError(f"无法解析图片：{exc}") from exc
    if im.format != SUPPORTED_FORMAT:
        raise ValidationError("仅接受 PNG 格式")
    if im.mode not in SUPPORTED_MODES:
        raise ValidationError(f"仅接受 8 位灰度图（模式 L），当前为 {im.mode}")
    arr = np.asarray(im, dtype=np.uint8)
    core.validate_image(arr)
    return arr


def _save_png(path: Path, arr: np.ndarray) -> None:
    Image.fromarray(arr, mode="L").save(path, format="PNG")


class Job:
    """One browser session: images, annotation, calibration state, base map."""

    def __init__(self, job_id: str, root: Path):
        self.id = job_id
        self.root = root
        self.img_dir = root / "images"
        self.img_dir.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()
        self.images: list[np.ndarray] = []
        self.h = self.w = 0
        self.calib = None
        self.boxes: list = []
        # Last *committed, non-conflicting* calibration / composite.
        self.offsets: list | None = None
        self.enabled: list = []
        self.edges: list = []
        self.composite_arr: np.ndarray | None = None
        self.missing: np.ndarray | None = None
        self.counts: np.ndarray | None = None
        # Boxes behind the current offsets / composite, for incremental recompute.
        self.committed_boxes: list = []
        self.message = ""
        # Border ornament cross-check state (None until a strip is configured).
        self.border_rect = None
        self.border_unit_width: int | None = None
        self.border_tolerance: int | None = None
        self.border_excluded: list = []
        self.strip = None
        self.border_labels: np.ndarray | None = None
        self.border_medians: np.ndarray | None = None
        self.border_counts: np.ndarray | None = None
        self.border_stats: dict | None = None
        self.border_message = ""
        # Optional suggested strip shipped with the sample set (not applied).
        self.border_draft: dict | None = None

    # ---------- persistence ----------
    def reset_border(self) -> None:
        """Drop all border state (new photos invalidate the old overlay)."""
        self.border_rect = None
        self.border_unit_width = None
        self.border_tolerance = None
        self.border_excluded = []
        self.strip = None
        self.border_labels = None
        self.border_medians = None
        self.border_counts = None
        self.border_stats = None
        self.border_message = ""
        self.border_draft = None

    def border_public(self) -> dict | None:
        if self.strip is None:
            return None
        return {
            "rect": self.border_rect,
            "unit_width": self.border_unit_width,
            "tolerance": self.border_tolerance,
            "excluded": list(self.border_excluded),
            "n_units": self.strip.n_units,
            "cells": [list(c) for c in self.strip.cells],
            "stats": self.border_stats,
            "message": self.border_message,
        }

    def to_state(self) -> dict:
        return {
            "id": self.id,
            "n": len(self.images),
            "width": self.w,
            "height": self.h,
            "calib": self.calib,
            "boxes": self.boxes,
            "committed_boxes": self.committed_boxes,
            "offsets": self.offsets,
            "enabled": self.enabled,
            "edges": [
                {"a": e.a, "b": e.b, "d": e.offset_b_from_a, "npix": e.npix}
                for e in self.edges
            ],
            "has_composite": self.composite_arr is not None,
            "message": self.message,
            "border": self.border_public(),
            "border_draft": self.border_draft,
        }


class JobStore:
    def __init__(self, root: Path):
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)
        self._jobs: dict[str, Job] = {}
        self._guard = threading.Lock()

    def create(self) -> Job:
        job_id = uuid.uuid4().hex
        with self._guard:
            job = Job(job_id, self.root / job_id)
            self._jobs[job_id] = job
            return job

    def get(self, job_id: str) -> Job:
        with self._guard:
            job = self._jobs.get(job_id)
        if job is None:
            abort(404, description="任务不存在或已过期，请重新上传")
        return job


store = JobStore(DATA_ROOT)


# ---------------------------------------------------------------- helpers
def _box_from_payload(raw, w: int, h: int):
    if raw is None:
        return None
    if not isinstance(raw, (list, tuple)) or len(raw) != 4:
        raise ValidationError("矩形必须是 [x0, y0, x1, y1] 或 null")
    return core.normalize_box(raw, w, h)


def _refresh_border_after_composite(job: "Job", base_before, missing_before, mode: str) -> None:
    """Re-judge border units against the freshly committed base map.

    On an incremental composite only the relative positions whose gray level
    or 待补拍 status changed are re-judged; a full composite still diffs the
    two arrays so unchanged positions keep their previous verdict.
    """
    if job.strip is None or job.composite_arr is None:
        return
    if base_before is None or missing_before is None or job.border_labels is None:
        labels, medians, counts = border.cross_check(
            job.composite_arr,
            job.missing,
            job.strip,
            job.border_tolerance,
            job.border_excluded,
        )
        job.border_labels, job.border_medians, job.border_counts = labels, medians, counts
        n_pos = job.strip.height * job.strip.unit_width
    else:
        (
            job.border_labels,
            job.border_medians,
            job.border_counts,
            _rel,
            n_pos,
            _stats,
        ) = border.incremental_cross_check(
            base_before,
            missing_before,
            job.composite_arr,
            job.missing,
            job.strip,
            job.border_tolerance,
            job.border_excluded,
            job.border_labels,
            job.border_medians,
            job.border_counts,
        )
    job.border_stats = border.count_labels(job.border_labels, job.strip)
    t = job.border_stats["total"]
    job.border_message = (
        f"边饰核对已随底图{('增量' if mode == 'incremental' else '全量')}刷新："
        f"重判 {n_pos} 个相对位置，"
        f"差异 {t['diff']} 像素，待核对 {t['review']} 像素，一致 {t['ok']} 像素"
    )


def _recompute(job: Job, *, boxes_before: list | None) -> dict:
    """Run calibration + composite for the job's current annotation.

    On conflict, nothing is committed: offsets, enabled flags, boxes and base
    map stay at their previous good values, and the conflict message is shown.
    When calibration stays consistent and only occlusion boxes changed, only
    affected pixels are recomputed.
    """
    n = len(job.images)
    h, w = job.h, job.w
    # Snapshot the committed base map so the border check can later refresh
    # only relative positions whose gray / 待补拍 status actually changed.
    base_before = None if job.composite_arr is None else job.composite_arr.copy()
    missing_before = None if job.missing is None else job.missing.copy()
    # Normalize into local copies first; job.boxes / job.calib are only
    # mutated after the calibration solver confirms there is no conflict.
    boxes = [core.normalize_box(b, w, h) for b in job.boxes]
    occ = np.stack([core.rect_mask(b, h, w) for b in boxes])

    calib = core.normalize_box(job.calib, w, h) if job.calib is not None else None

    edges = core.build_all_edges(np.stack(job.images), occ, calib)
    result = core.solve_offsets(n, edges)  # raises on contradiction

    job.boxes = boxes
    job.calib = calib

    incremental = (
        boxes_before is not None
        and job.offsets is not None
        and core.offsets_unchanged(
            job.offsets, job.enabled, result.offsets, result.enabled
        )
    )

    if incremental:
        changed = core.affected_pixel_mask(boxes_before, boxes, h, w)
        # Recompute only changed pixels, then merge into the existing base map.
        new_comp, new_missing, new_counts = core.composite(
            np.stack(job.images), occ, result.offsets, result.enabled,
            pixel_mask=changed,
        )
        job.composite_arr[changed] = new_comp[changed]
        job.missing[changed] = new_missing[changed]
        job.counts[changed] = new_counts[changed]
        mode = "incremental"
    else:
        job.composite_arr, job.missing, job.counts = core.composite(
            np.stack(job.images), occ, result.offsets, result.enabled
        )
        mode = "full"

    job.offsets = result.offsets
    job.enabled = result.enabled
    job.edges = result.edges
    job.committed_boxes = [b for b in boxes]
    # Base map committed successfully: refresh the border overlay. On a
    # rejected composite this line is never reached, so the old overlay stays.
    _refresh_border_after_composite(job, base_before, missing_before, mode)
    n_reachable = sum(result.enabled)
    n_disabled = n - n_reachable
    job.message = (
        f"校准完成（{'增量重算' if mode == 'incremental' else '全量重算'}）："
        f"{len(edges)} 条约束，{n_reachable}/{n} 张图可用"
        + (f"，{n_disabled} 张无法连通基准已停用" if n_disabled else "")
    )
    return {"mode": mode, "edges": len(edges)}


def _public_state(job: Job) -> dict:
    state = job.to_state()
    if job.missing is not None:
        state["missing_pixels"] = int(job.missing.sum())
        state["total_pixels"] = int(job.missing.size)
    return state


# ---------------------------------------------------------------- routes
@app.route("/")
def index():
    return send_from_directory(app.static_folder, "index.html")


@app.route("/api/jobs", methods=["POST"])
def create_job():
    job = store.create()
    return jsonify({"job_id": job.id})


@app.route("/api/jobs/<job_id>/images", methods=["POST"])
def upload_images(job_id):
    job = store.get(job_id)
    files = request.files.getlist("images")
    if not files:
        files = [request.files[k] for k in sorted(request.files)]
    if not (MIN_IMAGES <= len(files) <= MAX_IMAGES):
        raise ValidationError(f"需要上传 {MIN_IMAGES}–{MAX_IMAGES} 张图片，收到 {len(files)} 张")
    arrays = []
    shape = None
    with job.lock:
        for f in files:
            arr = _load_png(f.read())
            core.validate_image(arr, expected_shape=shape)
            shape = arr.shape
            arrays.append(arr)
        # Replace any previous upload wholesale.
        job.images = arrays
        job.h, job.w = shape
        job.boxes = [None] * len(arrays)
        job.committed_boxes = [None] * len(arrays)
        job.calib = None
        job.offsets = None
        job.enabled = []
        job.edges = []
        job.composite_arr = None
        job.missing = None
        job.counts = None
        job.reset_border()  # new photos: withdraw every previous overlay
        job.message = "图片已上传，请先圈定共用校准区"
        for old in job.img_dir.glob("*.png"):
            old.unlink()
        for i, arr in enumerate(arrays):
            _save_png(job.img_dir / f"{i}.png", arr)
    return jsonify(_public_state(job))


@app.route("/api/jobs/<job_id>/samples", methods=["POST"])
def load_samples(job_id):
    job = store.get(job_id)
    paths = sorted(SAMPLE_DIR.glob("sample_*.png"))
    if not (MIN_IMAGES <= len(paths) <= MAX_IMAGES):
        abort(500, description="服务器示例照片缺失或数量不合法")
    arrays = []
    shape = None
    with job.lock:
        for p in paths:
            arr = _load_png(p.read_bytes())
            core.validate_image(arr, expected_shape=shape)
            shape = arr.shape
            arrays.append(arr)
        job.images = arrays
        job.h, job.w = shape
        # The sample ships with a suggested annotation for quick trial.
        meta_path = SAMPLE_DIR / "annotation.json"
        meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
        job.calib = core.normalize_box(meta.get("calib"), job.w, job.h) if meta.get("calib") else None
        job.boxes = [core.normalize_box(b, job.w, job.h) if b else None
                     for b in meta.get("boxes", [None] * len(arrays))]
        if len(job.boxes) != len(arrays):
            job.boxes = [None] * len(arrays)
        job.committed_boxes = [None] * len(arrays)
        job.offsets = None
        job.enabled = []
        job.edges = []
        job.composite_arr = None
        job.missing = None
        job.counts = None
        job.reset_border()
        # Suggested border strip for the demo (applied by the browser).
        job.border_draft = meta.get("border")
        job.message = "已载入示例照片，可直接点“应用标注并合成”或自行调整框"
        for old in job.img_dir.glob("*.png"):
            old.unlink()
        for i, arr in enumerate(arrays):
            _save_png(job.img_dir / f"{i}.png", arr)
    return jsonify(_public_state(job))


@app.route("/api/jobs/<job_id>/state", methods=["GET"])
def get_state(job_id):
    job = store.get(job_id)
    with job.lock:
        return jsonify(_public_state(job))


@app.route("/api/jobs/<job_id>/annotation", methods=["POST"])
def update_annotation(job_id):
    """Commit a new annotation. On conflict the previous state is retained."""
    job = store.get(job_id)
    payload = request.get_json(force=True, silent=True) or {}
    with job.lock:
        if not job.images:
            raise ValidationError("请先上传图片")
        h, w = job.h, job.w
        prev_boxes = [b for b in job.boxes]
        prev_calib = job.calib
        prev_offsets = None if job.offsets is None else list(job.offsets)
        prev_enabled = list(job.enabled)
        prev_edges = list(job.edges)
        prev_committed = list(job.committed_boxes)
        prev_comp = None if job.composite_arr is None else job.composite_arr.copy()
        prev_missing = None if job.missing is None else job.missing.copy()
        prev_counts = None if job.counts is None else job.counts.copy()

        try:
            if "calib" in payload:
                job.calib = _box_from_payload(payload["calib"], w, h)
            if "boxes" in payload:
                raw_boxes = payload["boxes"]
                if not isinstance(raw_boxes, list) or len(raw_boxes) != len(job.images):
                    raise ValidationError("遮挡框数量必须与图片数一致")
                job.boxes = [_box_from_payload(b, w, h) for b in raw_boxes]
            if "box" in payload:  # single-image edit {index, box}
                idx = int(payload["box"].get("index", -1))
                if not (0 <= idx < len(job.images)):
                    raise ValidationError("图片序号越界")
                job.boxes[idx] = _box_from_payload(payload["box"].get("rect"), w, h)
            info = _recompute(job, boxes_before=prev_committed)
        except CalibrationConflictError as exc:
            # Roll back everything: keep last good annotation and base map.
            job.boxes = prev_boxes
            job.calib = prev_calib
            job.offsets = prev_offsets
            job.enabled = prev_enabled
            job.edges = prev_edges
            job.committed_boxes = prev_committed
            job.composite_arr = prev_comp
            job.missing = prev_missing
            job.counts = prev_counts
            job.message = f"约束冲突，已保留上次标注与底图：{exc}"
            return jsonify(
                {"ok": False, "conflict": True, "error": str(exc),
                 "state": _public_state(job)}
            ), 409
        except ValidationError:
            raise
    return jsonify({"ok": True, **info, "state": _public_state(job)})


@app.route("/api/jobs/<job_id>/recompute", methods=["POST"])
def recompute(job_id):
    """Force a full recompute from the current annotation."""
    job = store.get(job_id)
    with job.lock:
        # Snapshot for rollback in case the forced recompute reveals a conflict.
        prev_committed = list(job.committed_boxes)
        prev_offsets = None if job.offsets is None else list(job.offsets)
        prev_enabled = list(job.enabled)
        prev_edges = list(job.edges)
        prev_comp = None if job.composite_arr is None else job.composite_arr.copy()
        prev_missing = None if job.missing is None else job.missing.copy()
        prev_counts = None if job.counts is None else job.counts.copy()
        prev_calib = job.calib
        prev_draft_boxes = list(job.boxes)
        try:
            # boxes_before=None forces a full (non-incremental) recompute.
            info = _recompute(job, boxes_before=None)
        except CalibrationConflictError as exc:
            job.offsets = prev_offsets
            job.enabled = prev_enabled
            job.edges = prev_edges
            job.composite_arr = prev_comp
            job.missing = prev_missing
            job.counts = prev_counts
            job.committed_boxes = prev_committed
            job.calib = prev_calib
            job.boxes = prev_draft_boxes
            job.message = f"约束冲突，已保留上次标注与底图：{exc}"
            return jsonify(
                {"ok": False, "conflict": True, "error": str(exc),
                 "state": _public_state(job)}
            ), 409
    return jsonify({"ok": True, **info, "state": _public_state(job)})


@app.route("/api/jobs/<job_id>/images/<int:index>")
def get_image(job_id, index):
    job = store.get(job_id)
    if not (0 <= index < len(job.images)):
        abort(404)
    return send_file(job.img_dir / f"{index}.png", mimetype="image/png")


@app.route("/api/jobs/<job_id>/composite.png")
def get_composite(job_id):
    job = store.get(job_id)
    with job.lock:
        if job.composite_arr is None:
            abort(404, description="尚未合成底图")
        buf = io.BytesIO()
        Image.fromarray(job.composite_arr, mode="L").save(buf, format="PNG")
        buf.seek(0)
    return send_file(buf, mimetype="image/png")


@app.route("/api/jobs/<job_id>/composite-overlay.png")
def get_composite_overlay(job_id):
    """Base map with 待补拍 pixels tinted red (RGB preview)."""
    job = store.get(job_id)
    with job.lock:
        if job.composite_arr is None:
            abort(404, description="尚未合成底图")
        base = job.composite_arr
        rgb = np.stack([base, base, base], axis=-1).copy()
        rgb[job.missing] = [220, 30, 30]
        buf = io.BytesIO()
        Image.fromarray(rgb, mode="RGB").save(buf, format="PNG")
        buf.seek(0)
    return send_file(buf, mimetype="image/png")


@app.route("/api/jobs/<job_id>/border", methods=["POST"])
def configure_border(job_id):
    """Configure (or reconfigure) the border strip and run a full check."""
    job = store.get(job_id)
    payload = request.get_json(force=True, silent=True) or {}
    with job.lock:
        if not job.images:
            raise BorderValidationError("请先上传图片")
        if job.composite_arr is None:
            raise BorderValidationError("请先应用标注并合成底图，再框选边饰")
        h, w = job.h, job.w
        strip = border.build_strip(payload.get("rect"), payload.get("unit_width"), h, w)
        tol = border.validate_tolerance(payload.get("tolerance"))
        excluded = border.normalize_excluded(payload.get("excluded"), strip.n_units)

        job.strip = strip
        job.border_rect = list(strip.rect)
        job.border_unit_width = strip.unit_width
        job.border_tolerance = tol
        job.border_excluded = excluded
        labels, medians, counts = border.cross_check(
            job.composite_arr, job.missing, strip, tol, excluded
        )
        job.border_labels, job.border_medians, job.border_counts = labels, medians, counts
        job.border_stats = border.count_labels(labels, strip)
        t = job.border_stats["total"]
        job.border_message = (
            f"边饰核对完成：{strip.n_units} 个等宽单元（单元宽 {strip.unit_width}px），"
            f"参照单元 {strip.n_units - len(excluded)} 个，容差 ±{tol} 灰度；"
            f"差异 {t['diff']} 像素，待核对 {t['review']} 像素，一致 {t['ok']} 像素"
        )
    return jsonify({"ok": True, "state": _public_state(job)})


@app.route("/api/jobs/<job_id>/border", methods=["DELETE"])
def clear_border(job_id):
    """Withdraw the border overlay entirely."""
    job = store.get(job_id)
    with job.lock:
        job.reset_border()
    return jsonify({"ok": True, "state": _public_state(job)})


@app.route("/api/jobs/<job_id>/border-overlay.png")
def get_border_overlay(job_id):
    """Base map tinted with border verdicts (RGB preview).

    待核对 pixels are amber, 差异 pixels red; unit boundaries are drawn in
    blue and units outside the reference list get a hatched violet tint.
    """
    job = store.get(job_id)
    with job.lock:
        if job.composite_arr is None:
            abort(404, description="尚未合成底图")
        if job.strip is None or job.border_labels is None:
            abort(404, description="尚未配置边饰核对")
        base = job.composite_arr
        rgb = np.stack([base, base, base], axis=-1).astype(np.uint8).copy()
        labels = job.border_labels
        rgb[labels == LABEL_REVIEW] = [230, 160, 30]
        rgb[labels == LABEL_DIFF] = [215, 35, 35]
        excluded = set(job.border_excluded)
        for i, (cx0, cy0, cx1, cy1) in enumerate(job.strip.cells):
            # 1px blue unit boundaries (top/bottom + internal vertical edges).
            rgb[cy0, cx0:cx1] = [31, 111, 235]
            rgb[cy1 - 1, cx0:cx1] = [31, 111, 235]
            rgb[cy0:cy1, cx0] = [31, 111, 235]
            if i == job.strip.n_units - 1:
                rgb[cy0:cy1, cx1 - 1] = [31, 111, 235]
            if i in excluded:
                # Violet frame + corner marks identify units moved out of the
                # reference list; the verdict colors inside stay readable.
                violet = np.array([122, 63, 200], dtype=np.uint8)
                rgb[cy0:cy1, cx0] = violet
                rgb[cy0:cy1, cx1 - 1] = violet
                rgb[cy0, cx0:cx1] = violet
                rgb[cy1 - 1, cx0:cx1] = violet
                k = max(2, (cx1 - cx0) // 8)
                rgb[cy0:cy0 + k, cx0:cx0 + k] = violet
                rgb[cy0:cy0 + k, cx1 - k:cx1] = violet
                rgb[cy1 - k:cy1, cx0:cx0 + k] = violet
                rgb[cy1 - k:cy1, cx1 - k:cx1] = violet
        buf = io.BytesIO()
        Image.fromarray(rgb, mode="RGB").save(buf, format="PNG")
        buf.seek(0)
    return send_file(buf, mimetype="image/png")


@app.errorhandler(ValidationError)
def _on_validation(exc):
    return jsonify({"ok": False, "error": str(exc)}), 400


@app.errorhandler(BorderValidationError)
def _on_border_validation(exc):
    return jsonify({"ok": False, "error": str(exc)}), 400


@app.errorhandler(404)
def _on_404(exc):
    return jsonify({"ok": False, "error": getattr(exc, "description", "未找到")}), 404


@app.errorhandler(413)
def _on_413(exc):
    return jsonify({"ok": False, "error": "上传内容超过 32MB 限制"}), 413
