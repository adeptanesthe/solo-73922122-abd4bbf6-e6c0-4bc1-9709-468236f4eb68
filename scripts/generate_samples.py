"""Generate the bundled sample photo set (5 grayscale PNGs + annotation hint).

Run:  python scripts/generate_samples.py

The set simulates five same-pose shots of a mural wall with:
  * a shared, mostly flat calibration strip (top band),
  * a horizontal border band built from seven repeating ornament units
    (one unit carries a deliberately different motif, and the leftmost unit
    overlaps an occlusion patch so it ends up 待补拍 in the base map),
  * per-image exposure offsets,
  * per-image scaffolding occlusion rectangles,
  * one region covered by enough boxes that it must be flagged 待补拍.

Everything is deterministic (fixed RNG seed).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

SEED = 20261125
SIZE = 256
CALIB = (32, 16, 224, 48)  # x0, y0, x1, y1
# Horizontal border band: width 224 = 7 units x 32 px, height 40 px.
BORDER = (16, 96, 240, 136)
UNIT_W = 32
# Unit 4 carries a foreign motif; unit 0 overlaps the central occlusion patch.
DIFFERENT_UNIT = 4


def _ornament_unit(rng, variant: bool = False) -> np.ndarray:
    """One 40x32 border ornament tile (float64)."""
    h = BORDER[3] - BORDER[1]
    w = UNIT_W
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    # Repeating petal motif around the tile center.
    tile = 128 + 28 * np.sin(xx / 4.5) * np.cos(yy / 5.0)
    tile += 18 * np.sin((xx + yy) / 7.0)
    tile += rng.normal(0, 1.0, size=(h, w))
    if variant:
        # A clearly different pattern: shifted phase plus a dark diagonal band.
        tile = 128 + 28 * np.sin(xx / 4.5 + 1.7) * np.cos(yy / 5.0 + 1.2)
        diag = np.abs((xx - yy) - 6) < 3
        tile[diag] -= 70
    return tile


def paint_border(base: np.ndarray, rng) -> np.ndarray:
    """Paint the repeated border units onto the mural base map."""
    x0, y0, x1, y1 = BORDER
    n_units = (x1 - x0) // UNIT_W
    for i in range(n_units):
        tile = _ornament_unit(rng, variant=(i == DIFFERENT_UNIT))
        base[y0:y1, x0 + i * UNIT_W:x0 + (i + 1) * UNIT_W] = tile
    return base


def mural_base() -> np.ndarray:
    """Synthetic 256x256 'mural' wall, uint8."""
    rng = np.random.default_rng(SEED)
    yy, xx = np.mgrid[0:SIZE, 0:SIZE].astype(np.float64)
    # Soft vertical illumination gradient plus broad brush bands.
    base = 120 + 35 * np.sin(xx / 38.0) + 25 * np.cos(yy / 55.0)
    bands = 20 * np.sin((xx + yy) / 23.0)
    texture = rng.normal(0, 4, size=(SIZE, SIZE))
    img = base + bands + texture
    # Keep the calibration band itself low-noise and safely unsaturated.
    x0, y0, x1, y1 = CALIB
    cal = 128 + 6 * np.sin(xx[y0:y1, x0:x1] / 30.0) + rng.normal(0, 1.5, (y1 - y0, x1 - x0))
    img[y0:y1, x0:x1] = cal
    # Repeated border ornament band (painted after the generic texture).
    border_rng = np.random.default_rng(SEED + 7)
    img = paint_border(img, border_rng)
    return np.clip(np.rint(img), 0, 255).astype(np.uint8)


def shift_and_occlude(base: np.ndarray, offset: float, box, rng) -> np.ndarray:
    img = base.astype(np.float64) + offset
    img += rng.normal(0, 0.8, size=img.shape)  # small shot noise
    img = np.clip(np.rint(img), 0, 255).astype(np.uint8)
    if box is not None:
        x0, y0, x1, y1 = box
        # Scaffolding: bright poles with slight shading.
        img[y0:y1, x0:x1] = rng.integers(190, 230, size=(y1 - y0, x1 - x0), dtype=np.int64)
    return img


def main(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    base = mural_base()
    rng = np.random.default_rng(SEED + 1)

    # (exposure offset, occlusion box). The central patch now extends up into
    # the border band: in images 0, 2, 3, 4 the first border unit is covered,
    # leaving only image 1 to contribute -> that unit is flagged 待补拍.
    # Image 0's scaffolding also covers a right-side pole, image 1's a left.
    configs = [
        (0.0, (96, 96, 150, 200)),     # image 0: baseline, center patch
        (-14.0, (40, 70, 66, 230)),    # image 1: darker, pole on left
        (22.0, (96, 96, 150, 200)),    # image 2: brighter, center patch
        (-7.5, (96, 96, 150, 200)),    # image 3: same center patch
        (11.0, (96, 96, 150, 200)),    # image 4: same center patch
    ]
    boxes = []
    for i, (offset, box) in enumerate(configs):
        img = shift_and_occlude(base, offset, box, rng)
        Image.fromarray(img, mode="L").save(out_dir / f"sample_{i}.png", format="PNG")
        boxes.append(list(box))

    meta = {
        "calib": list(CALIB),
        "boxes": boxes,
        "border": {"rect": list(BORDER), "unit_width": UNIT_W, "tolerance": 8},
    }
    (out_dir / "annotation.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Wrote {len(configs)} sample images and annotation.json to {out_dir}")


if __name__ == "__main__":
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent / "samples"
    main(target)
