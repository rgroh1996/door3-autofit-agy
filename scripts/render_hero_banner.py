"""Render `docs/architecture.drawio` using draw.io's official `viewer-static.min.js` engine."""

from __future__ import annotations

import html
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

from PIL import Image, ImageChops

CHROME_BIN = (
    os.environ.get("CHROME_BIN")
    or shutil.which("google-chrome")
    or shutil.which("chromium")
    or "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
)
ROOT = Path(__file__).resolve().parents[1]
DRAWIO_FILE = ROOT / "docs" / "architecture.drawio"
OUT_PNG = ROOT / "docs" / "architecture.png"


def _crop_whitespace(img: Image.Image, pad: int = 24) -> Image.Image:
    rgb = img.convert("RGB")
    bg = Image.new("RGB", rgb.size, (255, 255, 255))
    diff = ImageChops.difference(rgb, bg)
    bbox = diff.getbbox()
    if not bbox:
        return rgb
    left = max(0, bbox[0] - pad)
    top = max(0, bbox[1] - pad)
    right = min(rgb.width, bbox[2] + pad)
    bottom = min(rgb.height, bbox[3] + pad)
    return rgb.crop((left, top, right, bottom))


def main() -> None:
    xml_str = DRAWIO_FILE.read_text(encoding="utf-8")
    cfg = json.dumps(
        {
            "highlight": "#0000ff",
            "nav": False,
            "resize": True,
            "toolbar": None,
            "edit": None,
            "xml": xml_str,
        }
    )
    cfg_attr = html.escape(cfg, quote=True)
    page_html = f"""<!doctype html>
<html>
<head>
  <meta charset="utf-8">
  <style>
    html, body {{
      margin: 0;
      padding: 16px;
      background: #ffffff;
    }}
  </style>
</head>
<body>
  <div class="mxgraph" style="max-width:100%;" data-mxgraph="{cfg_attr}"></div>
  <script type="text/javascript" src="https://viewer.diagrams.net/js/viewer-static.min.js"></script>
</body>
</html>
"""
    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    raw_png = OUT_PNG.parent / "_drawio_raw.png"
    with tempfile.NamedTemporaryFile("w", suffix=".html", delete=False, encoding="utf-8") as f:
        f.write(page_html)
        tmp_html = Path(f.name)
    try:
        subprocess.run(
            [
                CHROME_BIN,
                "--headless=new",
                "--disable-gpu",
                "--hide-scrollbars",
                "--force-device-scale-factor=2",
                "--window-size=1360,620",
                "--virtual-time-budget=6000",
                f"--screenshot={raw_png}",
                f"file://{tmp_html}",
            ],
            check=True,
            capture_output=True,
            timeout=35,
        )
        cropped = _crop_whitespace(Image.open(raw_png), pad=28)
        cropped.save(OUT_PNG, optimize=True)
        (ROOT / "outputs" / "hero_architecture.png").unlink(missing_ok=True)
        raw_png.unlink(missing_ok=True)
        print(f"Rendered draw.io diagram {DRAWIO_FILE.name} -> {OUT_PNG} ({cropped.size})")
    finally:
        tmp_html.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
