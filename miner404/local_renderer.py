"""Headless Chrome renderer for local pose correction (no witness)."""

from __future__ import annotations

import base64
import re
import shutil
import subprocess
import tempfile
import uuid
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread

from witness_client import RenderOptions

REPO = Path(__file__).resolve().parents[2]
POSE_HTML = Path(__file__).with_name("pose_render.html")
WORK_ROOT = REPO / ".pose-render-work"
_DATA_URL = re.compile(r"data:image/png;base64,([A-Za-z0-9+/=\n\r]+)")


class LocalChromeRenderer:
    """Render a module to PNG using the same camera options as orient.py."""

    renderer_id = "local-chrome"

    def __init__(self, chrome: str | None = None) -> None:
        self._chrome = chrome or shutil.which("google-chrome") or shutil.which("chromium") or shutil.which(
            "chromium-browser"
        )
        if not self._chrome:
            raise RuntimeError("google-chrome / chromium not found for local pose rendering")
        if not (REPO / "local-judge" / "node_modules" / "three").is_dir():
            raise RuntimeError("local-judge/node_modules/three is required for local pose rendering")

    def render(self, source: str, options: RenderOptions | None = None) -> bytes:
        options = options or RenderOptions()
        WORK_ROOT.mkdir(parents=True, exist_ok=True)
        job = WORK_ROOT / uuid.uuid4().hex
        job.mkdir(parents=True, exist_ok=True)
        chrome_dir = Path(tempfile.mkdtemp(prefix="pose-chrome-"))
        try:
            (job / "module.js").write_text(source, encoding="utf-8")
            (job / "pose_render.html").write_text(POSE_HTML.read_text(encoding="utf-8"), encoding="utf-8")

            handler = lambda *args, **kwargs: SimpleHTTPRequestHandler(  # noqa: E731
                *args, directory=str(REPO), **kwargs
            )
            server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
            Thread(target=server.serve_forever, daemon=True).start()
            port = server.server_address[1]
            rel_html = (job / "pose_render.html").resolve().relative_to(REPO).as_posix()
            which = (job / "module.js").resolve().relative_to(REPO).as_posix()
            query = (
                f"which={which}"
                f"&thetas={','.join(str(v) for v in options.thetas)}"
                f"&phis={','.join(str(v) for v in options.phis)}"
                f"&img_size={options.img_size}"
                f"&cam_radius={options.cam_radius}"
                f"&cam_fov_deg={options.cam_fov_deg}"
                f"&gap={options.gap}"
                f"&bg_color={options.bg_color}"
            )
            url = f"http://127.0.0.1:{port}/{rel_html}?{query}"
            try:
                completed = subprocess.run(
                    [
                        self._chrome,
                        "--headless=new",
                        "--disable-gpu",
                        "--use-angle=swiftshader",
                        "--enable-unsafe-swiftshader",
                        "--no-sandbox",
                        "--disable-dev-shm-usage",
                        f"--user-data-dir={chrome_dir}",
                        "--virtual-time-budget=20000",
                        "--run-all-compositor-stages-before-draw",
                        "--dump-dom",
                        url,
                    ],
                    check=True,
                    capture_output=True,
                    text=True,
                )
            finally:
                server.shutdown()

            dom = completed.stdout or ""
            # Match the body attribute only — the page script text also contains "Error(".
            body_err = re.search(r"<body[^>]*data-status=\"err\"[^>]*>", dom)
            if body_err or "<title>pose-render-err</title>" in dom:
                detail = re.search(r'data-error="([^"]*)"', dom)
                raise RuntimeError(detail.group(1) if detail else "pose render page error")
            if "<title>pose-render-done</title>" not in dom and 'data-status="done"' not in dom:
                raise RuntimeError("pose render did not finish")
            match = _DATA_URL.search(dom)
            if match is None:
                raise RuntimeError("pose render produced no PNG data URL")
            png = base64.b64decode(re.sub(r"\s+", "", match.group(1)))
            if len(png) < 100 or png[:8] != b"\x89PNG\r\n\x1a\n":
                raise RuntimeError("pose render returned an invalid PNG")
            return png
        finally:
            shutil.rmtree(job, ignore_errors=True)
            shutil.rmtree(chrome_dir, ignore_errors=True)
