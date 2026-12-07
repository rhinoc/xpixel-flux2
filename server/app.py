"""Minimal zero-framework HTTP JSON inference server for XPixel FLUX.2."""
from __future__ import annotations

import argparse
import base64
import io
import json
import pathlib
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from PIL import Image


def main() -> None:
    ap = argparse.ArgumentParser(description="Run local HTTP API server for XPixel FLUX.2.")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=7870)
    ap.add_argument("--backend", choices=("auto", "torch", "mlx"), default="auto")
    ap.add_argument("--hf-repo", default="rhinoc/xpixel-flux2")
    ap.add_argument("--lora", type=pathlib.Path, default=None)
    ap.add_argument("--prompt-cache", type=pathlib.Path, default=None)
    ap.add_argument("--mlx-weights", type=pathlib.Path, default=None)
    ap.add_argument("--local-files-only", action="store_true")
    args = ap.parse_args()

    from xpixel.cli import _pick_backend

    backend = _pick_backend(args.backend)
    if backend == "mlx":
        from xpixel.pipeline_mlx import XPixelMLXPipeline

        pipe = XPixelMLXPipeline(
            hf_repo=args.hf_repo,
            quantized_mlx_path=args.mlx_weights,
            lora_path=args.lora,
            prompt_cache_path=args.prompt_cache,
            local_files_only=args.local_files_only,
        )
    else:
        from xpixel.pipeline_torch import XPixelTorchPipeline

        pipe = XPixelTorchPipeline(
            hf_repo=args.hf_repo,
            lora_path=args.lora,
            prompt_cache_path=args.prompt_cache,
            local_files_only=args.local_files_only,
        )

    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def _send(self, obj: dict, status: int = 200) -> None:
            data = json.dumps(obj).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self) -> None:
            if self.path == "/healthz":
                self._send({"ok": True, "backend": backend})
            else:
                self._send({"error": "not found"}, 404)

        def do_POST(self) -> None:
            if self.path != "/pixelate":
                self._send({"error": "not found"}, 404)
                return
            try:
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))).decode("utf-8"))
                raw = body["image_b64"].split(",", 1)[-1]
                im = Image.open(io.BytesIO(base64.b64decode(raw))).convert("RGBA")
                with lock:
                    res = pipe.pixelate(
                        im,
                        target_long=int(body.get("target_long", 64)),
                        outline_mode=int(body.get("outline_mode", 2)),
                        transparent=str(body.get("transparent", "auto")),
                        pixel_perfect=bool(body.get("pixel_perfect", False)),
                        seed=int(body.get("seed", 42)),
                    )
                buf = io.BytesIO()
                res.image.save(buf, format="PNG")
                self._send({
                    "ok": True,
                    "image_b64": "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii"),
                    "grid_w": res.grid_w,
                    "grid_h": res.grid_h,
                    "scale": res.scale,
                    "is_sbs": res.is_sbs,
                    "purity_rgb": res.purity_rgb,
                    "purity_alpha": res.purity_alpha,
                    "elapsed_sec": res.elapsed_sec,
                })
            except Exception as exc:
                self._send({"ok": False, "error": str(exc)}, 500)

    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"[xpixel-server] Listening on http://{args.host}:{args.port} (backend={backend})", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
