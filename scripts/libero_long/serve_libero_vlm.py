"""Dedicated-GPU localhost HTTP microservice and client for live LIBERO-10 VLM verification.

Allows the MuJoCo + LeRobot VLA simulator (``robocerebra-pi0`` conda env on GPU 0)
to query a live zero-shot ``Qwen3-VL-8B`` / ``Qwen3-VL-4B`` scorer running in its own
isolated environment (``xiaomi_robotics_1_robocasa365`` on GPU 1) with zero GPU
contention and ~40 ms single-query latency over localhost.

Endpoints:
  - ``GET  /health`` -> ``{"status": "ok", "model_dir": ..., "device": ...}``
  - ``POST /score``  -> request JSON:
        ``{"table_img_b64": "...", "wrist_img_b64": "...", "questions": ["...", ...]}``
      response JSON:
        ``{"logit_yes": [...], "logit_no": [...], "logit_unk": [...], "server_infer_ms": 41.2}``
"""

from __future__ import annotations

import argparse
import base64
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
from pathlib import Path
import threading
import time
from typing import Any
from urllib import error as url_error
from urllib import request as url_request

import numpy as np
from PIL import Image

from .extract_libero_vlm_scores import DEFAULT_QWEN3_VL_DIR, LIBERO_ANSWER_INSTRUCTION, load_libero_2cam_vlm_scorer


def encode_pil_to_b64(img: Image.Image, *, fmt: str = "PNG") -> str:
    """Encode an RGB PIL image to base64 (lossless PNG by default)."""
    buf = io.BytesIO()
    if fmt.upper() in ("JPG", "JPEG"):
        img.convert("RGB").save(buf, format="JPEG", quality=95)
    else:
        img.convert("RGB").save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def decode_b64_to_pil(payload_b64: str) -> Image.Image:
    """Decode a base64-encoded PNG/JPEG image into an RGB PIL image."""
    raw = base64.b64decode(payload_b64.encode("ascii"))
    with Image.open(io.BytesIO(raw)) as im:
        return im.convert("RGB").copy()


def create_vlm_http_server(
    scorer: Any,
    *,
    host: str = "127.0.0.1",
    port: int = 18420,
    model_dir: str = "",
) -> ThreadingHTTPServer:
    """Build a thread-safe localhost HTTP server wrapping any ``score_batch`` VLM scorer."""
    infer_lock = threading.Lock()
    device_str = str(getattr(scorer, "device", "unknown"))
    req_counter = {"n_requests": 0, "n_queries": 0}

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return  # silence per-request stderr spam during live rollouts

        def _send_json(self, code: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:  # noqa: N802
            if self.path.rstrip("/") == "/health":
                self._send_json(
                    200,
                    {
                        "status": "ok",
                        "model_dir": str(model_dir),
                        "device": device_str,
                        "n_requests": int(req_counter["n_requests"]),
                        "n_queries": int(req_counter["n_queries"]),
                    },
                )
            else:
                self._send_json(404, {"error": f"Unknown endpoint: {self.path}"})

        def do_POST(self) -> None:  # noqa: N802
            if self.path.rstrip("/") != "/score":
                self._send_json(404, {"error": f"Unknown endpoint: {self.path}"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length)
                data = json.loads(raw.decode("utf-8"))
                table_im = decode_b64_to_pil(data["table_img_b64"])
                wrist_im = decode_b64_to_pil(data["wrist_img_b64"])
                questions = [str(q) for q in (data.get("questions") or [])]
                if not questions:
                    self._send_json(
                        200,
                        {"logit_yes": [], "logit_no": [], "logit_unk": [], "server_infer_ms": 0.0},
                    )
                    return

                items = [((table_im, wrist_im), q) for q in questions]
                t0 = time.perf_counter()
                with infer_lock:
                    ly, ln, lu = scorer.score_batch(items, batch_size=len(items))
                    req_counter["n_requests"] += 1
                    req_counter["n_queries"] += len(items)
                infer_ms = (time.perf_counter() - t0) * 1000.0
                self._send_json(
                    200,
                    {
                        "logit_yes": [float(x) for x in ly],
                        "logit_no": [float(x) for x in ln],
                        "logit_unk": [float(x) for x in lu],
                        "server_infer_ms": round(infer_ms, 3),
                    },
                )
            except Exception as exc:
                self._send_json(500, {"error": f"{type(exc).__name__}: {exc}"})

    return ThreadingHTTPServer((host, int(port)), _Handler)


class LiberoVLMHTTPClient:
    """Drop-in ``score_batch`` client communicating with ``serve_libero_vlm.py`` over localhost."""

    def __init__(self, base_url: str, *, timeout: float = 60.0, image_format: str = "PNG"):
        self.base_url = str(base_url).rstrip("/")
        self.timeout = float(timeout)
        self.image_format = str(image_format).upper()
        # Explicitly disable HTTP proxies for localhost microservice calls (cluster shells often set http_proxy)
        self._opener = url_request.build_opener(url_request.ProxyHandler({}))
        self.last_server_infer_ms: float = 0.0
        self.last_rtt_ms: float = 0.0

    def health(self) -> dict[str, Any]:
        req = url_request.Request(f"{self.base_url}/health", method="GET")
        with self._opener.open(req, timeout=self.timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def score_views(
        self,
        table_im: Image.Image,
        wrist_im: Image.Image,
        questions: list[str],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if not questions:
            empty = np.zeros((0,), dtype=np.float32)
            self.last_server_infer_ms = 0.0
            self.last_rtt_ms = 0.0
            return empty, empty, empty

        payload = json.dumps(
            {
                "table_img_b64": encode_pil_to_b64(table_im, fmt=self.image_format),
                "wrist_img_b64": encode_pil_to_b64(wrist_im, fmt=self.image_format),
                "questions": list(questions),
            }
        ).encode("utf-8")
        req = url_request.Request(
            f"{self.base_url}/score",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        t0 = time.perf_counter()
        try:
            with self._opener.open(req, timeout=self.timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except url_error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"VLM HTTP server error {exc.code}: {body}") from exc
        self.last_rtt_ms = (time.perf_counter() - t0) * 1000.0
        self.last_server_infer_ms = float(data.get("server_infer_ms", 0.0))
        return (
            np.asarray(data["logit_yes"], dtype=np.float32),
            np.asarray(data["logit_no"], dtype=np.float32),
            np.asarray(data["logit_unk"], dtype=np.float32),
        )

    def score_batch(
        self,
        items: list[tuple[tuple[Image.Image, Image.Image], str]],
        batch_size: int = 16,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compatible with ``Qwen3VLTernaryScorer.score_batch``; groups shared frames into 1 HTTP call."""
        if not items:
            empty = np.zeros((0,), dtype=np.float32)
            return empty, empty, empty
        # Common online case: all questions share the exact same (table_im, wrist_im) frames
        first_t, first_w = items[0][0]
        if all(views[0] is first_t and views[1] is first_w for views, _ in items):
            return self.score_views(first_t, first_w, [q for _, q in items])

        ly_all, ln_all, lu_all = [], [], []
        for views, q in items:
            ly, ln, lu = self.score_views(views[0], views[1], [q])
            ly_all.append(float(ly[0]))
            ln_all.append(float(ln[0]))
            lu_all.append(float(lu[0]))
        return (
            np.asarray(ly_all, dtype=np.float32),
            np.asarray(ln_all, dtype=np.float32),
            np.asarray(lu_all, dtype=np.float32),
        )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=Path(DEFAULT_QWEN3_VL_DIR))
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18420)
    parser.add_argument("--max-pixels", type=int, default=256 * 256)
    args = parser.parse_args(argv)

    t0 = time.time()
    print(f"Loading LIBERO 2-cam VLM scorer from {args.model_dir} ...", flush=True)
    scorer = load_libero_2cam_vlm_scorer(args.model_dir, max_pixels=int(args.max_pixels))

    # Warmup forward pass before opening HTTP port so first live query has steady-state latency
    dummy = Image.fromarray(np.zeros((256, 256, 3), dtype=np.uint8))
    ly, ln, lu = scorer.score_batch(
        [((dummy, dummy), f"Is the mug on the plate?\n{LIBERO_ANSWER_INSTRUCTION}")],
        batch_size=1,
    )
    if not (np.isfinite(ly[0]) and np.isfinite(ln[0]) and np.isfinite(lu[0])):
        raise RuntimeError(f"Non-finite warmup logits: {(ly, ln, lu)}")

    server = create_vlm_http_server(
        scorer, host=str(args.host), port=int(args.port), model_dir=str(args.model_dir)
    )
    print(
        f"LIBERO VLM server listening on http://{args.host}:{args.port} "
        f"(loaded & warmed up in {time.time() - t0:.1f}s)",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("Shutting down LIBERO VLM server.", flush=True)
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
