"""Zero-dependency local HTTP server for interactive .aff / .ogg 3D hand analysis preview."""

from __future__ import annotations

import json
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from aff_hand_analyzer.models import DeviceProfile, PlayerStrategy
from aff_hand_analyzer.parser import parse_aff
from aff_hand_analyzer.visualizer import _build_3d_payload, render_handing_html, render_preview_app_html

MAX_REQUEST_BYTES = 10 * 1024 * 1024  # 10 MB


def _make_handler(initial_html_bytes: bytes) -> type[BaseHTTPRequestHandler]:
    class _PreviewHandler(BaseHTTPRequestHandler):
        def _send_cors_headers(self) -> None:
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")

        def _send_json(self, status: int, body: dict[str, Any]) -> None:
            raw = json.dumps(body, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self._send_cors_headers()
            self.end_headers()
            self.wfile.write(raw)

        def do_OPTIONS(self) -> None:  # noqa: N802
            if self.path.split("?", 1)[0] == "/api/analyze":
                self.send_response(204)
                self._send_cors_headers()
                self.end_headers()
                return
            self.send_response(404)
            self.end_headers()

        def do_GET(self) -> None:  # noqa: N802
            path = self.path.split("?", 1)[0]
            if path in ("/", "/index.html"):
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(initial_html_bytes)))
                self.end_headers()
                self.wfile.write(initial_html_bytes)
                return
            if path == "/api/health":
                self._send_json(
                    200,
                    {
                        "ok": True,
                        "strategies": [s.value for s in PlayerStrategy],
                    },
                )
                return
            self._send_json(404, {"error": f"Unknown endpoint: {path}"})

        def do_POST(self) -> None:  # noqa: N802
            path = self.path.split("?", 1)[0]
            if path != "/api/analyze":
                self._send_json(404, {"error": f"Unknown endpoint: {path}"})
                return
            try:
                content_len = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                self._send_json(400, {"error": "Invalid Content-Length header"})
                return
            if content_len <= 0 or content_len > MAX_REQUEST_BYTES:
                self._send_json(400, {"error": "Request body size must be between 1 byte and 10 MB"})
                return
            try:
                req_data = json.loads(self.rfile.read(content_len).decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                self._send_json(400, {"error": f"Invalid JSON payload: {exc}"})
                return
            if not isinstance(req_data, dict):
                self._send_json(400, {"error": "JSON payload must be an object"})
                return

            aff_text = req_data.get("aff_text")
            if not isinstance(aff_text, str) or not aff_text.strip():
                self._send_json(400, {"error": "Missing or empty 'aff_text' field"})
                return
            filename = req_data.get("filename")
            chart_id = Path(str(filename)).stem if filename else "uploaded_chart"
            device_raw = str(req_data.get("device") or DeviceProfile.TABLET_INDEX.value).lower()
            try:
                device = DeviceProfile(device_raw)
            except ValueError:
                self._send_json(400, {"error": f"Unsupported device profile: {device_raw}"})
                return
            enable_suggestions = bool(req_data.get("enable_suggestions", True))

            try:
                from aff_hand_analyzer import analyze_aff

                chart = parse_aff(aff_text)
                report = analyze_aff(
                    chart,
                    chart_id=chart_id,
                    mode="both",
                    device=device,
                    enable_suggestions=enable_suggestions,
                    compute_all_player_strategies=True,
                )
                payload = _build_3d_payload(chart, report)
            except Exception as exc:  # noqa: BLE001
                self._send_json(400, {"error": f"Failed to analyze chart: {exc}"})
                return

            self._send_json(200, payload)

        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            del format, args

    return _PreviewHandler


def create_preview_server(
    host: str = "127.0.0.1",
    port: int = 8765,
    initial_aff: Path | None = None,
) -> ThreadingHTTPServer:
    """Create a ThreadingHTTPServer serving the interactive 3D preview UI and /api/analyze."""
    if initial_aff is not None:
        from aff_hand_analyzer import analyze_aff

        chart = parse_aff(initial_aff)
        report = analyze_aff(
            chart,
            chart_id=initial_aff.stem,
            mode="both",
            device=DeviceProfile.TABLET_INDEX,
            compute_all_player_strategies=True,
        )
        html = render_handing_html(chart, report)
    else:
        html = render_preview_app_html()
    return ThreadingHTTPServer((host, port), _make_handler(html.encode("utf-8")))


def run_preview_server(
    host: str = "127.0.0.1",
    port: int = 8765,
    initial_aff: Path | None = None,
    open_browser: bool = True,
) -> None:
    """Start the local preview HTTP server and optionally open the browser."""
    server = create_preview_server(host=host, port=port, initial_aff=initial_aff)
    actual_host, actual_port = server.server_address[:2]
    url = f"http://{actual_host}:{actual_port}/"
    print(f"ArcCreate 手序分析預覽服務已啟動：{url}")
    print("直接拖曳 .aff 與 .ogg / .mp3 / .wav 到瀏覽器即可分析與對音播放（按 Ctrl+C 結束）。")
    if open_browser:
        try:
            webbrowser.open(url)
        except Exception:  # noqa: BLE001
            pass
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
