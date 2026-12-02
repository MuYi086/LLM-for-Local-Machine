"""验证控制面只暴露仍维护的音频处理路由。"""

from __future__ import annotations

import importlib.util
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
_TEST_STORAGE = tempfile.TemporaryDirectory()
os.environ["STORAGE_DIR"] = _TEST_STORAGE.name
os.environ["RUNTIME_CACHE_DIR"] = str(Path(_TEST_STORAGE.name) / ".cache/runtime")
sys.path[:0] = [str(ROOT / "main"), str(ROOT / "llm_local_runtime/src")]

_SPEC = importlib.util.spec_from_file_location("control_plane_entry", ROOT / "main/main.py")
assert _SPEC and _SPEC.loader
_CONTROL_PLANE = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = _CONTROL_PLANE
_SPEC.loader.exec_module(_CONTROL_PLANE)


class ControlPlaneContractTests(unittest.TestCase):
    def test_clone_reference_routes_are_not_available(self) -> None:
        client = TestClient(_CONTROL_PLANE.app)
        self.addCleanup(client.close)

        self.assertEqual(client.post("/v1/upload_audio").status_code, 404)
        self.assertEqual(client.get("/v1/check/audio?file_name=voice.wav").status_code, 404)

    def test_active_export_and_spatial_routes_remain_registered(self) -> None:
        paths = _CONTROL_PLANE.app.openapi()["paths"]

        self.assertIn("/v1/audio/export", paths)
        self.assertIn("/v1/audio/spatial/render", paths)
        self.assertIn("/v1/audio/spatial/render/progress/{job_id}", paths)
        self.assertNotIn("/v1/upload_audio", paths)
        self.assertNotIn("/v1/check/audio", paths)

    def test_spatial_render_accepts_manifest_above_default_multipart_limit(self) -> None:
        points = [{"time_seconds": index / 100, "position_m": [1, 0, 0]} for index in range(1024)]
        source = {
            "kind": "sfx",
            "asset_id": "sample",
            "asset_filename": "sample.wav",
            "start_ms": 0,
            "duration_ms": 11_000,
            "spatial": {"trajectory": {"type": "waypoints", "points": points}},
        }
        manifest = {
            "timeline_duration_ms": 11_000,
            "sources": [dict(source, id=f"object-{index}") for index in range(24)],
        }
        with (
            TestClient(_CONTROL_PLANE.app) as client,
            patch.object(_CONTROL_PLANE.steam_audio_processor, "render") as render,
        ):
            output = Path(_TEST_STORAGE.name) / "rendered.wav"
            output.write_bytes(b"rendered")
            render.return_value.path = output
            render.return_value.media_type = "audio/wav"
            render.return_value.download_name = "rendered.wav"
            body = json.dumps(manifest)
            data = {"manifest": body}
            files = {"assets": ("sample.wav", b"fixture.wav", "audio/wav")}
            response = client.post("/v1/audio/spatial/render", data=data, files=files)
            self.assertEqual(response.status_code, 200, response.text)
            with patch.object(
                _CONTROL_PLANE, "STEAM_AUDIO_RENDER_MAX_MANIFEST_BYTES", len(body) - 1
            ):
                oversized = client.post("/v1/audio/spatial/render", data=data, files=files)
            self.assertEqual(oversized.status_code, 413, oversized.text)
            render.assert_called_once()


if __name__ == "__main__":
    unittest.main()
