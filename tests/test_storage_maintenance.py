"""覆盖共享上传的取消清理与当前、历史音色的保留预览。"""

from __future__ import annotations

import asyncio
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from llm_local_runtime import stage_audio_upload

ROOT = Path(__file__).resolve().parents[1]


class StorageMaintenanceTests(unittest.IsolatedAsyncioTestCase):
    async def test_cancelled_upload_removes_partial_file(self) -> None:
        reading = asyncio.Event()

        class PendingUpload:
            filename = "audio.wav"
            content_type = "audio/wav"

            async def read(self, size: int) -> bytes:
                reading.set()
                await asyncio.Future()
                return b""

        with tempfile.TemporaryDirectory() as directory:
            task = asyncio.create_task(stage_audio_upload(PendingUpload(), directory))
            await reading.wait()
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task
            self.assertEqual(list(Path(directory).iterdir()), [])

    def test_retention_preview_lists_only_current_and_legacy_voicedesign(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            timbre_dir = Path(directory) / "timbre"
            timbre_dir.mkdir()
            names = (
                "qwen3-tts-voicedesign-test.wav",
                "qwen_voicedesign_test.wav",
                "reference.wav",
            )
            for name in names:
                (timbre_dir / name).write_bytes(b"fixture")
            with patch.dict(
                "os.environ",
                {
                    "STORAGE_DIR": directory,
                    "TIMBRE_STORAGE_DIR": str(timbre_dir),
                    "STORAGE_RETENTION_HOURS": "0",
                    "STORAGE_RETENTION_MAX_BYTES": "1",
                },
            ):
                result = subprocess.run(
                    [sys.executable, str(ROOT / "main/storage_maintenance.py")],
                    capture_output=True,
                    text=True,
                    check=True,
                )
            for name in names[:2]:
                self.assertIn(name, result.stdout)
            self.assertNotIn(names[2], result.stdout)
            self.assertCountEqual([path.name for path in timbre_dir.iterdir()], names)
