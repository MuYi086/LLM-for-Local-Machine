"""使用标准库向私有 LocalAI 发送流式 multipart 请求。"""

from __future__ import annotations

import http.client
import io
import json
import mimetypes
import re
import time
from collections.abc import Iterable
from contextlib import closing
from pathlib import Path
from typing import BinaryIO
from urllib.parse import unquote, urlsplit

from .config import GatewayConfig
from .errors import LocalAIRequestError, LocalAIUnavailableError

_MAX_ERROR_CHARS = 2_000
_MAX_JSON_BYTES = 16 * 1024 * 1024
_MAX_AUDIO_BYTES = 512 * 1024 * 1024
_STEM_NAME_RE = re.compile(r"^[^/\\\x00-\x1f\x7f]{1,96}$")


class LocalAIClient:
    """LocalAI OpenAI-compatible API 与 backend 生命周期客户端。"""

    def __init__(self, config: GatewayConfig) -> None:
        self._config = config
        parsed = urlsplit(config.base_url)
        self._host = parsed.hostname or "127.0.0.1"
        self._port = parsed.port or 80
        self._base_path = parsed.path.rstrip("/")
        self._headers = {"Accept": "application/json"}
        if config.api_key:
            self._headers["Authorization"] = f"Bearer {config.api_key}"

    def design_voice(
        self,
        *,
        text: str,
        instruction: str,
        language: str | None,
        max_new_tokens: int,
        top_p: float | None,
        temperature: float | None,
        seed: int | None = None,
    ) -> tuple[bytes, float]:
        """用 LocalAI Qwen3 VoiceDesign 模型根据指令生成单段语音。"""
        params = {"max_tokens": str(max_new_tokens)}
        if seed is not None:
            params["seed"] = str(seed)
        if top_p is not None:
            params["top_p"] = str(top_p)
        if temperature is not None:
            params["temperature"] = str(temperature)
        request_body: dict[str, object] = {
            "model": self._config.model,
            "input": text,
            "instructions": instruction,
            "response_format": "wav",
            "params": params,
        }
        if language:
            request_body["language"] = language
        return self._post_speech(request_body)

    def _post_speech(self, request_body: dict[str, object]) -> tuple[bytes, float]:
        """发送 TTS JSON 请求并检查大小受限的 RIFF/WAVE 响应。"""

        started = time.perf_counter()
        response = self._request(
            "POST",
            "/v1/audio/speech",
            body=json.dumps(request_body, ensure_ascii=False, separators=(",", ":")).encode(),
            headers={**self._headers, "Content-Type": "application/json"},
            timeout=self._config.request_timeout,
            response_limit=_MAX_AUDIO_BYTES,
            expect_json=False,
        )
        elapsed = time.perf_counter() - started
        if not isinstance(response, tuple) or len(response) != 2:
            raise LocalAIRequestError("LocalAI TTS 响应格式无效。")
        audio_bytes, content_type = response
        if not isinstance(audio_bytes, bytes) or len(audio_bytes) < 12:
            raise LocalAIRequestError("LocalAI TTS 未返回有效 WAV 音频。")
        if audio_bytes[:4] != b"RIFF" or audio_bytes[8:12] != b"WAVE":
            raise LocalAIRequestError("LocalAI TTS 响应不是 RIFF/WAVE 音频。")
        normalized_type = content_type.split(";", 1)[0].strip().lower()
        if normalized_type not in {"audio/wav", "audio/x-wav", "application/octet-stream"}:
            raise LocalAIRequestError("LocalAI TTS 响应 Content-Type 不是 WAV。")
        return audio_bytes, elapsed

    def synthesize_speech(self, request_body: dict[str, object]) -> bytes:
        """通过 LocalAI speech API 合成并返回 WAV。"""
        audio_bytes, _ = self._post_speech(request_body)
        return audio_bytes

    def transcribe(
        self,
        *,
        filename: str,
        audio_path: Path,
        language: str | None,
        prompt: str | None,
        response_format: str = "json",
        timestamp_granularities: list[str] | None = None,
    ) -> dict[str, object]:
        """将有界上传文件流式转交 LocalAI transcription API。"""
        fields = {"model": self._config.model, "response_format": response_format}
        if language:
            fields["language"] = language
        if prompt:
            fields["prompt"] = prompt
        for index, granularity in enumerate(timestamp_granularities or []):
            field_name = (
                "timestamp_granularities[]" if index == 0 else f"timestamp_granularities[{index}]"
            )
            fields[field_name] = granularity
        result = self._post_multipart(
            "/v1/audio/transcriptions",
            fields=fields,
            files={
                "file": (
                    filename,
                    audio_path,
                    mimetypes.guess_type(filename)[0] or "application/octet-stream",
                )
            },
            expect_json=True,
        )
        if not isinstance(result, dict):
            raise LocalAIRequestError("LocalAI transcription 响应必须是 JSON object。")
        return result

    def generate_sound(self, request_body: dict[str, object]) -> bytes:
        """通过 LocalAI sound-generation API 生成 WAV。"""
        body = json.dumps(request_body, ensure_ascii=False, separators=(",", ":")).encode()
        response = self._request(
            "POST",
            "/v1/sound-generation",
            body=body,
            headers={**self._headers, "Content-Type": "application/json"},
            timeout=self._config.request_timeout,
            response_limit=_MAX_AUDIO_BYTES,
            expect_json=False,
        )
        if not isinstance(response, tuple) or not isinstance(response[0], bytes):
            raise LocalAIRequestError("LocalAI sound-generation 响应格式无效。")
        audio_bytes = response[0]
        if len(audio_bytes) < 12 or audio_bytes[:4] != b"RIFF" or audio_bytes[8:12] != b"WAVE":
            raise LocalAIRequestError("LocalAI sound-generation 未返回 RIFF/WAVE 音频。")
        return audio_bytes

    def transform_audio(
        self,
        *,
        fields: dict[str, str],
        files: dict[str, tuple[str, Path, str]],
    ) -> bytes:
        """流式提交源音频和参考音频，调用 LocalAI audio-transform API。"""
        response = self._post_multipart(
            "/audio/transform",
            fields=fields,
            files=files,
            expect_json=False,
        )
        if not isinstance(response, tuple) or not isinstance(response[0], bytes):
            raise LocalAIRequestError("LocalAI audio-transform 响应格式无效。")
        audio_bytes = response[0]
        if len(audio_bytes) < 12 or audio_bytes[:4] != b"RIFF" or audio_bytes[8:12] != b"WAVE":
            raise LocalAIRequestError("LocalAI audio-transform 未返回 RIFF/WAVE 音频。")
        return audio_bytes

    def transform_audio_stems(
        self,
        *,
        model: str,
        audio_path: Path,
        output_dir: Path,
    ) -> dict[str, Path]:
        """执行一次 LocalAI 分离并下载响应头列出的全部 WAV stem。"""
        response = self._post_multipart(
            "/audio/transform",
            fields={"model": model, "response_format": "wav"},
            files={
                "audio": (
                    audio_path.name,
                    audio_path,
                    mimetypes.guess_type(audio_path.name)[0] or "audio/wav",
                )
            },
            expect_json=False,
            headers_only=True,
        )
        if not isinstance(response, dict):
            raise LocalAIRequestError("LocalAI source-separation 响应格式无效。")
        entries = self._parse_audio_stems(response.get("x-audio-stems"))
        output_dir.mkdir(parents=True, exist_ok=True)
        written: dict[str, Path] = {}
        try:
            for name, request_path in entries:
                destination = output_dir / f"{name}.wav"
                with destination.open("x+b") as output:
                    written[name] = destination
                    self._request(
                        "GET",
                        request_path,
                        timeout=self._config.request_timeout,
                        response_limit=_MAX_AUDIO_BYTES,
                        expect_json=False,
                        output=output,
                    )
                    output.seek(0)
                    header = output.read(12)
                    if header[:4] != b"RIFF" or header[8:12] != b"WAVE":
                        raise LocalAIRequestError(f"LocalAI stem 不是有效 WAV：{name}")
        except BaseException:
            for path in written.values():
                path.unlink(missing_ok=True)
            raise
        return written

    @staticmethod
    def _parse_audio_stems(header_value: str | None) -> list[tuple[str, str]]:
        """限制 LocalAI stem 清单为唯一名称和本机生成音频路径。"""
        if not header_value:
            raise LocalAIRequestError("LocalAI source-separation 响应缺少 X-Audio-Stems。")
        try:
            entries = json.loads(header_value)
        except json.JSONDecodeError as exc:
            raise LocalAIRequestError("LocalAI X-Audio-Stems 不是有效 JSON。") from exc
        if not isinstance(entries, list) or not entries:
            raise LocalAIRequestError("LocalAI X-Audio-Stems 必须包含至少一个分轨。")

        result: list[tuple[str, str]] = []
        seen: set[str] = set()
        for entry in entries:
            if not isinstance(entry, dict):
                raise LocalAIRequestError("LocalAI X-Audio-Stems 条目格式无效。")
            name = entry.get("name")
            url = entry.get("url")
            if (
                not isinstance(name, str)
                or not _STEM_NAME_RE.fullmatch(name)
                or name in {".", ".."}
            ):
                raise LocalAIRequestError("LocalAI stem 名称无效。")
            if name in seen:
                raise LocalAIRequestError(f"LocalAI stem 名称重复：{name}")
            if not isinstance(url, str):
                raise LocalAIRequestError(f"LocalAI stem 路径无效：{name}")
            parsed = urlsplit(url)
            encoded_name = parsed.path.removeprefix("/generated-audio/")
            filename = unquote(encoded_name)
            if (
                parsed.scheme
                or parsed.netloc
                or parsed.query
                or parsed.fragment
                or not parsed.path.startswith("/generated-audio/")
                or not filename
                or filename in {".", ".."}
                or "/" in filename
                or "\\" in filename
                or any(ord(character) < 32 or ord(character) == 127 for character in filename)
            ):
                raise LocalAIRequestError(f"LocalAI stem URL 不属于生成音频路径：{name}")
            seen.add(name)
            result.append((name, parsed.path))
        return result

    def _post_multipart(
        self,
        path: str,
        *,
        fields: dict[str, str],
        files: dict[str, tuple[str, Path, str]],
        expect_json: bool,
        headers_only: bool = False,
    ) -> object:
        """以固定 Content-Length 分块发送 multipart，避免复制整段输入音频。"""
        boundary = f"llm-local-{time.time_ns():x}"
        body_parts: list[bytes | Path] = []
        for name, value in fields.items():
            body_parts.extend(
                (
                    f"--{boundary}\r\n".encode(),
                    f'Content-Disposition: form-data; name="{name}"\r\n\r\n'.encode(),
                    value.encode("utf-8"),
                    b"\r\n",
                )
            )
        for name, (filename, file_path, content_type) in files.items():
            safe_filename = Path(filename).name.replace('"', "")
            if any(character in name + safe_filename for character in "\r\n"):
                raise LocalAIRequestError("multipart 字段名或文件名含有无效换行。")
            body_parts.extend(
                (
                    f"--{boundary}\r\n".encode(),
                    (
                        f'Content-Disposition: form-data; name="{name}"; '
                        f'filename="{safe_filename}"\r\n'
                    ).encode(),
                    f"Content-Type: {content_type}\r\n\r\n".encode(),
                    file_path,
                    b"\r\n",
                )
            )
        body_parts.append(f"--{boundary}--\r\n".encode())
        content_length = sum(
            part.stat().st_size if isinstance(part, Path) else len(part) for part in body_parts
        )

        def iter_body() -> Iterable[bytes]:
            for part in body_parts:
                if isinstance(part, bytes):
                    yield part
                    continue
                with part.open("rb") as audio_file:
                    while chunk := audio_file.read(64 * 1024):
                        yield chunk

        return self._request(
            "POST",
            path,
            body=iter_body(),
            headers={
                **self._headers,
                "Content-Type": f"multipart/form-data; boundary={boundary}",
                "Content-Length": str(content_length),
            },
            timeout=self._config.request_timeout,
            response_limit=_MAX_JSON_BYTES if expect_json else _MAX_AUDIO_BYTES,
            expect_json=expect_json,
            headers_only=headers_only,
        )

    def shutdown_model(self) -> None:
        """调用 LocalAI backend/shutdown 并要求得到停止确认。"""
        body = json.dumps({"model": self._config.model}, separators=(",", ":")).encode()
        self._request(
            "POST",
            "/backend/shutdown",
            body=body,
            headers={**self._headers, "Content-Type": "application/json"},
            timeout=self._config.cleanup_timeout,
        )

    def health(self) -> bool:
        """查询 LocalAI 健康端点，不触发模型加载。"""
        try:
            self._request("GET", "/readyz", timeout=self._config.connect_timeout)
        except (LocalAIRequestError, LocalAIUnavailableError):
            return False
        return True

    def model_ready(self) -> bool:
        """确认 OpenAI 模型目录中已注册所选模型，但不加载模型。"""
        try:
            payload = self._request("GET", "/v1/models", timeout=self._config.connect_timeout)
        except (LocalAIRequestError, LocalAIUnavailableError):
            return False
        if not isinstance(payload, dict):
            return False
        models = payload.get("data")
        if not isinstance(models, list):
            return False
        return any(
            isinstance(item, dict)
            and (item.get("id") == self._config.model or item.get("name") == self._config.model)
            for item in models
        )

    def _request(
        self,
        method: str,
        path: str,
        *,
        timeout: float,
        body: bytes | Iterable[bytes] | None = None,
        headers: dict[str, str] | None = None,
        response_limit: int = _MAX_JSON_BYTES,
        expect_json: bool = True,
        headers_only: bool = False,
        output: BinaryIO | None = None,
    ) -> object:
        """执行有界 HTTP 请求并限制 JSON 或音频响应大小。"""
        connection = http.client.HTTPConnection(
            self._host,
            self._port,
            timeout=min(self._config.connect_timeout, timeout),
        )
        request_path = f"{self._base_path}{path}" or path
        deadline = time.monotonic() + timeout

        def set_remaining_timeout() -> None:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise LocalAIUnavailableError("LocalAI 请求超过总超时。")
            if connection.sock is not None:
                connection.sock.settimeout(remaining)

        request_body = body
        if body is not None and not isinstance(body, bytes):

            def bounded_body() -> Iterable[bytes]:
                for chunk in body:
                    set_remaining_timeout()
                    yield chunk

            request_body = bounded_body()

        with closing(connection):
            try:
                connection.connect()
                set_remaining_timeout()
                connection.request(
                    method,
                    request_path,
                    body=request_body,
                    headers=headers or self._headers,
                )
                set_remaining_timeout()
                response = connection.getresponse()
            except (OSError, http.client.HTTPException) as exc:
                raise LocalAIUnavailableError("LocalAI 请求失败或超时。") from exc

            success = 200 <= response.status < 300
            buffer = io.BytesIO()
            received = 0
            while True:
                try:
                    set_remaining_timeout()
                    chunk = response.read1(min(64 * 1024, response_limit + 1 - received))
                except (OSError, http.client.HTTPException) as exc:
                    raise LocalAIUnavailableError("LocalAI 请求失败或超时。") from exc
                if not chunk:
                    break
                received += len(chunk)
                if received > response_limit:
                    raise LocalAIRequestError(
                        f"LocalAI 响应超过 {response_limit // (1024 * 1024)} MiB 上限。"
                    )
                if not success:
                    # UTF-8 每个字符最多占 4 字节，剩余正文只计入响应大小。
                    remaining = 4 * _MAX_ERROR_CHARS - buffer.tell()
                    if remaining > 0:
                        buffer.write(chunk[:remaining])
                elif output is not None:
                    output.write(chunk)
                elif not headers_only:
                    buffer.write(chunk)

        response_body = buffer.getvalue()
        if not success:
            detail = response_body.decode("utf-8", errors="replace")[:_MAX_ERROR_CHARS]
            raise LocalAIRequestError(f"LocalAI HTTP {response.status}: {detail}")
        if headers_only:
            return {key.lower(): value for key, value in response.getheaders()}
        if output is not None:
            return None
        if not expect_json:
            return response_body, response.getheader("Content-Type", "")
        if not response_body:
            return {}
        try:
            return json.loads(response_body)
        except json.JSONDecodeError:
            return response_body.decode("utf-8", errors="replace")
