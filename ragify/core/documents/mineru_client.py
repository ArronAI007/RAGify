"""MinerU 自建解析服务（v1 Tasks API）客户端。

流程：创建解析任务 -> 上传文件 -> 轮询任务状态 -> 下载结果 ZIP -> 提取 markdown。
"""

from __future__ import annotations

import hashlib
import io
import zipfile
from pathlib import Path
from typing import Any, Optional
from urllib.parse import quote, urljoin, urlparse

import httpx

_TERMINAL_STATUSES = {"completed", "partial", "failed", "canceled"}
_REDIRECT_STATUSES = {301, 302, 303, 307, 308}
_MAX_REDIRECTS = 6


class MinerUError(RuntimeError):
    """MinerU 解析服务调用失败。"""


def _origin(url: str) -> tuple[str, str, int]:
    parsed = urlparse(url)
    default_port = 443 if parsed.scheme == "https" else 80
    return parsed.scheme, parsed.hostname or "", parsed.port or default_port


class MinerUClient:
    """调用自建 MinerU HTTP 服务解析 PDF 的客户端。

    Args:
        api_url: MinerU 服务地址，如 ``http://localhost:8080``
        api_key: 可选 API Key（Bearer 认证），仅发送给同源地址
        timeout: 单次请求超时与整体任务等待超时（秒）
        poll_interval: 轮询任务状态的间隔（秒）
        transport: 可选的 httpx 传输层，用于测试注入 MockTransport
    """

    def __init__(
        self,
        api_url: str,
        api_key: Optional[str] = None,
        timeout: float = 300.0,
        poll_interval: float = 1.0,
        transport: Optional[httpx.BaseTransport] = None,
    ) -> None:
        url = (api_url or "").strip().rstrip("/")
        if not url:
            raise ValueError("MinerU API 地址不能为空")
        self.api_url = url
        self.api_key = (api_key or "").strip() or None
        self.timeout = float(timeout)
        self.poll_interval = float(poll_interval)
        self.transport = transport

    def _auth_headers(self, url: str) -> dict[str, str]:
        """仅在请求目标与配置的 API 同源时附带 Authorization。"""
        if self.api_key and _origin(url) == _origin(self.api_url):
            return {"Authorization": f"Bearer {self.api_key}"}
        return {}

    def _check_json(self, response: httpx.Response, action: str) -> dict[str, Any]:
        try:
            payload = response.json()
        except ValueError:
            payload = None
        if response.status_code >= 400:
            detail = ""
            if isinstance(payload, dict):
                error = payload.get("error")
                if isinstance(error, dict):
                    detail = error.get("message") or error.get("code") or ""
                detail = detail or payload.get("detail") or payload.get("message") or ""
            raise MinerUError(
                f"MinerU {action}失败（HTTP {response.status_code}）: {detail or response.text[:300]}"
            )
        if not isinstance(payload, dict):
            raise MinerUError(f"MinerU {action}返回了非 JSON 对象响应")
        return payload

    @staticmethod
    def _pick_file(task: dict[str, Any]) -> dict[str, Any]:
        files = task.get("files")
        if not isinstance(files, list) or not files or not isinstance(files[0], dict):
            raise MinerUError("MinerU 任务响应缺少 files 字段")
        return files[0]

    @staticmethod
    def _terminal_error_message(task: dict[str, Any]) -> str:
        error = task.get("error")
        if isinstance(error, dict):
            return str(error.get("message") or error.get("code") or task.get("status"))
        return f"MinerU 任务结束状态: {task.get('status')}"

    def _create_task(self, client: httpx.Client, file_path: Path) -> dict[str, Any]:
        size = file_path.stat().st_size
        if size <= 0:
            raise MinerUError(f"PDF 文件为空: {file_path}")
        sha256sum = hashlib.sha256(file_path.read_bytes()).hexdigest()
        payload = {
            "files": [
                {
                    "file_name": file_path.name,
                    "bytes": size,
                    "sha256sum": sha256sum,
                }
            ],
            "output_formats": ["default"],
        }
        response = client.post(
            f"{self.api_url}/v1/tasks",
            json=payload,
            headers=self._auth_headers(self.api_url),
        )
        task = self._check_json(response, "创建任务")
        if not isinstance(task.get("task_id"), str) or not task["task_id"]:
            raise MinerUError("MinerU 创建任务响应缺少 task_id")
        return task

    def _upload_if_needed(self, client: httpx.Client, task: dict[str, Any], file_path: Path) -> None:
        item = self._pick_file(task)
        if item.get("status") != "waiting-file":
            return
        upload = item.get("upload")
        if not isinstance(upload, dict) or not upload.get("url"):
            raise MinerUError("MinerU 任务缺少上传地址")
        url = urljoin(self.api_url + "/", upload["url"])
        headers = dict(upload.get("headers") or {})
        headers.update(self._auth_headers(url))
        headers["content-length"] = str(file_path.stat().st_size)
        response = client.put(url, content=file_path.read_bytes(), headers=headers)
        if response.status_code >= 400:
            self._check_json(response, "上传文件")

    def _poll_task(
        self, client: httpx.Client, task: dict[str, Any], deadline: float
    ) -> dict[str, Any]:
        task_id = task["task_id"]
        status_url = f"{self.api_url}/v1/tasks/{quote(task_id, safe='')}"
        status = str(task.get("status") or "")
        while status not in _TERMINAL_STATUSES:
            if time_monotonic() >= deadline:
                raise MinerUError(f"MinerU 解析超时（task_id={task_id}）")
            time_sleep(self.poll_interval)
            response = client.get(status_url, headers=self._auth_headers(status_url))
            task = self._check_json(response, "查询任务")
            status = str(task.get("status") or "")
        return task

    def _download_result(self, client: httpx.Client, result_url: str) -> bytes:
        url = urljoin(self.api_url + "/", result_url)
        for _ in range(_MAX_REDIRECTS):
            response = client.get(url, headers=self._auth_headers(url))
            if response.status_code in _REDIRECT_STATUSES:
                location = response.headers.get("location")
                if not location:
                    raise MinerUError("MinerU 结果下载重定向缺少 Location")
                url = urljoin(url, location)
                continue
            if response.status_code >= 400:
                raise MinerUError(f"MinerU 结果下载失败（HTTP {response.status_code}）")
            return response.content
        raise MinerUError("MinerU 结果下载重定向次数过多")

    def _extract_markdown_from_zip(self, archive: zipfile.ZipFile) -> str:
        names = archive.namelist()
        if "markdown.md" in names:
            member = "markdown.md"
        else:
            candidates = sorted(n for n in names if n.lower().endswith(".md"))
            if not candidates:
                raise MinerUError("MinerU 结果包中没有 markdown 文件")
            member = candidates[0]
        content = archive.read(member).decode("utf-8", errors="replace").strip()
        if not content:
            raise MinerUError("MinerU 解析结果 markdown 为空")
        return content

    def parse_pdf(self, file_path: str | Path) -> str:
        """调用 MinerU 解析 PDF 并返回 markdown 文本。

        Args:
            file_path: 本地 PDF 文件路径

        Returns:
            MinerU 输出的 markdown 文本

        Raises:
            FileNotFoundError: PDF 文件不存在
            MinerUError: 任务创建/上传/解析/下载任一步骤失败
        """
        path = Path(file_path)
        if not path.is_file():
            raise FileNotFoundError(f"PDF 文件不存在: {file_path}")
        timeout = httpx.Timeout(self.timeout, connect=30.0)
        with httpx.Client(timeout=timeout, transport=self.transport, follow_redirects=False) as client:
            task = self._create_task(client, path)
            self._upload_if_needed(client, task, path)
            deadline = time_monotonic() + self.timeout
            task = self._poll_task(client, task, deadline)
            if task.get("status") in {"failed", "canceled"}:
                raise MinerUError(f"MinerU 解析失败: {self._terminal_error_message(task)}")
            item = self._pick_file(task)
            if item.get("status") != "completed":
                raise MinerUError(f"MinerU 文件解析未完成: {item.get('status')}")
            result_url = item.get("result_url")
            if not isinstance(result_url, str) or not result_url:
                raise MinerUError("MinerU 任务缺少结果下载地址")
            zip_bytes = self._download_result(client, result_url)
        try:
            with zipfile.ZipFile(io.BytesIO(zip_bytes)) as archive:
                return self._extract_markdown_from_zip(archive)
        except zipfile.BadZipFile as e:
            raise MinerUError("MinerU 返回的结果不是有效的 ZIP 包") from e


# 便于单元测试替换时间函数
def time_monotonic() -> float:
    import time

    return time.monotonic()


def time_sleep(seconds: float) -> None:
    import time

    time.sleep(seconds)
