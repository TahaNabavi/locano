"""Hugging Face Hub client (search, repo browsing, GGUF file resolution).

Only this module and the downloader talk to the internet. Tokens are read from
the encrypted secret store at request time and never written to logs, the
database or settings.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable
from urllib.parse import quote, urlparse

import httpx

from .. import __version__
from ..core.errors import HuggingFaceError
from ..gguf.reader import detect_quantization

log = logging.getLogger(__name__)

HF_BASE = "https://huggingface.co"
_REPO_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,95}/[A-Za-z0-9][A-Za-z0-9._-]{0,95}$")
_HF_HOSTS = {"huggingface.co", "www.huggingface.co", "hf.co"}


@dataclass
class RepoInput:
    repo_id: str
    filename: str | None = None
    kind: str = "repo"  # repo | blob | resolve


@dataclass
class HFModelSummary:
    id: str
    downloads: int = 0
    likes: int = 0
    last_modified: str = ""
    gated: bool = False
    private: bool = False
    pipeline_tag: str = ""
    tags: list[str] = field(default_factory=list)

    @property
    def author(self) -> str:
        return self.id.split("/", 1)[0] if "/" in self.id else ""


@dataclass
class HFFile:
    filename: str
    size: int = 0
    sha256: str = ""
    is_gguf: bool = False
    is_mmproj: bool = False
    quant: str = ""

    @property
    def base_name(self) -> str:
        return self.filename.rsplit("/", 1)[-1]


@dataclass
class HFRepoInfo:
    id: str
    author: str = ""
    gated: bool = False
    private: bool = False
    downloads: int = 0
    likes: int = 0
    last_modified: str = ""
    tags: list[str] = field(default_factory=list)
    files: list[HFFile] = field(default_factory=list)

    @property
    def gguf_files(self) -> list[HFFile]:
        return [f for f in self.files if f.is_gguf]

    @property
    def has_gguf(self) -> bool:
        return any(f.is_gguf for f in self.files)


def parse_repo_input(text: str) -> RepoInput:
    """Parse a repo URL, blob/resolve URL, or plain ``owner/name`` id."""
    raw = (text or "").strip().strip('"').strip("'")
    if not raw:
        raise HuggingFaceError("Enter a Hugging Face repository ID (owner/name) or URL.")
    if "://" in raw or raw.lower().startswith(("huggingface.co/", "www.huggingface.co/", "hf.co/")):
        url = raw if "://" in raw else "https://" + raw
        parsed = urlparse(url)
        host = (parsed.hostname or "").lower()
        if host not in _HF_HOSTS:
            raise HuggingFaceError(
                "Only huggingface.co addresses are supported. Paste a link like "
                "https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF"
            )
        segments = [seg for seg in parsed.path.split("/") if seg]
        if len(segments) < 2:
            raise HuggingFaceError("The URL does not contain a repository (expected huggingface.co/owner/name).")
        repo_id = f"{segments[0]}/{segments[1]}"
        if not _REPO_ID_RE.match(repo_id):
            raise HuggingFaceError(f"'{repo_id}' is not a valid repository ID.")
        if len(segments) >= 3 and segments[2] in ("blob", "resolve"):
            if len(segments) < 5:
                raise HuggingFaceError("The file URL is incomplete. Expected /blob/main/<filename>.")
            revision = segments[3]
            filename = "/".join(segments[4:])
            del revision
            return RepoInput(repo_id=repo_id, filename=filename, kind=segments[2])
        if len(segments) >= 4 and segments[2] == "tree":
            return RepoInput(repo_id=repo_id, kind="repo")
        return RepoInput(repo_id=repo_id, kind="repo")
    candidate = raw.strip("/")
    if not _REPO_ID_RE.match(candidate):
        raise HuggingFaceError(
            "That does not look like a repository ID. Use the form 'owner/model-name', "
            "for example 'Qwen/Qwen2.5-1.5B-Instruct-GGUF'."
        )
    return RepoInput(repo_id=candidate, kind="repo")


class HuggingFaceClient:
    def __init__(
        self,
        token_provider: Callable[[], str | None] | None = None,
        transport: httpx.BaseTransport | None = None,
        base_url: str = HF_BASE,
        timeout: float = 20.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.token_provider = token_provider
        self._transport = transport
        self._timeout = timeout

    def _headers(self) -> dict[str, str]:
        headers = {"User-Agent": f"LocanoAIStudio/{__version__}", "Accept": "application/json"}
        token = ""
        if self.token_provider is not None:
            try:
                token = (self.token_provider() or "").strip()
            except Exception:
                token = ""
        if token:
            headers["Authorization"] = f"Bearer {token}"
        return headers

    def _get(self, path: str, params: dict[str, Any] | None = None) -> Any:
        url = self.base_url + path
        try:
            with httpx.Client(transport=self._transport, timeout=self._timeout, follow_redirects=True) as client:
                response = client.get(url, params=params, headers=self._headers())
        except httpx.TimeoutException as exc:
            raise HuggingFaceError("huggingface.co did not respond in time. Check your internet connection.") from exc
        except httpx.HTTPError as exc:
            raise HuggingFaceError(
                "Could not reach huggingface.co. Check your internet connection (this feature needs internet access)."
            ) from exc
        if response.status_code == 200:
            try:
                return response.json()
            except ValueError as exc:
                raise HuggingFaceError("huggingface.co returned an unexpected response.") from exc
        raise HuggingFaceError(self._describe_http_error(response.status_code))

    @staticmethod
    def _describe_http_error(status: int) -> str:
        if status == 404:
            return "Repository or file not found on Hugging Face. Check the name and spelling."
        if status in (401, 403):
            return (
                "Hugging Face refused access. The repository may be gated or private — "
                "accept its license on the website and add a read token in Settings → General."
            )
        if status == 429:
            return "Hugging Face is rate limiting requests. Wait a moment and try again."
        if status >= 500:
            return f"Hugging Face is having problems (HTTP {status}). Try again shortly."
        return f"Hugging Face request failed (HTTP {status})."

    # ---- API --------------------------------------------------------------------

    def search_models(self, query: str, limit: int = 20) -> list[HFModelSummary]:
        params: dict[str, Any] = {
            "search": query.strip(),
            "limit": max(1, min(int(limit), 50)),
            "sort": "downloads",
            "direction": "-1",
            "filter": "gguf",
        }
        data = self._get("/api/models", params=params)
        if not isinstance(data, list):
            raise HuggingFaceError("Hugging Face returned an unexpected search result.")
        results: list[HFModelSummary] = []
        for item in data:
            if not isinstance(item, dict) or not item.get("id"):
                continue
            gated = item.get("gated")
            results.append(
                HFModelSummary(
                    id=str(item["id"]),
                    downloads=int(item.get("downloads") or 0),
                    likes=int(item.get("likes") or 0),
                    last_modified=str(item.get("lastModified") or ""),
                    gated=bool(gated) and gated != "false",
                    private=bool(item.get("private")),
                    pipeline_tag=str(item.get("pipeline_tag") or ""),
                    tags=[str(t) for t in (item.get("tags") or [])],
                )
            )
        return results

    def get_repo(self, repo_id: str) -> HFRepoInfo:
        if not _REPO_ID_RE.match(repo_id):
            raise HuggingFaceError(f"'{repo_id}' is not a valid repository ID.")
        data = self._get(f"/api/models/{repo_id}", params={"blobs": "true"})
        if not isinstance(data, dict):
            raise HuggingFaceError("Hugging Face returned an unexpected repository description.")
        siblings = data.get("siblings")
        files: list[HFFile] = []
        if isinstance(siblings, list):
            for item in siblings:
                if not isinstance(item, dict):
                    continue
                rfilename = item.get("rfilename")
                if not isinstance(rfilename, str) or not rfilename:
                    continue
                lfs = item.get("lfs") if isinstance(item.get("lfs"), dict) else {}
                size = item.get("size")
                if size is None:
                    size = lfs.get("size")
                sha256 = str(lfs.get("sha256") or "")
                lower = rfilename.lower()
                base_lower = lower.rsplit("/", 1)[-1]
                is_gguf = lower.endswith(".gguf")
                quant = ""
                if is_gguf:
                    quant, _ = detect_quantization(base_lower, None)
                files.append(
                    HFFile(
                        filename=rfilename,
                        size=int(size or 0),
                        sha256=sha256,
                        is_gguf=is_gguf,
                        is_mmproj="mmproj" in base_lower,
                        quant=quant,
                    )
                )
        weight = {"gguf": 0, "mmproj": 1, "other": 2}
        def sort_key(f: HFFile) -> tuple[int, int, int, str]:
            bucket = 0 if (f.is_gguf and not f.is_mmproj) else (1 if f.is_gguf else 2)
            return (bucket, 0 if f.quant else 1, -f.size, f.filename.lower())
        files.sort(key=sort_key)
        del weight
        gated = data.get("gated")
        return HFRepoInfo(
            id=str(data.get("id") or repo_id),
            author=str(data.get("author") or repo_id.split("/", 1)[0]),
            gated=bool(gated) and gated != "false",
            private=bool(data.get("private")),
            downloads=int(data.get("downloads") or 0),
            likes=int(data.get("likes") or 0),
            last_modified=str(data.get("lastModified") or ""),
            tags=[str(t) for t in (data.get("tags") or [])],
            files=files,
        )

    def resolve_url(self, repo_id: str, filename: str, revision: str = "main") -> str:
        safe_path = quote(filename, safe="/")
        return f"{self.base_url}/{repo_id}/resolve/{quote(revision, safe='')}/{safe_path}"

    def file_page_url(self, repo_id: str, filename: str) -> str:
        return f"{self.base_url}/{repo_id}/blob/main/{quote(filename, safe='/')}"

    def repo_page_url(self, repo_id: str) -> str:
        return f"{self.base_url}/{repo_id}"


def describe_size(size: int) -> str:
    if size <= 0:
        return "Unknown size"
    value = float(size)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if value < 1024 or unit == "TB":
            return f"{int(value)} B" if unit == "B" else f"{value:.2f} {unit}"
        value /= 1024
    return f"{value:.2f} TB"
