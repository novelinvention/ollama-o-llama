"""Shared by the parent service and the node agent: the auth header, safe
model-path validation, and a streaming SHA-256 helper."""
from __future__ import annotations

import hashlib
import hmac
import re
from pathlib import Path

TOKEN_HEADER = "X-Cluster-Token"

# One path segment of a model file: no leading dot, no separators, no "..".
_SEGMENT = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9._+\-]*$")


def tokens_match(expected: str, given: str | None) -> bool:
    return bool(expected) and given is not None and hmac.compare_digest(expected, given)


def validate_model_path(rel: str) -> str:
    """Return `rel` normalised if it is a safe relative .gguf path, else raise
    ValueError. Applied on every agent route, because the path ends up on disk."""
    if not rel or rel.startswith("/") or "\\" in rel or "\x00" in rel:
        raise ValueError(f"unsafe model path: {rel!r}")
    parts = rel.split("/")
    if not all(_SEGMENT.match(p) and p not in (".", "..") for p in parts):
        raise ValueError(f"unsafe model path: {rel!r}")
    if not parts[-1].lower().endswith(".gguf"):
        raise ValueError(f"not a .gguf file: {rel!r}")
    return "/".join(parts)


def resolve_in(models_dir: Path, rel: str) -> Path:
    """Absolute path for `rel` under `models_dir`, refusing anything that
    escapes it (symlinks included)."""
    rel = validate_model_path(rel)
    root = models_dir.resolve()
    target = (root / rel).resolve()
    if root != target and root not in target.parents:
        raise ValueError(f"path escapes models dir: {rel!r}")
    return target


def sha256_file(path: Path, chunk: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()
