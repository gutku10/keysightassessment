"""Text normalization for failure logs and queries.

Goals:
  - Preserve technical tokens (CUDA, exit codes, paths, error class names).
  - Light synonym expansion for everyday ↔ technical paraphrases.
  - Do not hardcode query→document ID mappings.
"""

from __future__ import annotations

import re
from typing import Dict

# Expand both sides so paraphrased NL questions can match log jargon.
_SYNONYM_PATTERNS: Dict[str, str] = {
    r"\boom\b": "oom out of memory",
    r"\boomed\b": "oom out of memory",
    r"\boomkilled\b": "oomkilled out of memory exit 137",
    r"\bmemory exhausted\b": "memory exhausted out of memory oom cuda",
    r"\bgpu memory\b": "gpu memory cuda out of memory oom",
    r"\bdisk (?:is )?full\b": "disk full no space left on device enospc",
    r"\bno space\b": "no space left on device enospc disk full",
    r"\bpermission (?:denied|problem)\b": "permission denied eacces access denied",
    r"\baccess denied\b": "access denied permission denied unauthorized 401",
    r"\btoken (?:expired|rejected)\b": "token expired rejected unauthorized 401",
    r"\bimage pull\b": "image pull docker registry 401 unauthorized",
    r"\bcontainer image\b": "container image docker pull registry",
    r"\bexit(?:\s*code)?\s*137\b": "exit 137 oomkilled out of memory",
    r"\bkilled\b": "killed oomkilled signal",
    r"\bnan\b": "nan loss gradients infinite divergence detected training diverged",
    r"\bloss (?:is |turned to |became )?nan\b": (
        "loss nan divergence detected training diverged gradients infinite"
    ),
    r"\bdivergence detected\b": "divergence detected nan loss training diverged",
    r"\btraining diverged\b": "training diverged nan loss divergence detected",
    r"\bgradients? infinite\b": "gradients infinite nan loss exploded divergence",
    r"\blew up\b": "blew up nan loss divergence exploded gradients",
    r"\ball[- ]?reduce\b": "allreduce nccl communicator hang timeout",
    r"\bcommunicator\b": "communicator nccl mpi rank aborted",
    r"\bnccl\b": "nccl communicator allreduce",
    r"\bpreempt(?:ed|ion)?\b": "preempt interruptible node taken back termination",
    r"\binterruptible\b": "interruptible preempt node taken back",
    r"\bnode vanished\b": "node vanished termination notice preempt",
    r"\bdriver too old\b": "driver too old cuda incompatible",
    r"\bcuda\b": "cuda gpu",
    r"\blibcudnn\b": "libcudnn cudnn missing library",
    r"\bdataset (?:file )?missing\b": "dataset missing file not found filenotfounderror",
    r"\bcannot read the training data\b": "cannot read training data permission denied filenotfounderror",
}


_PATH_RE = re.compile(r"[/\\][\w./\\-]+")
# Split true CamelCase (FileNotFound) but not acronyms like NaN / CUDA.
_CAMEL_RE = re.compile(r"(?<=[a-z])(?=[A-Z][a-z])")
_NON_ALNUM = re.compile(r"[^a-z0-9_\-./]+")
_SPACES = re.compile(r"\s+")


def normalize_text(text: str) -> str:
    """Lowercase, keep paths/error tokens, apply light synonym expansion."""
    if not text:
        return ""
    # Split CamelCase error names: FileNotFoundError -> File Not Found Error
    text = _CAMEL_RE.sub(" ", text)
    text = text.lower()
    # Keep paths as tokens with slashes replaced by spaces for n-grams,
    # but retain basename-ish pieces.
    text = _PATH_RE.sub(lambda m: " " + m.group(0).replace("/", " ").replace("\\", " ") + " ", text)
    text = text.replace(":", " ").replace("=", " ").replace(",", " ")
    text = _NON_ALNUM.sub(" ", text)
    text = _SPACES.sub(" ", text).strip()

    expanded = text
    for pattern, replacement in _SYNONYM_PATTERNS.items():
        expanded = re.sub(pattern, replacement, expanded)
    return _SPACES.sub(" ", expanded).strip()


def document_text(log: str, resolution: str) -> str:
    """Indexed text: log + resolution (empty resolution adds nothing)."""
    parts = [normalize_text(log or "")]
    if resolution and resolution.strip():
        parts.append(normalize_text(resolution))
    return " ".join(p for p in parts if p)
