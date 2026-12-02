"""Write-time secret-leak scanner for gbrain living memory and JSONL canon.

Inspired by Keutonim/Synapse (MIT, ``loader/validate.py``). Prevents API keys,
private keys, credential assignments, URL basic-auth passwords, external
deny-list literals, and high-entropy opaque tokens from ever entering
``rag.sqlite`` or git-tracked JSONL exports.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple


@dataclass(frozen=True)
class SecretFinding:
    """One redacted secret-leak finding (never stores the raw unmasked value)."""

    path: str
    rule: str
    preview: str

    def to_dict(self) -> Dict[str, str]:
        return {"path": self.path, "rule": self.rule, "preview": self.preview}


class SecretLeakError(ValueError):
    """Raised when a secret or credential is detected during memory writes or validation."""

    def __init__(self, findings: Sequence[SecretFinding]) -> None:
        self.findings: List[SecretFinding] = list(findings)
        rules = sorted({f.rule for f in self.findings})
        paths = sorted({f.path for f in self.findings})
        msg = (
            f"Blocked write: {len(self.findings)} potential secret(s) detected "
            f"[rules: {', '.join(rules[:5])} | fields: {', '.join(paths[:5])}]. "
            "Store only a pointer (e.g. 'credentials in ~/.ssh or local secret store'), never raw values."
        )
        super().__init__(msg)


def _mask_secret(raw: str) -> str:
    s = raw.strip()
    if len(s) <= 8:
        return "***"
    return f"{s[:4]}***({len(s)}ch)"


def load_deny_list(deny_file: Optional[Path] = None) -> List[str]:
    """Load optional literal secret deny-list (one literal per line, '#' comments ignored)."""
    if deny_file is None:
        return []
    try:
        if not deny_file.is_file():
            return []
        raw = deny_file.read_text(encoding="utf-8")
    except OSError:
        return []
    out: List[str] = []
    for line in raw.splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        out.append(s)
    return out


_PEM_RE = re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----")
_PROVIDER_RULES: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("aws_access_key", re.compile(r"\bA[KS]IA[0-9A-Z]{16}\b")),
    ("github_token", re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,})\b")),
    ("huggingface_token", re.compile(r"\bhf_[A-Za-z0-9]{20,}\b")),
    ("openai_anthropic_key", re.compile(r"\bsk-(?:proj-|ant-[A-Za-z0-9_-]+-)?[A-Za-z0-9_-]{20,}\b")),
    ("slack_token", re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{10,}\b")),
    ("google_api_key", re.compile(r"\bAIza[0-9A-Za-z_-]{35}\b")),
    ("jwt_token", re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b")),
    ("url_basic_auth", re.compile(r"https?://[^\s/:@]+:[^\s/@]{4,}@")),
)
_CRED_ASSIGN_RE = re.compile(
    r"(?i)\b(password|passwd|secret|api[_-]?key|access[_-]?token|private[_-]?key|auth[_-]?token|client[_-]?secret)"
    r"\s*[:=]\s*['\"]?([^\s'\"`,;)\]}]{6,})"
)
_OPAQUE_TOKEN_RE = re.compile(r"^[A-Za-z0-9_+=/]{32,}={0,3}$")
_PURE_HEX_RE = re.compile(r"^[0-9a-fA-F]{32,128}$")
_UUID_RE = re.compile(r"^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$")

_PLACEHOLDER_MARKERS = (
    "<",
    ">",
    "${",
    "{{",
    "your_",
    "example",
    "placeholder",
    "changeme",
    "dummy",
    "redacted",
    "secret_store",
    "secret-store",
    "vault",
    "***",
    "xxx",
    "none",
    "null",
    "false",
    "true",
    "env:",
)


def _shannon_entropy(token: str) -> float:
    if not token:
        return 0.0
    counts: Dict[str, int] = {}
    for ch in token:
        counts[ch] = counts.get(ch, 0) + 1
    total = float(len(token))
    return -sum((c / total) * math.log2(c / total) for c in counts.values())


def _is_placeholder(val: str) -> bool:
    low = val.strip().lower()
    if not low:
        return True
    if low.startswith(("/", "~/", "./", "../", "$")):
        return True
    return any(marker in low for marker in _PLACEHOLDER_MARKERS)


def _looks_high_entropy_token(raw_tok: str) -> bool:
    tok = raw_tok.strip("`'\"()[]{}<>,;:")
    if len(tok) < 32:
        return False
    # Ignore file paths, dotted identifiers, URLs, flags, UUIDs, and pure-hex git/sha hashes
    if "/" in tok or "." in tok or ":" in tok or tok.startswith("-"):
        return False
    if _PURE_HEX_RE.fullmatch(tok) or _UUID_RE.fullmatch(tok):
        return False
    if not _OPAQUE_TOKEN_RE.fullmatch(tok):
        return False
    has_upper = any(c.isupper() for c in tok)
    has_lower = any(c.islower() for c in tok)
    has_digit = any(c.isdigit() for c in tok)
    has_b64_sym = any(c in "+=" for c in tok)
    if not ((has_upper and has_lower and has_digit) or (has_b64_sym and (has_upper or has_lower) and has_digit)):
        return False
    return _shannon_entropy(tok) >= 3.8


def scan_text(
    text: str,
    *,
    path: str = "content",
    deny_literals: Sequence[str] = (),
) -> List[SecretFinding]:
    """Scan a single string for credentials, provider keys, deny-list hits, or opaque tokens."""
    if not text:
        return []

    findings: List[SecretFinding] = []
    seen_keys = set()

    def _record(rule: str, matched: str) -> None:
        key = (path, rule, matched[:16])
        if key not in seen_keys:
            seen_keys.add(key)
            findings.append(SecretFinding(path=path, rule=rule, preview=_mask_secret(matched)))

    # 1. Explicit external deny-list literals
    for lit in deny_literals:
        if lit and lit in text:
            _record("deny_list_literal", lit)

    # 2. PEM private key headers
    for m in _PEM_RE.finditer(text):
        _record("pem_private_key", m.group(0))

    # 3. Well-known provider token formats & URL basic-auth
    for rule_name, rx in _PROVIDER_RULES:
        for m in rx.finditer(text):
            _record(rule_name, m.group(0))

    # 4. Explicit credential assignment patterns (password=..., api_key: ...)
    for m in _CRED_ASSIGN_RE.finditer(text):
        val = m.group(2)
        if _is_placeholder(val):
            continue
        _record("credential_assignment", val)

    # 5. High-entropy opaque token heuristic (skipping paths, URLs, hex SHAs, UUIDs)
    if not findings:
        for seg in re.split(r"[\s,;|]+", text):
            if _looks_high_entropy_token(seg):
                _record("high_entropy_token", seg)

    return findings


def scan_object(
    obj: Any,
    *,
    path: str = "record",
    deny_literals: Sequence[str] = (),
) -> List[SecretFinding]:
    """Recursively scan a nested Python object (str/dict/list/tuple) for secrets."""
    if isinstance(obj, str):
        return scan_text(obj, path=path, deny_literals=deny_literals)
    if isinstance(obj, dict):
        out: List[SecretFinding] = []
        for k, v in obj.items():
            out.extend(scan_object(v, path=f"{path}.{k}", deny_literals=deny_literals))
        return out
    if isinstance(obj, (list, tuple)):
        out = []
        for idx, item in enumerate(obj):
            out.extend(scan_object(item, path=f"{path}[{idx}]", deny_literals=deny_literals))
        return out
    return []


def assert_no_secrets(
    obj: Any,
    *,
    path: str = "record",
    deny_file: Optional[Path] = None,
    deny_literals: Optional[Sequence[str]] = None,
) -> None:
    """Raise ``SecretLeakError`` if any secret finding is detected in ``obj``."""
    literals = list(deny_literals) if deny_literals is not None else load_deny_list(deny_file)
    findings = scan_object(obj, path=path, deny_literals=literals)
    if findings:
        raise SecretLeakError(findings)
