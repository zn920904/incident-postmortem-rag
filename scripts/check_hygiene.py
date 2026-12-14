"""Repository hygiene gate.

Scans every file that git would commit (tracked plus untracked-but-not-ignored) and
the commit history for things that must never be published:

  * secrets: private keys, common API token formats, non-empty key assignments
  * personal data: absolute home-directory paths, e-mail addresses outside an allowlist
  * committed environment files (.env, .env.local, ...)
  * non-English text (CJK characters) and stray training-material wording
  * commits whose author or committer is not the project identity

Run it before every commit:  python scripts/check_hygiene.py
Exit code 0 means clean; 1 means findings were printed.
"""

from __future__ import annotations

import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SELF = Path(__file__).resolve().relative_to(ROOT).as_posix()

EXPECTED_NAME = "zn920904"
EXPECTED_EMAIL = "72360602+zn920904@users.noreply.github.com"

# Domains reserved for documentation (RFC 2606) plus the GitHub noreply domain.
ALLOWED_EMAIL_SUFFIXES = (
    "@users.noreply.github.com",
    "@example.com",
    "@example.org",
    "@example.net",
    ".example",
)

SKIP_DIRS = {".git", "venv", ".venv", "__pycache__", ".pytest_cache", "chroma_db", "logs", ".cache", "models"}

SECRET_PATTERNS = {
    "private-key": re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
    "github-token": re.compile(r"\b(?:ghp|gho|ghs|ghu)_[A-Za-z0-9]{20,}|\bgithub_pat_[A-Za-z0-9_]{20,}"),
    "groq-key": re.compile(r"\bgsk_[A-Za-z0-9]{20,}"),
    "google-key": re.compile(r"\bAIza[0-9A-Za-z_-]{30,}"),
    "openai-style-key": re.compile(r"\bsk-[A-Za-z0-9_-]{20,}"),
    "huggingface-token": re.compile(r"\bhf_[A-Za-z0-9]{20,}"),
    # NAME=value with a literal value; a function call such as re.compile(...) is code, not a secret
    "key-assignment": re.compile(
        r"^\s*(?:export\s+)?[A-Z_]*(?:API_KEY|TOKEN|SECRET|PASSWORD)\s*=\s*"
        r"(?![A-Za-z_][\w.]*\()['\"]?[^\s'\"#$<]+"
    ),
}
HOME_PATH = re.compile(r"(?<![\w.])/(?:Users|home)/[A-Za-z0-9._-]+")
EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
CJK = re.compile("[\u3000-\u303f\u3400-\u4dbf\u4e00-\u9fff\uff00-\uffef]")
STRAY_WORDS = re.compile(r"\b(?:course|courses|tutorial|tutorials|bootcamp|homework|lesson\s*\d+)\b", re.IGNORECASE)


@dataclass(frozen=True)
class Finding:
    path: str
    line: int
    rule: str
    text: str

    def __str__(self) -> str:
        loc = f"{self.path}:{self.line}" if self.line else self.path
        return f"{loc}: [{self.rule}] {self.text}"


def _clip(text: str, limit: int = 100) -> str:
    text = text.strip()
    return text if len(text) <= limit else text[: limit - 3] + "..."


def email_allowed(address: str) -> bool:
    return address.lower().endswith(ALLOWED_EMAIL_SUFFIXES)


def scan_text(path: str, text: str) -> list[Finding]:
    """Return every finding in one file's text. Pure function, used by the tests."""
    findings: list[Finding] = []
    is_self = path == SELF
    for lineno, line in enumerate(text.splitlines(), start=1):
        for rule, pattern in SECRET_PATTERNS.items():
            if pattern.search(line):
                findings.append(Finding(path, lineno, rule, _clip(line)))
        if HOME_PATH.search(line):
            findings.append(Finding(path, lineno, "home-path", _clip(line)))
        for address in EMAIL.findall(line):
            if not email_allowed(address):
                findings.append(Finding(path, lineno, "email", address))
        if CJK.search(line):
            findings.append(Finding(path, lineno, "non-english", _clip(line)))
        if not is_self and STRAY_WORDS.search(line):
            findings.append(Finding(path, lineno, "stray-wording", _clip(line)))
    return findings


def is_env_file(path: str) -> bool:
    name = Path(path).name
    return (name == ".env" or name.startswith(".env.")) and name != ".env.example"


def _git(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True)


def candidate_files() -> list[str]:
    """Files git would commit. Falls back to a directory walk outside a git repo."""
    result = _git("ls-files", "--cached", "--others", "--exclude-standard")
    if result.returncode == 0:
        return sorted({p for p in result.stdout.splitlines() if p and (ROOT / p).is_file()})
    files = []
    for p in ROOT.rglob("*"):
        if p.is_file() and not any(part in SKIP_DIRS for part in p.relative_to(ROOT).parts):
            files.append(p.relative_to(ROOT).as_posix())
    return sorted(files)


def read_text(path: Path) -> str | None:
    try:
        data = path.read_bytes()
    except OSError:
        return None
    if b"\x00" in data[:8192]:
        return None  # binary
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        return None


def check_identity(ci: bool = False) -> list[Finding]:
    """Local git config and the author and committer of every commit on every branch.

    With ci=True (in GitHub Actions) the git config is skipped, since the runner has none,
    and only the history of the commit being built is checked, so a bot branch elsewhere in
    the repository cannot fail an unrelated build."""
    findings: list[Finding] = []
    if _git("rev-parse", "--git-dir").returncode != 0:
        return findings
    if not ci:
        name = _git("config", "user.name").stdout.strip()
        email = _git("config", "user.email").stdout.strip()
        if name != EXPECTED_NAME:
            findings.append(Finding("git config", 0, "identity", f"user.name is {name!r}, expected {EXPECTED_NAME!r}"))
        if email != EXPECTED_EMAIL:
            findings.append(Finding("git config", 0, "identity", f"user.email is {email!r}, expected the noreply address"))
    log = _git("log", "HEAD" if ci else "--all", "--format=%h%x09%an%x09%ae%x09%cn%x09%ce")
    if log.returncode != 0:
        return findings  # no commits yet
    for row in log.stdout.splitlines():
        sha, an, ae, cn, ce = row.split("\t")
        if (an, ae) != (EXPECTED_NAME, EXPECTED_EMAIL) or (cn, ce) != (EXPECTED_NAME, EXPECTED_EMAIL):
            findings.append(Finding(f"commit {sha}", 0, "identity", f"author={an} <{ae}> committer={cn} <{ce}>"))
    return findings


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    findings: list[Finding] = []
    files = candidate_files()
    for rel in files:
        if is_env_file(rel):
            findings.append(Finding(rel, 0, "env-file", "environment files must not be committed"))
            continue
        text = read_text(ROOT / rel)
        if text is not None:
            findings.extend(scan_text(rel, text))
    findings.extend(check_identity(ci="--ci" in args))

    if findings:
        print(f"Hygiene check FAILED: {len(findings)} finding(s) in {len(files)} file(s)")
        for f in findings:
            print(f"  {f}")
        return 1
    print(f"Hygiene check passed: {len(files)} file(s) scanned, commit identity OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
