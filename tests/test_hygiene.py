"""Unit tests for the hygiene scanner.

Sample strings that would trip the scanner are assembled at runtime so this file
itself stays clean when the scanner runs over the repository.
"""

import importlib.util
import sys
from pathlib import Path

import pytest

_spec = importlib.util.spec_from_file_location(
    "check_hygiene", Path(__file__).resolve().parent.parent / "scripts" / "check_hygiene.py"
)
hygiene = importlib.util.module_from_spec(_spec)
sys.modules["check_hygiene"] = hygiene  # dataclasses need the module registered
_spec.loader.exec_module(hygiene)


def rules(text: str, path: str = "sample.txt") -> list[str]:
    return [f.rule for f in hygiene.scan_text(path, text)]


def test_clean_text_has_no_findings():
    text = "Redis connection pool exhausted at 14:02 UTC; on-call paged via sre@example.com."
    assert rules(text) == []


def test_noreply_address_is_allowed():
    assert rules("author: 72360602+zn920904" + "@users.noreply.github.com") == []


def test_personal_email_is_flagged():
    assert rules("contact: someone" + "@" + "mail.test-domain.com") == ["email"]


def test_home_path_is_flagged():
    assert rules("loaded from /" + "Users/alice/projects/x") == ["home-path"]
    assert rules("cache at /" + "home/bob/.cache") == ["home-path"]


def test_relative_and_container_paths_are_allowed():
    assert rules("data/postmortems/PM-001.md and /app/data and /tmp/x") == []


@pytest.mark.parametrize("secret, rule", [
    ("gh" + "p_" + "a" * 36, "github-token"),
    ("gs" + "k_" + "b" * 40, "groq-key"),
    ("AI" + "za" + "c" * 35, "google-key"),
    ("-----BEGIN RSA " + "PRIVATE KEY-----", "private-key"),
])
def test_secret_formats_are_flagged(secret, rule):
    assert rule in rules(f"value = {secret}")


def test_key_assignment_with_value_is_flagged():
    assert "key-assignment" in rules("GROQ_" + "API_KEY=abc123")


def test_literal_token_assignment_is_flagged():
    assert "key-assignment" in rules("SLACK_" + "TOKEN = 'xoxb123456'")


def test_code_assignment_to_token_name_is_allowed():
    assert rules("_" + "TOKEN = re.compile(r'[a-z]+')") == []


def test_empty_or_templated_key_assignment_is_allowed():
    assert rules("API_KEY=") == []
    assert rules("API_KEY=${API_KEY:?set it in .env}") == []


def test_non_english_text_is_flagged():
    assert rules("# " + "\u6ce8\u91ca") == ["non-english"]


def test_stray_wording_is_flagged():
    assert rules("Built for " + "tuto" + "rial purposes") == ["stray-wording"]
    assert rules("See les" + "son 12") == ["stray-wording"]


def test_lessons_learned_section_is_allowed():
    assert rules("## Lessons learned") == []


@pytest.mark.parametrize("name, expected", [
    (".env", True), (".env.local", True), ("config/.env.prod", True),
    (".env.example", False), ("env.py", False),
])
def test_env_file_detection(name, expected):
    assert hygiene.is_env_file(name) is expected
