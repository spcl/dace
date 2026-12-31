# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Refuse a commit that holds the value of a service key, or a key variable assigned a literal value.

A key reaches a job only through the environment or a private env file outside every repository
(``~/.config/hpcagent/secrets/*.env``, mode 600, or the files ``HPCAGENT_SECRETS_DIR`` names). This check reads the
values of every key variable (a name containing ``API_KEY`` or ``SECRET``, or ending in ``_TOKEN``) from the environment and from
those files, and fails when a checked file contains one of them. It also fails on a line that assigns a research-service key variable (``SWISSAI_*API_KEY*``,
``CSCS_*API_KEY*``) a literal (``SWISSAI_RESEARCH_API_KEY=abc...``); a reference (``$VAR``, ``${VAR}``, ``os.environ[...]``) or a
placeholder (``<key>``, ``...``) passes. A finding names the file, the line and the variable, never the value.

Usage: ``python tools/check_secrets.py FILE...`` (pre-commit passes the staged files)."""

import os
import pathlib
import re
import sys
from collections.abc import Iterable, Mapping

#: A variable whose value is a credential (its value is looked for in every checked file).
KEY_NAME = re.compile(r"[A-Z][A-Z0-9_]*(?:API_KEY[A-Z0-9_]*|_TOKEN|SECRET)")
#: The research-service key variables, which must never be assigned a literal in a tracked file.
SERVICE_KEY_NAME = re.compile(r"(?:SWISSAI|CSCS)_[A-Z0-9_]*API_KEY[A-Z0-9_]*")
#: ``NAME=value`` / ``NAME: value`` / ``"NAME": "value"`` with a literal value of at least 8 characters.
ASSIGNMENT = re.compile(
    r"\b(?P<name>" + SERVICE_KEY_NAME.pattern + r")[\"']?\s*(?::|=)\s*[\"']?(?P<value>[^\s\"'$`{}()<>\[\],;]{8,})"
)
#: Values that are not credentials: placeholders and references.
PLACEHOLDER = re.compile(
    r"^(?:\.\.\.|x+|X+|\*+|changeme|dummy|example|placeholder|none|null|true|false|unset)$", re.IGNORECASE
)
#: The shortest value treated as a credential: shorter ones would match ordinary text.
MIN_VALUE = 8
DEFAULT_DIR = pathlib.Path.home() / ".config" / "hpcagent" / "secrets"


def secret_files(environ: Mapping[str, str]) -> list[pathlib.Path]:
    """The private env files: every ``*.env`` of ``HPCAGENT_SECRETS_DIR`` (colon-separated) or the default folder."""
    folders = [pathlib.Path(entry) for entry in environ.get("HPCAGENT_SECRETS_DIR", "").split(":") if entry]
    return sorted(path for folder in folders or [DEFAULT_DIR] if folder.is_dir() for path in folder.glob("*.env"))


def env_file_values(path: pathlib.Path) -> dict[str, str]:
    """``NAME=value`` lines of one env file (``export`` and quotes allowed)."""
    values: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        match = re.match(r"\s*(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)=(.*)$", line)
        if match:
            values[match.group(1)] = match.group(2).strip().strip("\"'")
    return values


def known_values(environ: Mapping[str, str]) -> dict[str, str]:
    """Secret value -> the variable that holds it, from the environment and the private env files."""
    found: dict[str, str] = {}
    sources: list[Mapping[str, str]] = [environ, *(env_file_values(path) for path in secret_files(environ))]
    for source in sources:
        for name, value in source.items():
            if (
                KEY_NAME.fullmatch(name)
                and len(value) >= MIN_VALUE
                and not value.isdigit()
                and not PLACEHOLDER.match(value)
            ):
                found.setdefault(value, name)
    return found


def findings(path: pathlib.Path, values: Mapping[str, str]) -> Iterable[str]:
    """One message per line of ``path`` that holds a known secret or assigns a key variable a literal."""
    try:
        text = path.read_text(encoding="utf-8")
    except (UnicodeDecodeError, OSError):
        return
    for number, line in enumerate(text.splitlines(), start=1):
        for value, name in values.items():
            if value in line:
                yield f"{path}:{number}: holds the value of {name}"
        for match in ASSIGNMENT.finditer(line):
            value = match.group("value")
            if not PLACEHOLDER.match(value) and not value.startswith(("os.environ", "environ", "getenv")):
                yield f"{path}:{number}: assigns {match.group('name')} a literal value"


def main(argv: list[str]) -> int:
    values = known_values(os.environ)
    problems = [message for name in argv for message in findings(pathlib.Path(name), values)]
    for message in problems:
        print(message, file=sys.stderr)
    if problems:
        print("check_secrets: a credential must never be committed; read it from the environment", file=sys.stderr)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
