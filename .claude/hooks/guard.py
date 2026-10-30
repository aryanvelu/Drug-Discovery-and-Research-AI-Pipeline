#!/usr/bin/env python3
"""PreToolUse guard for project subagents.

Claude Code passes the tool call as JSON on stdin. Exit code 2 blocks the call
and the stderr message is shown to the subagent. Exit 0 allows it.

Usage (from a subagent's frontmatter hooks):
    guard.py tests-only-write   Write/Edit: only files under tests/
    guard.py builder-write      Write/Edit: only files under src/
    guard.py ml-write           Write/Edit: only files under ml/
    guard.py safe-write         Write/Edit: anything except .env files
    guard.py readonly-git       Bash: only read-only git commands
    guard.py pytest-or-git      Bash: only pytest or read-only git commands
    guard.py no-destructive     Bash: block destructive commands and .env access
    guard.py builder-bash       Bash: no-destructive + no pip install/uninstall
"""
import json
import os
import re
import subprocess
import sys

SHELL_META = re.compile(r"[;&|<>`]|\$\(")
READONLY_GIT = re.compile(r"^\s*git\s+(diff|status|log|show|ls-files|blame|rev-parse)\b")
PYTEST = re.compile(r"^\s*(?:\S*/)?(?:python3?(?:\.\d+)?\s+(?:-I\s+)?-m\s+pytest|pytest)\b")
ENV_FILE = re.compile(r"(?<![\w.])\.env(?!\.example)\b")
PIP = re.compile(r"\bpip3?\s+(install|uninstall)\b|-m\s+pip\s+(install|uninstall)\b", re.IGNORECASE)
DESTRUCTIVE = [
    r"\brm\b",
    r"\bsudo\b",
    r"\bgit\s+(reset\s+--hard|clean|push|restore|rebase|branch\s+-D|checkout\s+--|stash\s+(drop|clear))",
    r"\bgit\s+(merge|switch|worktree|remote|config|fetch|pull)\b",
    r"\bdocker\s+(compose\s+down|volume|system\s+prune|rm)\b",
    r"\b(drop|truncate)\s+(table|database|schema)\b",
    r"\bdelete\s+from\b",
    r"\bcurl\b.*\|\s*(ba)?sh\b",
]
# Write/Edit modes: allowed path prefixes, relative to the repo (or worktree) root.
WRITE_ALLOWED = {
    "tests-only-write": ("tests/",),
    "builder-write": ("src/",),
    "ml-write": ("ml/",),
}


def block(message):
    print(f"Blocked: {message}", file=sys.stderr)
    sys.exit(2)


def repo_root(cwd):
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--show-toplevel"],
            cwd=cwd, capture_output=True, text=True, timeout=10,
        )
        if out.returncode == 0 and out.stdout.strip():
            return os.path.realpath(out.stdout.strip())
    except (OSError, subprocess.SubprocessError):
        pass
    return os.path.realpath(cwd)


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    data = json.load(sys.stdin)
    tool_input = data.get("tool_input") or {}
    cwd = data.get("cwd") or os.getcwd()

    if mode == "safe-write" or mode in WRITE_ALLOWED:
        path = tool_input.get("file_path", "")
        if not path:
            block("no file_path given")
        full = os.path.realpath(os.path.join(cwd, path))
        base = os.path.basename(full)
        if base.startswith(".env") and base != ".env.example":
            block("never write .env files (rule 8)")
        if mode in WRITE_ALLOWED:
            rel = os.path.relpath(full, repo_root(cwd)).replace(os.sep, "/")
            if rel.startswith("..") or not any(rel.startswith(p) for p in WRITE_ALLOWED[mode]):
                allowed = " or ".join(WRITE_ALLOWED[mode])
                block(f"this agent may only create or edit files under {allowed} (got {path})")
        return

    command = tool_input.get("command", "")
    if ENV_FILE.search(command):
        block("do not touch .env (rule 8); .env.example is fine")

    if mode in ("readonly-git", "pytest-or-git"):
        if SHELL_META.search(command):
            block("no pipes, redirects, chaining or substitution; run one plain command")
        if "--output" in command:
            block("--output writes files")
        allowed = READONLY_GIT.match(command) or (mode == "pytest-or-git" and PYTEST.match(command))
        if not allowed:
            what = "read-only git commands" if mode == "readonly-git" else "pytest or read-only git commands"
            block(f"this agent may only run {what}")
        return

    if mode in ("no-destructive", "builder-bash"):
        for pattern in DESTRUCTIVE:
            if re.search(pattern, command, re.IGNORECASE):
                block("destructive or repo-level command; ask the coordinator (rule 9)")
        if mode == "builder-bash" and PIP.search(command):
            block("do not install packages; dependencies are changed only by the coordinator")
        return

    block(f"unknown guard mode '{mode}'")


if __name__ == "__main__":
    main()
