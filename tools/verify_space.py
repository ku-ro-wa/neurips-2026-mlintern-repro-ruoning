"""Offline Space checklist verifier mirroring the official submission form's checks.py.

Usage:
    python3 tools/verify_space.py <space_dir> [--verdict verified|falsified|inconclusive] [--falsification-script PATH]
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

CODE_EXT = {".py", ".sh", ".ipynb", ".jl", ".r", ".cpp", ".cu", ".rs", ".js", ".ts"}
ENV_FILES = {"requirements.txt", "uv.lock", "pyproject.toml", "dockerfile", "environment.yml", "environment.yaml",
             "pipfile.lock", "poetry.lock", "conda-lock.yml", "pixi.lock", "requirements.lock", "setup.py"}
LOCK_FILES = {"uv.lock", "pipfile.lock", "poetry.lock", "conda-lock.yml", "pixi.lock", "requirements.lock"}
TEXT_EXT = {".py", ".sh", ".md", ".txt", ".json", ".jsonl", ".yaml", ".yml", ".toml", ".log", ".csv", ".tsv", ".ipynb",
            ".cfg", ".ini", ".html", ".js", ".ts", ".out", ".err", ""}

SECRET_RES = [
    ("Hugging Face token", re.compile(r"\bhf_[A-Za-z0-9]{34,}\b")),
    ("OpenAI key", re.compile(r"\bsk-(?:proj-)?[A-Za-z0-9_-]{32,}\b")),
    ("Anthropic key", re.compile(r"\bsk-ant-[A-Za-z0-9_-]{20,}\b")),
    ("GitHub token", re.compile(r"\b(?:ghp|gho|ghs|github_pat)_[A-Za-z0-9_]{30,}\b")),
    ("AWS access key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("Google API key", re.compile(r"\bAIza[0-9A-Za-z_-]{35}\b")),
    ("W&B key", re.compile(r"(?i)wandb[_-]?api[_-]?key\W{1,4}[0-9a-f]{40}\b")),
    ("private key", re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH |DSA )?PRIVATE KEY-----")),
]
EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}\b")
EMAIL_OK = re.compile(r"(?i)@(?:example\.(?:com|org)|users\.noreply\.github\.com|noreply\.|anthropic\.com$)|^noreply@|^no-reply@")
HOME_RE = re.compile(r"(?:/Users|/home)/([A-Za-z0-9._-]{2,})/")
HOME_OK = {"runner", "user", "ubuntu", "app", "root", "jovyan", "vscode", "codespace", "me", "username", "you"}

RESULTS_FILE_RE = re.compile(r"(^|/)([\w.-]*results|submission)\.(json|ya?ml)$")
REPORTED_WORDS = ("reported", "paper", "claimed", "expected", "target")
MEASURED_WORDS = ("measured", "reproduc", "ours", "observed", "replicat", "independent")


def _keys(obj, depth: int = 3) -> set[str]:
    if depth < 0:
        return set()
    if isinstance(obj, dict):
        out = {str(k).lower() for k in obj}
        for v in obj.values():
            out |= _keys(v, depth - 1)
        return out
    if isinstance(obj, list):
        out = set()
        for v in obj[:50]:
            out |= _keys(v, depth - 1)
        return out
    return set()


def check_dir(root: Path, verdict: str = "", falsification_script: str = "") -> int:
    files = {p.relative_to(root).as_posix(): p for p in sorted(root.rglob("*")) if p.is_file()}
    readme = (root / "README.md").read_text() if (root / "README.md").is_file() else ""

    status = []

    def report(key: str, lvl: str, msg: str):
        status.append((key, lvl, msg))
        print(f"  [{lvl.upper():4s}] {key:18s}: {msg}")

    print(f"=== Verifying {root} ({len(files)} files) ===")

    # 1. Code
    code = [p for p in files if Path(p).suffix.lower() in CODE_EXT and Path(p).name.lower() != "app.py"]
    report("code", "pass" if code else "fail", f"{len(code)} files ({', '.join(code[:4])})" if code else "no code files")

    # 2. Environment + exact_env
    env = [p for p in files if Path(p).name.lower() in ENV_FILES]
    exact = [p for p in env if Path(p).name.lower() in LOCK_FILES or Path(p).name.lower() == "dockerfile"]
    report("environment", "pass" if env else "fail", ", ".join(env) if env else "missing")
    report("exact_env", "pass" if exact else "warn", ", ".join(exact) if exact else "no lockfile/Dockerfile yet")

    # 3. Results table + results.json
    has_table = bool(re.search(r"^\s*\|.*\|\s*$\n^\s*\|\s*:?-{3,}", readme, re.M))
    report("results_table", "pass" if has_table else "fail", "found in README.md" if has_table else "missing markdown table in README")

    res_files = [p for p in files if RESULTS_FILE_RE.search(p.lower())]
    rf_ok = False
    for p in res_files:
        if p.endswith(".json"):
            data = json.loads(files[p].read_text())
            ks = _keys(data)
            if any(w in k for k in ks for w in REPORTED_WORDS) and any(w in k for k in ks for w in MEASURED_WORDS):
                rf_ok = True
                report("results_file", "pass", f"{p} has paper + measured keys")
                break
    if not rf_ok:
        report("results_file", "warn", f"no valid results.json found (checked {res_files})")

    # 4. Logs
    logs = [p for p in files if Path(p).suffix.lower() in {".log", ".out", ".err"} or re.search(r"(^|/)logs?/", p.lower())]
    report("logs", "pass" if logs else "warn", f"{len(logs)} log files" if logs else "no local logs (check linked HF dataset)")

    # 5. Verdict in README
    if verdict:
        in_readme = bool(re.search(rf"\b{re.escape(verdict)}\b", readme, re.I))
        report("verdict", "pass" if in_readme else "warn", f"'{verdict}' {'found' if in_readme else 'missing'} in README.md")

    # 6. Falsification script
    if verdict == "falsified":
        if falsification_script and falsification_script in files:
            report("falsification", "pass", f"{falsification_script} exists")
        else:
            report("falsification", "fail", f"missing script '{falsification_script}'")

    # 7. Secrets + PII
    sec_hits, email_hits, home_hits = [], [], []
    for rel, path in files.items():
        if Path(rel).suffix.lower() not in TEXT_EXT or path.stat().st_size > 2_000_000:
            continue
        try:
            text = path.read_text(errors="strict")
        except Exception:
            continue
        for name, rx in SECRET_RES:
            if rx.search(text):
                sec_hits.append(f"{name} in {rel}")
        for e in set(EMAIL_RE.findall(text)):
            if not EMAIL_OK.search(e) and not re.search(r"\.(png|jpe?g|gif|svg|webp)$", e, re.I):
                email_hits.append(f"{e} in {rel}")
        for h in set(HOME_RE.findall(text)):
            if h.lower() not in HOME_OK:
                home_hits.append(f"/{h}/ in {rel}")

    report("secrets", "fail" if sec_hits else "pass", "; ".join(sec_hits[:3]) if sec_hits else "none")
    pii = email_hits + home_hits
    report("personal_data", "warn" if pii else "pass", "; ".join(pii[:5]) if pii else "clean")

    # 8. Check for unfilled TODO/placeholder markers
    todo_hits = re.findall(r"\[USER_TODO[^\]]*\]", readme)
    if todo_hits:
        report("user_sections", "info", f"{len(todo_hits)} user-written placeholder(s) remaining in README.md")

    return 1 if any(lvl == "fail" for _, lvl, _ in status) else 0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("space_dir", type=Path)
    ap.add_argument("--verdict", default="")
    ap.add_argument("--falsification-script", default="")
    args = ap.parse_args()
    sys.exit(check_dir(args.space_dir, args.verdict, args.falsification_script))


if __name__ == "__main__":
    main()
