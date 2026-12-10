"""Remove personal data from logs and agent traces before publishing.

Usage:
  uv run tools/scrub.py SRC [SRC ...] --out DIR    # write scrubbed copies into DIR
  uv run tools/scrub.py PATH [PATH ...] --check     # exit 1 if anything personal remains

Personal terms are never hard-coded here (this file gets published). They come from:
  - auto-detection: $USER, $HOME, the hostname, the Windows user (/mnt/c/Users/<name>),
    `git config user.email` / `user.name`;
  - an optional gitignored file `.scrub_terms` (one literal term per line).
Generic patterns: e-mail addresses, HF / OpenAI / Anthropic / GitHub tokens, Windows host names.
"""
import argparse, getpass, os, re, socket, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def personal_terms():
    t = {getpass.getuser(), str(Path.home()), socket.gethostname()}
    for k in ("user.email", "user.name"):
        try:
            v = subprocess.run(["git", "-C", str(ROOT), "config", k], capture_output=True, text=True).stdout.strip()
            if v:
                t.add(v)
        except OSError:
            pass
    users = Path("/mnt/c/Users")
    if users.is_dir():
        for p in users.iterdir():
            if p.name not in {"Public", "Default", "Default User", "All Users", "desktop.ini"}:
                t.add(p.name)
    f = ROOT / ".scrub_terms"
    if f.exists():
        t |= {l.strip() for l in f.read_text().splitlines() if l.strip() and not l.startswith("#")}
    return sorted((x for x in t if len(x) >= 3), key=len, reverse=True)  # longest first: paths before names


HOME_OK = {"runner", "user", "ubuntu", "app", "root", "jovyan", "vscode", "codespace", "me", "username", "you"}

GENERIC = [
    (re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"), "<email>"),
    (re.compile(r"\bhf_[A-Za-z0-9]{20,}"), "<hf_token>"),
    (re.compile(r"\bsk-(?:proj-|ant-)?[A-Za-z0-9_-]{20,}"), "<api_key>"),
    (re.compile(r"\b(?:gh[pousr]|github_pat)_[A-Za-z0-9_]{30,}"), "<gh_token>"),
    (re.compile(r"\bAKIA[0-9A-Z]{16}\b"), "<aws_key>"),
    (re.compile(r"\bAIza[0-9A-Za-z_-]{35}\b"), "<google_key>"),
    (re.compile(r"\bDESKTOP-[A-Z0-9]{5,}\b"), "<host>"),
    (re.compile(r"/mnt/c/Users/([A-Za-z0-9._-]{2,})/"), lambda m: m.group(0) if m.group(1).lower() in HOME_OK else "/mnt/c/Users/user/"),
    (re.compile(r"(?:/Users|/home)/([A-Za-z0-9._-]{2,})/"), lambda m: m.group(0) if m.group(1).lower() in HOME_OK else "/home/user/"),
    (re.compile(r"## User profile\n.*?(?=\n## Environment)", re.S), "## User profile\n\n<redacted>"),
    (re.compile(r"## User profile\\n.*?(?=\\n## Environment)"), "## User profile\\n\\n<redacted>"),
]


def build():
    subs = []
    for term in personal_terms():
        if term.startswith("/"):
            subs.append((re.compile(re.escape(term)), "/home/user" if term == str(Path.home()) else "<path>"))
        else:
            subs.append((re.compile(re.escape(term), re.IGNORECASE), "<user>"))
    return GENERIC + subs  # generic first, so e-mails are replaced whole


def scrub(text, subs):
    n = 0
    for rx, rep in subs:
        if callable(rep):
            def _wrap(m, fn=rep):
                nonlocal n
                r = fn(m)
                if r != m.group(0):
                    n += 1
                return r
            text = rx.sub(_wrap, text)
        else:
            text, k = rx.subn(rep, text)
            n += k
    return text, n


def files(paths):
    for p in map(Path, paths):
        yield from (sorted(q for q in p.rglob("*") if q.is_file()) if p.is_dir() else [p])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--out")
    g.add_argument("--check", action="store_true")
    a = ap.parse_args()
    subs = build()
    total = 0
    for f in files(a.paths):
        try:
            text = f.read_text(errors="strict")
        except (UnicodeDecodeError, OSError):
            print(f"skip (binary): {f}", file=sys.stderr)
            continue
        new, n = scrub(text, subs)
        total += n
        if a.check:
            if n:
                print(f"{n:6d} hits  {f}")
        else:
            dst = Path(a.out) / f.name
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_text(new)
            print(f"{n:6d} replaced  {f} -> {dst}")
    print(f"total: {total}")
    sys.exit(1 if a.check and total else 0)


if __name__ == "__main__":
    main()
