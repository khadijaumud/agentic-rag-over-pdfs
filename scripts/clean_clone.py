"""Clean-clone test: does `docker compose up` work from what is actually committed?

Unlike a plain directory copy, this runs `git clone`, so files that exist only in
your working tree (an uncommitted PDF, a local .env) are NOT present. It then
starts the stack under a throw-away Compose project on free ports with its own
volumes, checks it, restarts the app to prove data lives on volumes, and removes
everything again.

    python scripts/clean_clone.py                  # tests the committed HEAD of this repo
    python scripts/clean_clone.py --url https://github.com/<user>/<repo>.git
    python scripts/clean_clone.py --no-docker      # only the git/file/secret checks (fast)

No API key is needed: the stack must start and serve the seeded reports without one.
Chat itself needs a key and is not tested here.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import socket
import stat
import subprocess
import sys
import tempfile
import time
import urllib.request
import uuid
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
EXPECTED_PDFS = 14
SECRET_PATTERNS = [
    re.compile(r"AIza[0-9A-Za-z_\-]{35}"),      # Google API key
    re.compile(r"gsk_[0-9A-Za-z]{20,}"),         # Groq key
    re.compile(r"sk-[0-9A-Za-z]{32,}"),          # generic secret key
]
results: list[tuple[str, bool, str]] = []


def check(name: str, ok: bool, detail: str = "") -> bool:
    results.append((name, ok, detail))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""), flush=True)
    return ok


def run(cmd: list[str], cwd: Path | None = None, check_rc: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, cwd=cwd, check=check_rc, text=True, capture_output=False)


def rmtree(path: Path) -> None:
    """Delete a directory even when git left read-only files (Windows)."""
    def fix(func, p, *_):
        os.chmod(p, stat.S_IWRITE)
        func(p)
    try:
        shutil.rmtree(path, onexc=fix)          # Python 3.12+
    except TypeError:
        shutil.rmtree(path, onerror=fix)


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def get_json(url: str, timeout: float = 10):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def get_text(url: str, timeout: float = 10) -> str:
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return r.read().decode("utf-8", errors="replace")


def wait_healthy(port: int, seconds: int) -> dict | None:
    deadline = time.time() + seconds
    while time.time() < deadline:
        try:
            h = get_json(f"http://localhost:{port}/health", timeout=5)
            if h.get("status") == "ok":
                return h
        except Exception:
            pass
        time.sleep(5)
    return None


def file_checks(clone: Path) -> None:
    check(".env.example is committed", (clone / ".env.example").is_file())
    check("no .env in the clone", not (clone / ".env").exists())
    check("docker-compose.yml is committed", (clone / "docker-compose.yml").is_file())
    db = clone / "data" / "rag_database.db"
    check("seed database is committed and is not a Git LFS pointer",
          db.is_file() and db.stat().st_size > 100_000, f"{db.stat().st_size if db.is_file() else 0} bytes")
    pdfs = list((clone / "starter" / "data" / "pdfs").glob("*.pdf"))
    check(f"{EXPECTED_PDFS} seed PDFs are committed", len(pdfs) == EXPECTED_PDFS, f"found {len(pdfs)}")

    hits: list[str] = []
    for p in clone.rglob("*"):
        if ".git" in p.parts or not p.is_file() or p.suffix in {".pdf", ".db", ".png", ".jpg", ".ico", ".woff2"}:
            continue
        if p.stat().st_size > 2_000_000:
            continue
        try:
            text = p.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        for pat in SECRET_PATTERNS:
            if pat.search(text):
                hits.append(str(p.relative_to(clone)))
                break
    check("no API-key-looking strings in committed text files", not hits, ", ".join(hits[:5]))

    ignore = (clone / ".gitignore").read_text(encoding="utf-8", errors="ignore") if (clone / ".gitignore").exists() else ""
    check(".env is git-ignored", re.search(r"^\.env\s*$", ignore, re.M) is not None)


def docker_checks(clone: Path, build_timeout: int, health_timeout: int) -> None:
    project = f"rag_clean_{uuid.uuid4().hex[:8]}"
    api_port, qdrant_port = free_port(), free_port()
    compose_file = clone / "docker-compose.yml"
    text = compose_file.read_text(encoding="utf-8")
    text = text.replace('"6333:6333"', f'"{qdrant_port}:6333"').replace('"8000:8000"', f'"{api_port}:8000"')
    compose_file.write_text(text, encoding="utf-8")
    # A clean machine has no .env: Compose must still start (the key is optional here).
    base = ["docker", "compose", "-p", project]
    try:
        up = subprocess.run(base + ["up", "--build", "-d"], cwd=clone, timeout=build_timeout)
        if not check("docker compose up --build -d", up.returncode == 0):
            return
        t0 = time.time()
        health = wait_healthy(api_port, health_timeout)
        if not check("GET /health becomes ok", health is not None, f"{time.time() - t0:.0f}s"):
            subprocess.run(base + ["logs", "--tail=60", "rag-app"], cwd=clone)
            return
        check(f"all {EXPECTED_PDFS} reports ready",
              health.get("ready_documents") == EXPECTED_PDFS, f"ready={health.get('ready_documents')}")
        check("vector index was rebuilt from the database",
              bool(health.get("vector_indexed_chunks")), f"chunks={health.get('vector_indexed_chunks')}")
        docs = get_json(f"http://localhost:{api_port}/documents")
        check("GET /documents lists the reports", len(docs) == EXPECTED_PDFS, f"{len(docs)} documents")
        check("web UI is served", "Research Desk" in get_text(f"http://localhost:{api_port}/"))

        subprocess.run(base + ["restart", "rag-app"], cwd=clone, check=False)
        health2 = wait_healthy(api_port, health_timeout)
        check("data survives a container restart (volumes)",
              health2 is not None and health2.get("ready_documents") == EXPECTED_PDFS)

        image = f"{project}-rag-app"
        probe = subprocess.run(
            ["docker", "run", "--rm", "--entrypoint", "sh", image, "-c",
             "test ! -f /app/.env && ! env | grep -Eq '^(GEMINI|GROQ)_API_KEY=.+'"],
            capture_output=True, text=True)
        check("image contains no .env and no API key variables", probe.returncode == 0, probe.stderr.strip()[:120])
    except subprocess.TimeoutExpired:
        check("docker compose finished within the time limit", False, f"> {build_timeout}s")
    finally:
        subprocess.run(base + ["down", "-v", "--remove-orphans"], cwd=clone, check=False)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default=None, help="clone this URL instead of the local repository's HEAD")
    ap.add_argument("--no-docker", action="store_true", help="skip the Docker part")
    ap.add_argument("--build-timeout", type=int, default=1800, help="seconds for docker compose up --build")
    ap.add_argument("--health-timeout", type=int, default=900, help="seconds to wait for /health")
    args = ap.parse_args()

    source = args.url or str(REPO)
    if not args.url:
        dirty = subprocess.run(["git", "status", "--porcelain"], cwd=REPO, capture_output=True, text=True).stdout.strip()
        if dirty:
            print("WARNING: uncommitted changes are NOT tested (only the committed HEAD is cloned):")
            print("\n".join("   " + line for line in dirty.splitlines()[:10]))
    workdir = Path(tempfile.mkdtemp(prefix="rag-clean-clone-"))
    clone = workdir / "project"
    try:
        run(["git", "clone", "--quiet", source, str(clone)])
        head = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=clone, capture_output=True, text=True).stdout.strip()
        print(f"Testing commit {head} cloned from {source}\n")
        file_checks(clone)
        if args.no_docker:
            print("\n(Docker part skipped)")
        else:
            docker_checks(clone, args.build_timeout, args.health_timeout)
    finally:
        rmtree(workdir)

    failed = [n for n, ok, _ in results if not ok]
    print("\n" + ("CLEAN CLONE TEST PASSED" if not failed else f"CLEAN CLONE TEST FAILED: {len(failed)} check(s)"))
    for n in failed:
        print("  -", n)
    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(main())