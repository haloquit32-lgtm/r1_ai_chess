#!/usr/bin/env python3
"""Upload the repo tree to GitHub via the REST API (the same flow as upload_to_github.ps1).

    GH_TOKEN=ghp_... python3 tools/upload_to_github.py [--dir .] [--repo owner/name]

Replaces the whole tree of the branch (no base_tree), commits, tags v<version.txt>
and dispatches the release workflow.
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import sys
import time
import urllib.error
import urllib.request

SKIP_DIRS = {".git", "build", "dist", "__pycache__", ".vs", "out"}
SKIP_EXT = {".zip", ".pyc", ".pyo", ".obj", ".o", ".pdb"}


def gh(token, method, url, body=None):
    data = None
    headers = {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
        "User-Agent": "chessvlm-upload",
    }
    if body is not None:
        data = json.dumps(body).encode()
        headers["Content-Type"] = "application/json; charset=utf-8"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=180) as r:
            raw = r.read()
            return json.loads(raw) if raw else {}
    except urllib.error.HTTPError as e:
        msg = e.read().decode(errors="replace")
        raise RuntimeError(f"{method} {url} -> {e.code}: {msg[:400]}") from None


def collect(root):
    out = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS]
        for fn in filenames:
            if os.path.splitext(fn)[1].lower() in SKIP_EXT:
                continue
            full = os.path.join(dirpath, fn)
            rel = os.path.relpath(full, root).replace(os.sep, "/")
            out.append((full, rel))
    out.sort(key=lambda p: p[1])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=".")
    ap.add_argument("--repo", default="haloquit32-lgtm/r1_ai_chess")
    ap.add_argument("--branch", default="main")
    ap.add_argument("--token", default=os.environ.get("GH_TOKEN", ""))
    ap.add_argument("--no-wait", action="store_true")
    a = ap.parse_args()

    token = a.token.strip().strip('"').strip("'")
    if not token:
        sys.exit("no token: set GH_TOKEN")
    root = os.path.abspath(a.dir)
    ver = open(os.path.join(root, "version.txt"), encoding="utf-8").read().strip()
    print(f"folder {root}  version {ver}")

    api = f"https://api.github.com/repos/{a.repo}"

    ref = gh(token, "GET", f"{api}/git/ref/heads/{a.branch}")
    base_sha = ref["object"]["sha"]
    print("current commit:", base_sha[:7])

    files = collect(root)
    print("files to upload:", len(files))

    tree = []
    for i, (full, rel) in enumerate(files, 1):
        b64 = base64.b64encode(open(full, "rb").read()).decode()
        blob = gh(token, "POST", f"{api}/git/blobs", {"content": b64, "encoding": "base64"})
        mode = "100755" if rel.endswith((".ps1", ".sh")) else "100644"
        tree.append({"path": rel, "mode": mode, "type": "blob", "sha": blob["sha"]})
        if i % 10 == 0:
            print(f"  uploaded {i} of {len(files)}")

    tr = gh(token, "POST", f"{api}/git/trees", {"tree": tree})  # no base_tree: full replacement
    msg = (
        f"v{ver} - game check from the interface (start/mate/stalemate/draw hidden), "
        "castling rights in FEN (arrows run square-centre to square-centre, e1->g1), "
        "launcher: no Hotkeys page / engine binds, updates via raw version.txt (no GitHub API 403), "
        "CNN retrained on chess.com piece sets + 26 board palettes"
    )
    nc = gh(token, "POST", f"{api}/git/commits", {"message": msg, "tree": tr["sha"], "parents": [base_sha]})
    gh(token, "PATCH", f"{api}/git/refs/heads/{a.branch}", {"sha": nc["sha"], "force": True})
    print("commit:", nc["sha"][:7])

    tag = f"v{ver}"
    tag_obj = gh(token, "POST", f"{api}/git/tags", {
        "tag": tag,
        "message": f"r1chess AI {ver}",
        "object": nc["sha"],
        "type": "commit",
        "tagger": {"name": "chessvlm-upload", "email": "chessvlm-upload@users.noreply.github.com",
                   "date": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())},
    })
    try:
        gh(token, "POST", f"{api}/git/refs", {"ref": f"refs/tags/{tag}", "sha": tag_obj["sha"]})
    except RuntimeError:
        gh(token, "PATCH", f"{api}/git/refs/tags/{tag}", {"sha": tag_obj["sha"], "force": True})
    print("tag pushed:", tag)

    try:
        gh(token, "POST", f"{api}/actions/workflows/release.yml/dispatches", {"ref": a.branch})
        print("workflow dispatched")
    except RuntimeError as e:
        print("dispatch:", e)

    if a.no_wait:
        return

    print("waiting for the build ...")
    run = None
    for k in range(90):
        time.sleep(10)
        runs = gh(token, "GET", f"{api}/actions/workflows/release.yml/runs?per_page=10")
        cand = [r for r in runs.get("workflow_runs", []) if r.get("head_sha") == nc["sha"]]
        if cand:
            run = cand[0]
        if run and run["status"] == "completed":
            break
        if k % 3 == 0:
            print("  status:", (run["status"] + " / " + str(run.get("conclusion"))) if run else "queued")
    if not run:
        sys.exit("workflow run not found")
    print("conclusion:", run["conclusion"], run["html_url"])
    if run["conclusion"] != "success":
        sys.exit(1)
    for _ in range(30):
        try:
            rel = gh(token, "GET", f"{api}/releases/tags/{tag}")
            print("release:", rel["html_url"])
            for asset in rel.get("assets", []):
                print("  asset:", asset["name"], asset["size"])
            return
        except RuntimeError:
            time.sleep(5)
    print("release not visible yet, tag:", tag)


if __name__ == "__main__":
    main()
