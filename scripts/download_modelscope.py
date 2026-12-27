"""Download a public ModelScope model (default: Qwen3.5-2B) and verify SHA256."""
from __future__ import annotations

import argparse
import hashlib
import json
import urllib.request
from pathlib import Path
from urllib.parse import quote

CHUNK = 8 * 1024 * 1024


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", default="Qwen/Qwen3.5-2B")
    parser.add_argument("--out-dir", default="/root/shared-nvme/models/Qwen3.5-2B")
    parser.add_argument("--skip-readme", action="store_true")
    args = parser.parse_args()

    api = (
        f"https://www.modelscope.cn/api/v1/models/{args.repo}/repo/files"
        "?Revision=master&Recursive=True"
    )
    request = urllib.request.Request(api, headers={"User-Agent": "curl/8.0"})
    with urllib.request.urlopen(request, timeout=60) as response:
        listing = json.load(response)
    if listing.get("Code") != 200:
        raise RuntimeError(f"ModelScope listing failed: {listing}")
    files = [f for f in listing["Data"]["Files"] if f.get("Type") == "blob"]
    print(f"repo={args.repo} files={len(files)}", flush=True)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for info in files:
        path = info["Path"]
        if args.skip_readme and path.lower().startswith("readme"):
            continue
        destination = out_dir / path
        destination.parent.mkdir(parents=True, exist_ok=True)
        expected_size = int(info.get("Size") or 0)
        expected_sha = info.get("Sha256") or ""
        if destination.exists() and destination.stat().st_size == expected_size:
            if not expected_sha:
                print(f"skip {path}; size matches", flush=True)
                continue
            digest = hashlib.sha256(destination.read_bytes()).hexdigest()
            if digest == expected_sha:
                print(f"skip {path}; sha256 matches", flush=True)
                continue
            print(f"redownload {path}; sha256 mismatch", flush=True)
        url = f"https://www.modelscope.cn/models/{args.repo}/resolve/master/{quote(path, safe='/')}"
        print(f"download {path} ({expected_size / 1e6:.1f} MB)", flush=True)
        hasher = hashlib.sha256()
        downloaded = 0
        request = urllib.request.Request(url, headers={"User-Agent": "curl/8.0"})
        with urllib.request.urlopen(request, timeout=120) as response, destination.open("wb") as handle:
            while True:
                chunk = response.read(CHUNK)
                if not chunk:
                    break
                handle.write(chunk)
                hasher.update(chunk)
                downloaded += len(chunk)
                if downloaded % (256 * 1024 * 1024) < CHUNK:
                    print(f"  {path}: {downloaded / 1e6:.0f}/{expected_size / 1e6:.0f} MB", flush=True)
        if expected_size and downloaded != expected_size:
            raise RuntimeError(f"size mismatch for {path}: {downloaded} != {expected_size}")
        digest = hasher.hexdigest()
        if expected_sha and digest != expected_sha:
            raise RuntimeError(
                f"sha256 mismatch for {path}: {digest} != {expected_sha}"
            )
        print(f"ok {path} sha256={digest}", flush=True)
    print("done", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
