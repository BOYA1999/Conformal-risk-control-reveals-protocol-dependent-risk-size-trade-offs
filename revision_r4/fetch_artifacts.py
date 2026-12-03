"""Download the tagged scientific assets and verify every extracted file."""
import argparse
import hashlib
import json
import time
import zipfile
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def matches(path, entry):
    return path.is_file() and path.stat().st_size == entry["bytes"] and digest(path) == entry["sha256"]


def download(entry, destination):
    if matches(destination, entry):
        return
    part = destination.with_suffix(destination.suffix + ".download")
    for attempt in range(3):
        try:
            offset = part.stat().st_size if part.exists() else 0
            headers = {"Range": f"bytes={offset}-"} if offset else {}
            with requests.get(entry["url"], headers=headers, stream=True, timeout=(30, 90)) as response:
                response.raise_for_status()
                append = offset > 0 and response.status_code == 206
                if append and not response.headers.get("Content-Range", "").startswith(f"bytes {offset}-"):
                    raise ValueError("Unexpected resumed response range")
                with part.open("ab" if append else "wb") as stream:
                    for block in response.iter_content(1024 * 1024):
                        stream.write(block)
            if not matches(part, entry):
                raise ValueError(f"Downloaded checksum or size mismatch for {entry['name']}")
            part.replace(destination)
            return
        except requests.RequestException:
            if attempt == 2:
                raise
            time.sleep(3 * (attempt + 1))


def install(entry, archive):
    root = ROOT.resolve()
    members = {item["path"]: item for item in entry["files"]}
    with zipfile.ZipFile(archive) as bundle:
        names = {name for name in bundle.namelist() if not name.endswith("/")}
        if names != set(members):
            raise ValueError("Archive file list differs from its manifest")
        for name, item in members.items():
            target = (ROOT / name).resolve()
            if not target.is_relative_to(root) or name.startswith(("/", "\\")):
                raise ValueError("Invalid archive destination")
            if matches(target, item):
                continue
            if target.exists():
                raise FileExistsError(f"Existing recorded file differs: {name}")
            target.parent.mkdir(parents=True, exist_ok=True)
            temporary = target.with_name(target.name + ".extracting")
            with bundle.open(name) as source, temporary.open("wb") as output:
                while block := source.read(1024 * 1024):
                    output.write(block)
            if not matches(temporary, item):
                raise ValueError(f"Extracted file mismatch: {name}")
            temporary.replace(target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", nargs="+", help="Asset names without .zip; default downloads all.")
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    manifest = json.loads((ROOT / "release_assets.json").read_text(encoding="utf-8"))
    entries = manifest["assets"]
    if args.assets:
        known = {Path(entry["name"]).stem for entry in entries}
        if not set(args.assets) <= known:
            parser.error("Unknown asset name")
        entries = [entry for entry in entries if Path(entry["name"]).stem in args.assets]
    cache = ROOT / "_downloads"
    if not args.verify_only:
        cache.mkdir(exist_ok=True)
    for entry in entries:
        if not args.verify_only:
            print("Downloading and verifying", entry["name"], flush=True)
            archive = cache / entry["name"]
            download(entry, archive)
            install(entry, archive)
        for item in entry["files"]:
            if not matches(ROOT / item["path"], item):
                raise ValueError(f"Recorded file absent or modified: {item['path']}")
        print("PASS", entry["name"], len(entry["files"]), "files", flush=True)


if __name__ == "__main__":
    main()
