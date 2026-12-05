"""Fetch only 10 frozen DL3DV benchmark scenes; reuse existing raw scenes.

Run --dry-run before --download. This script never removes source data.
"""
import argparse
import hashlib
import json
from pathlib import Path
import time
from urllib.request import Request, urlopen


def digest_file(path):
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            sha.update(block)
    return sha.hexdigest()


def verify(path, item):
    if not path.is_file() or path.stat().st_size != item["size"]:
        return False
    oid = item.get("lfs", {}).get("oid", "")
    return not (len(oid) == 64) or digest_file(path) == oid


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--previous-raw", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--token-file", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--download", action="store_true")
    args = parser.parse_args()

    plan = json.loads(args.plan.read_text(encoding="utf-8"))
    summary = json.loads((args.inventory / "summary.json").read_text(encoding="utf-8"))
    scenes = plan["scene_ids"]
    revision = plan["dataset_revision"]
    if (plan["dataset"] != "dl3dv" or len(scenes) != 10 or len(set(scenes)) != 10
            or plan["population_count"] != 140 or summary["scene_count"] != 140
            or summary["dataset_revision"] != revision):
        raise ValueError("Frozen scene plan and 140-scene inventory do not match")
    records = []
    for scene in scenes:
        record = json.loads((args.inventory / f"{scene}.json").read_text(encoding="utf-8"))
        if record["scene"] != scene or record["revision"] != revision:
            raise ValueError(f"Wrong inventory entry: {scene}")
        records.append(record)
    total_download = 0
    for record in records:
        scene = record["scene"]
        previous = args.previous_raw / scene
        target = args.output / scene
        reuse = previous.is_dir()
        if target.is_symlink() and target.resolve() != previous.resolve():
            raise ValueError(f"Unexpected symlink target: {target}")
        if reuse and target.exists() and not target.is_symlink():
            raise ValueError(f"Refusing to replace existing directory: {target}")
        if target.is_symlink() and not reuse:
            raise ValueError(f"Broken source symlink: {target}")
        for item in record["files"]:
            relative = Path(item["path"])
            if (relative.is_absolute() or ".." in relative.parts or relative.parts[0] != scene
                    or item["size"] <= 0):
                raise ValueError(f"Unexpected inventory file: {relative}")
            existing = (previous if reuse else target) / Path(*relative.parts[1:])
            if not verify(existing, item):
                if reuse:
                    raise ValueError(f"Previously downloaded scene incomplete: {existing}")
                if existing.exists():
                    raise ValueError(f"Existing file failed validation; leaving untouched: {existing}")
                total_download += item["size"]
        print(f"{scene}: {'reuse existing raw directory' if reuse else 'download missing files'}", flush=True)
    print(f"Missing download: {total_download / 1024**3:.2f} GiB", flush=True)
    if total_download > 2 * 1024**3:
        raise ValueError("Download budget exceeded; inspect before continuing")
    if args.dry_run:
        return

    token = args.token_file.read_text(encoding="utf-8").strip()
    if not token:
        raise ValueError("Empty Hugging Face access token")
    for record in records:
        scene = record["scene"]
        previous = args.previous_raw / scene
        target = args.output / scene
        if previous.is_dir():
            args.output.mkdir(parents=True, exist_ok=True)
            if not target.is_symlink():
                target.symlink_to(previous.resolve(), target_is_directory=True)
            print(f"Linked existing scene {scene}", flush=True)
            continue
        for item in record["files"]:
            relative = Path(item["path"])
            destination = args.output / relative
            if verify(destination, item):
                continue
            destination.parent.mkdir(parents=True, exist_ok=True)
            url = f"https://huggingface.co/datasets/DL3DV/DL3DV-Benchmark/resolve/{revision}/{relative.as_posix()}"
            temporary = destination.with_name(destination.name + ".part")
            for attempt in range(5):
                try:
                    request = Request(url, headers={"Authorization": f"Bearer {token}"})
                    with urlopen(request, timeout=120) as response, temporary.open("wb") as output:
                        for block in iter(lambda: response.read(4 * 1024 * 1024), b""):
                            output.write(block)
                    if not verify(temporary, item):
                        raise ValueError(f"Size/checksum mismatch: {relative}")
                    temporary.replace(destination)
                    break
                except Exception:
                    if attempt == 4:
                        raise
                    time.sleep(2 ** attempt)
        print(f"Downloaded/verified scene {scene}", flush=True)
    print("ALL TEN SELECTED DL3DV RAW SCENES READY", flush=True)


if __name__ == "__main__":
    main()
