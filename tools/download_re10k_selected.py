"""Fetch only the ten frozen RealEstate10K test-scene archives to HPC."""
import argparse
import hashlib
import json
import shutil
import tarfile
from pathlib import Path
from urllib.request import urlopen


def tree(repo, revision):
    url = f'https://huggingface.co/api/datasets/{repo}/tree/{revision}/tars?limit=1000'
    entries = {}
    while url:
        with urlopen(url, timeout=120) as response:
            page = json.load(response)
            links = response.headers.get('Link', '')
        entries.update({Path(item['path']).name: item for item in page
                        if item.get('type') == 'file'})
        url = next((link.split('<', 1)[1].split('>', 1)[0]
                    for link in links.split(',') if 'rel="next"' in link), None)
    return entries


def inspect_archive(path, scene):
    with tarfile.open(path, 'r') as archive:
        members = archive.getmembers()
        if any(not (member.isfile() or member.isdir()) or member.name.startswith('/') or '..' in Path(member.name).parts
               for member in members):
            raise ValueError(f'Unexpected member or unsafe archive path: {scene}')
        metadata = [member for member in members
                    if member.name == f'{scene}/scene_meta.json']
        images = [member for member in members
                  if member.name.startswith(f'{scene}/images/') and member.name.endswith('.png')]
        if len(metadata) != 1 or len(images) < 28:
            raise ValueError(f'Missing metadata or too few image frames: {scene}')
        scene_data = json.load(archive.extractfile(metadata[0]))
        frames = scene_data.get('frames', [])
        if len(frames) != len(images):
            raise ValueError(f'Image/camera metadata mismatch for {scene}')
    return len(images)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text())
    scenes = plan['scene_ids']
    if len(scenes) != len(set(scenes)) or len(scenes) != 10:
        raise ValueError('Expected ten unique frozen scene IDs')
    roster_url = (f"https://huggingface.co/datasets/{plan['source']}/resolve/"
                  f"{plan['revision']}/test_scenes.txt")
    with urlopen(roster_url, timeout=120) as response:
        roster = response.read()
    if hashlib.sha256(roster).hexdigest() != plan['scene_list_sha256']:
        raise ValueError('Source scene roster differs from frozen selection')
    if not set(scenes) <= set(roster.decode().splitlines()):
        raise ValueError('Selected scene missing from published roster')
    entries = tree(plan['source'], plan['revision'])
    total = sum(entries[f'{scene}.tar']['size'] for scene in scenes)
    print(f'Ten pinned archives: {total / 1024**3:.2f} GiB', flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    for i, scene in enumerate(scenes, 1):
        filename = f'{scene}.tar'
        expected = entries[filename]['size']
        destination = args.output / filename
        if not destination.is_file() or destination.stat().st_size != expected:
            url = (f"https://huggingface.co/datasets/{plan['source']}/resolve/"
                   f"{plan['revision']}/tars/{filename}")
            temporary = args.output / f'{filename}.part'
            with urlopen(url, timeout=180) as response, temporary.open('wb') as output:
                shutil.copyfileobj(response, output, length=1024 * 1024)
            if temporary.stat().st_size != expected:
                raise ValueError(f'Download size differs for {filename}')
            temporary.replace(destination)
        count = inspect_archive(destination, scene)
        print(f'{i}/10 {scene}: {count} images verified', flush=True)
    print('ALL TEN REAL ESTATE ARCHIVES READY', flush=True)


if __name__ == '__main__':
    main()
