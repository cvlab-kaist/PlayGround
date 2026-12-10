"""Pack the data directory for the Hugging Face Hub.

    python scripts/pack_data.py --data-root $PLAYGROUND_DATA --out hf_data
    python scripts/upload_to_hf.py --namespace <user-or-org> --data hf_data

The json files are copied as they are. The images (about 300k files, 53 GB) go into tar shards,
because the Hub limits the number of files in a repository. Only images the data refers to are
packed:

    crello_images/          the element artwork of every train and test design (`render_image`)
    crello_images_revised/  the full render of every train and test design (`<id>/layer_4.png`)
    cumulative/             the training canvases named in sft/*.json

After downloading, unpack in place:

    for t in data/images/*.tar; do tar -xf "$t" -C data/images && rm "$t"; done
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import tarfile

HERE = os.path.dirname(os.path.abspath(__file__))
JSON_DIRS = ("annotations", "retrieval", "sft")
IMAGE_DIRS = ("crello_images", "crello_images_revised", "cumulative")


def image_paths(root: str) -> dict[str, list[str]]:
    """{images/ subdirectory: sorted paths relative to images/} of everything the data refers to."""
    paths = set()
    for split in ("train", "test"):
        for e in json.load(open(os.path.join(root, "annotations", f"{split}_curated.json"))):
            did = e["id"].split("__")[0]
            paths.update(f"crello_images/{p}" for p in e["render_image"] if p)
            paths.add(f"crello_images_revised/{did}/layer_4.png")
    for name in ("planner_train.json", "predictor_train.json", "retrieval_agent_train.json"):
        for r in json.load(open(os.path.join(root, "sft", name))):
            im = r.get("image") or []
            paths.update([im] if isinstance(im, str) else im)
    out = {d: [] for d in IMAGE_DIRS}
    for p in sorted(paths):
        out[p.split("/", 1)[0]].append(p)
    return out


def pack(images: str, paths: list[str], prefix: str, out: str, shard_bytes: int) -> None:
    shard, size, tar, n = 0, 0, None, 0
    for p in paths:
        src = os.path.join(images, p)
        if tar is None or size >= shard_bytes:
            if tar is not None:
                tar.close()
                print(f"  {name}: {n} files, {size / 1e9:.2f} GB", flush=True)
                shard += 1
            name = os.path.join(out, f"{prefix}-{shard:05d}.tar")
            tar, size, n = tarfile.open(name, "w"), 0, 0
        info = tar.gettarinfo(src, arcname=p)
        with open(src, "rb") as fh:
            tar.addfile(info, fh)
        size += info.size
        n += 1
    if tar is not None:
        tar.close()
        print(f"  {name}: {n} files, {size / 1e9:.2f} GB", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--shard-gb", type=float, default=2.0, help="tar shard size")
    ap.add_argument("--limit", type=int, default=0,
                    help="pack only the first N images of each folder (a dry run)")
    a = ap.parse_args()

    for d in JSON_DIRS:
        os.makedirs(os.path.join(a.out, d), exist_ok=True)
        for f in sorted(os.listdir(os.path.join(a.data_root, d))):
            if f.endswith(".json"):
                shutil.copyfile(os.path.join(a.data_root, d, f), os.path.join(a.out, d, f))
    shutil.copyfile(os.path.join(HERE, "model_cards", "data.md"), os.path.join(a.out, "README.md"))
    shutil.copyfile(os.path.join(HERE, "model_cards", "CDLA-Permissive-2.0.txt"),
                    os.path.join(a.out, "LICENSE"))

    os.makedirs(os.path.join(a.out, "images"), exist_ok=True)
    images = os.path.join(a.data_root, "images")
    missing = []
    for d, paths in image_paths(a.data_root).items():
        if a.limit:
            paths = paths[: a.limit]
        missing += [p for p in paths if not os.path.isfile(os.path.join(images, p))]
        if missing:
            raise SystemExit(f"{len(missing)} referenced images are missing, e.g. {missing[:3]}")
        print(f"{d}: {len(paths)} files", flush=True)
        pack(images, paths, d, os.path.join(a.out, "images"), int(a.shard_gb * 1e9))


if __name__ == "__main__":
    main()
