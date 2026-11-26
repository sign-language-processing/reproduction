"""Modal jobs for Sheela et al. 2022, "Indian Sign Language Translator" (Table IV).

manifest: hash every uploaded video in the shared datasets Volume and write a SHA-256 manifest.
"""

import modal

PAPER = "d69ec754"
SLUG = "isl-jntuh-2022"
DATA_ROOT = f"/datasets/{SLUG}"

app = modal.App(f"islt-{PAPER}")
datasets = modal.Volume.from_name("datasets", version=2)
cache = modal.Volume.from_name("huggingface-cache", version=2)
CACHE_ENV = {"HF_HOME": "/cache/huggingface", "HF_HUB_CACHE": "/cache/huggingface/hub"}
data_image = modal.Image.debian_slim(python_version="3.11").env(CACHE_ENV)


@app.function(
    image=data_image,
    volumes={"/datasets": datasets, "/cache/huggingface": cache},
    cpu=8,
    timeout=2 * 3600,
)
def manifest():
    """Write MANIFEST.sha256 and manifest.json for the videos uploaded by data.sh. Safe to re-run."""
    import collections
    import hashlib
    import json
    import os

    lines, size, per_class = [], 0, collections.Counter()
    for folder, _, names in sorted(os.walk(f"{DATA_ROOT}/videos")):
        for name in sorted(names):
            path = f"{folder}/{name}"
            digest = hashlib.sha256()
            with open(path, "rb") as handle:
                for block in iter(lambda: handle.read(1 << 20), b""):
                    digest.update(block)
            lines.append(f"{digest.hexdigest()}  {os.path.relpath(path, DATA_ROOT)}\n")
            size += os.path.getsize(path)
            per_class[os.path.basename(folder)] += 1
    with open(f"{DATA_ROOT}/MANIFEST.sha256", "w", encoding="utf-8") as file:
        file.writelines(lines)
    summary = {
        "slug": SLUG,
        "files": len(lines),
        "bytes": size,
        "classes": len(per_class),
        "files_per_class": dict(sorted(per_class.items())),
    }
    with open(f"{DATA_ROOT}/manifest.json", "w", encoding="utf-8") as file:
        json.dump(summary, file, indent=1)
    datasets.commit()
    print(json.dumps(summary))
