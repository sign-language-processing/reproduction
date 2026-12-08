"""Modal jobs for Sheela et al. 2022, "Indian Sign Language Translator" (Table IV).

manifest: hash every uploaded video in the shared datasets Volume and write a SHA-256 manifest.
download: fetch the complete dataset zip from the link in Modal secret `isl-jntuh-2022-download`
(key DOWNLOAD_URL), extract its videos into the Volume, then run manifest.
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


@app.function(
    image=data_image,
    volumes={"/datasets": datasets, "/cache/huggingface": cache},
    secrets=[modal.Secret.from_name("isl-jntuh-2022-download")],
    cpu=8,
    ephemeral_disk=512 * 1024,  # Modal minimum; the zip needs ~68 GB
    timeout=8 * 3600,
)
def download():
    """Download the zip in one sequential pass (the server's byte ranges are unreliable, so no
    resume), extract videos/<sign>/<file> over the existing upload, and rebuild the manifest.
    The link is a bearer credential: it is read from the secret and never printed or written."""
    import datetime
    import hashlib
    import json
    import os
    import urllib.request
    import zipfile

    archive, digest, size = "/tmp/isl.zip", hashlib.sha256(), 0
    started = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
    with urllib.request.urlopen(os.environ["DOWNLOAD_URL"], timeout=600) as response:
        expected = int(response.headers["Content-Length"])
        with open(archive, "wb") as out:
            for block in iter(lambda: response.read(8 << 20), b""):
                out.write(block)
                digest.update(block)
                size += len(block)
                if size % (4 << 30) < (8 << 20):
                    print(
                        f"downloaded {size / 1e9:.1f} of {expected / 1e9:.1f} GB",
                        flush=True,
                    )
    assert size == expected, f"short download: {size} of {expected} bytes"
    print(f"archive sha256 {digest.hexdigest()} bytes {size}", flush=True)

    extracted, names = 0, set()
    with zipfile.ZipFile(archive) as zf:  # extraction checks every member's CRC
        for info in zf.infolist():
            parts = info.filename.split("/")
            if info.is_dir() or parts[0] == "__MACOSX":
                continue
            # drop the top folder unnamed-7oxf5j4at0gso5k/
            relative = "/".join(parts[1:])
            target = f"{DATA_ROOT}/videos/{relative}"
            os.makedirs(os.path.dirname(target), exist_ok=True)
            with zf.open(info) as src, open(target, "wb") as dst:
                for block in iter(lambda: src.read(8 << 20), b""):
                    dst.write(block)
            names.add(relative)
            extracted += 1
    stale = [
        os.path.relpath(f"{folder}/{name}", f"{DATA_ROOT}/videos")
        for folder, _, files in os.walk(f"{DATA_ROOT}/videos")
        for name in files
        if os.path.relpath(f"{folder}/{name}", f"{DATA_ROOT}/videos") not in names
    ]
    assert not stale, f"files in the Volume but not in the archive: {stale[:20]}"
    with open(f"{DATA_ROOT}/download.json", "w", encoding="utf-8") as file:
        json.dump(
            {
                "started": started,
                "archive_bytes": size,
                "archive_sha256": digest.hexdigest(),
                "files": extracted,
            },
            file,
            indent=1,
        )
    datasets.commit()
    manifest.local()
