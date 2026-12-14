"""Modal jobs for Bejarano et al. 2022, PeruSIL (Table 2).

populate_pucp: copy PUCP-DGI (27 videos and SRTs) from the authors' repository at the pinned
commit to /datasets/pucp-dgi and write its manifest.
manifest: write MANIFEST.sha256 for one dataset directory (used after data.sh uploads AEC).
"""

import modal

REPO = "https://github.com/gissemari/PeruvianSignLanguage"
COMMIT = "0aabaeda93551e982496e9ae075175437cfdbfdb"
CACHE_ENV = {"HF_HOME": "/cache/huggingface", "HF_HUB_CACHE": "/cache/huggingface/hub"}

app = modal.App("perusil-bce54ad9")
datasets = modal.Volume.from_name("datasets", version=2)
cache = modal.Volume.from_name("huggingface-cache", version=2)
data_image = (
    modal.Image.debian_slim(python_version="3.11").apt_install("git").env(CACHE_ENV)
)
VOLUMES = {"/datasets": datasets, "/cache/huggingface": cache}


@app.function(image=data_image, volumes=VOLUMES, timeout=3600)
def manifest(slug: str):
    """Write /datasets/<slug>/MANIFEST.sha256 over every file below it. Safe to re-run."""
    import hashlib
    import os

    root, lines = f"/datasets/{slug}", []
    for folder, _, names in sorted(os.walk(root)):
        for name in sorted(names):
            path = f"{folder}/{name}"
            if path == f"{root}/MANIFEST.sha256":
                continue
            digest = hashlib.sha256()
            with open(path, "rb") as handle:
                for block in iter(lambda: handle.read(1 << 20), b""):
                    digest.update(block)
            lines.append(f"{digest.hexdigest()}  {os.path.relpath(path, root)}\n")
    with open(f"{root}/MANIFEST.sha256", "w", encoding="utf-8") as file:
        file.writelines(lines)
    datasets.commit()
    print(f"{slug}: {len(lines)} files")
    return len(lines)


@app.function(image=data_image, volumes=VOLUMES, timeout=3600)
def populate_pucp():
    """Sparse-checkout Data/PUCP_PSL_DGI156/{Videos/original,SRT} at COMMIT into /datasets/pucp-dgi."""
    import shutil
    import subprocess

    def git(*args, cwd="/tmp/repo"):
        subprocess.run(["git", *args], cwd=cwd, check=True)

    git("clone", "--filter=blob:none", "--no-checkout", REPO, "/tmp/repo", cwd="/tmp")
    git(
        "sparse-checkout",
        "set",
        "--no-cone",
        "Data/PUCP_PSL_DGI156/Videos/original",
        "Data/PUCP_PSL_DGI156/SRT",
    )
    git("checkout", COMMIT)
    for part in ("Videos/original", "SRT"):
        target = f"/datasets/pucp-dgi/{part}"
        shutil.rmtree(target, ignore_errors=True)
        shutil.copytree(f"/tmp/repo/Data/PUCP_PSL_DGI156/{part}", target)
    with open("/datasets/pucp-dgi/SOURCE.txt", "w", encoding="utf-8") as file:
        file.write(
            f"{REPO} at {COMMIT}: Data/PUCP_PSL_DGI156/Videos/original and Data/PUCP_PSL_DGI156/SRT\n"
        )
    datasets.commit()
    return manifest.local("pucp-dgi")
