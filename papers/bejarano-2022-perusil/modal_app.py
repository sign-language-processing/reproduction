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


# ---------------------------------------------------------------------------------------------
# Table 2 pipeline with the authors' code at COMMIT (environment from their enviroment.yml; torch
# 1.7.1 built for CUDA 11.0 instead of 10.1 so that it runs on Ampere GPUs).
# ---------------------------------------------------------------------------------------------
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
WORK = "/results/work"  # on the results Volume: os.listdir is name-sorted there, so instance IDs are reproducible
REPO_DIR = f"{WORK}/PeruvianSignLanguage"
CL_DIR = f"{REPO_DIR}/3.Classification/ChaLearn-2021-LAP"
LIST5 = "PENSAR,0\nVER,1\nSENTIR,2\nDECIR,3\nHACER,4\n"  # labels of the Table 2 prediction files (guess five-sign-list)
results = modal.Volume.from_name(
    "perusil-2022-results", create_if_missing=True, version=2
)
RUN_VOLUMES = {
    "/datasets": datasets.read_only(),
    "/results": results,
    "/cache/huggingface": cache,
}
# Modal's image builder no longer offers Python 3.9, so the authors' Python 3.9 environment is a virtualenv
# (/opt/py39) on a standalone CPython 3.9.7 installed by uv; Modal's runtime uses the image's Python 3.11.
PY39 = "/opt/py39/bin"
env_image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git", "libgl1", "libglib2.0-0", "libarchive-tools", "ffmpeg")
    .pip_install("uv==0.5.11")
    .run_commands(
        "uv python install 3.9.7 && uv venv --seed --python 3.9.7 /opt/py39",
        f"{PY39}/pip install --no-cache-dir setuptools==59.5.0",
        f"{PY39}/pip install --no-cache-dir torch==1.7.1+cu110 torchvision==0.8.2+cu110 "
        "-f https://download.pytorch.org/whl/torch_stable.html",
        f"{PY39}/pip install --no-cache-dir numpy==1.21.2 pandas==1.3.4 scikit-learn==1.0.1 scipy==1.7.1 pillow==8.4.0 matplotlib==3.4.3 protobuf==3.17.2 opencv-python==4.5.4.58 opencv-contrib-python==4.5.4.58 pysrt==1.1.2 scenedetect==0.5.6.1 av==12.0.0 pytorch-lightning==1.5.2 torchmetrics==0.6.0 tensorboard==2.7.0 tqdm==4.62.3",
        # av 8.0.3 (authors' pin) survives on PyPI only as source, which needs FFmpeg 4; 12.0.0 is the oldest
        # PyAV with a Python 3.9 wheel (deviation pyav-version).
        # MediaPipe 0.8.9 (authors' pin) is no longer on PyPI; 0.10.15 is the oldest available. It needs
        # protobuf 4, which the authors' TensorBoard 2.7 cannot use, so it gets its own environment used
        # only for ConvertVideoToDict.py (deviation mediapipe-version, decided at gate mediapipe-unavailable).
        "uv venv --seed --python 3.9.7 /opt/mp && /opt/mp/bin/pip install --no-cache-dir mediapipe==0.10.15 "
        "pandas==1.3.4",
    )
    .env(
        {
            **CACHE_ENV,
            "TORCH_HOME": "/cache/huggingface/torch",
            "MP_PYTHON": "/opt/mp/bin/python",
        }
    )
    .add_local_file(HERE / "prep.sh", "/app/prep.sh")
)


def run(cmd: str, cwd: str, log: str):
    """Run a command, tee it to log, fail on a non-zero exit."""
    import os
    import subprocess

    print(f"$ (cd {cwd} && {cmd})", flush=True)
    env = {
        **os.environ,
        "PATH": f"{PY39}:{os.environ['PATH']}",
    }  # `python` = authors' env
    with open(log, "w") as out:
        proc = subprocess.Popen(
            cmd,
            shell=True,
            cwd=cwd,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        for line in proc.stdout:
            out.write(line)
            if any(
                k in line
                for k in ("Error", "Traceback", "Accuracy for Test", "+ python")
            ):
                print(line, end="", flush=True)
    assert proc.wait() == 0, f"exit {proc.returncode}: {cmd} (see {log})"


KP_ARGS = {  # the ConvertVideoToDict.py calls of prep.sh, steps kp-aec and kp-pucp
    "aec": "--inputPath Data/AEC/Videos/SEGMENTED_SIGN/ --dict_output Data/AEC/Dataset/dict/ "
    "--keypoints_output Data/AEC/Dataset/keypoints/",
    "pucp": "--inputPath Data/PUCP_PSL_DGI156/Videos/SEGMENTED_SIGN/ "
    "--dict_output Data/PUCP_PSL_DGI156/Dataset/dict/ --keypoints_output Data/PUCP_PSL_DGI156/Dataset/keypoints/",
}


@app.function(
    image=env_image, volumes=RUN_VOLUMES, cpu=8, memory=16384, timeout=24 * 3600
)
def kp_step(ds: str):
    """One dataset's keypoint step (authors' ConvertVideoToDict.py) from a clean output state; marks kp-<ds> done."""
    import shutil

    base = {"aec": "Data/AEC", "pucp": "Data/PUCP_PSL_DGI156"}[ds]
    for partial in (
        "Dataset/dict",
        "Dataset/keypoints",
        "Videos/cropped",
    ):  # leftovers of an interrupted run
        shutil.rmtree(f"{REPO_DIR}/{base}/{partial}", ignore_errors=True)
    run(
        f"$MP_PYTHON 4.Translation/FrameToKeypoint/ConvertVideoToDict.py {KP_ARGS[ds]}",
        REPO_DIR,
        f"{WORK}/kp-{ds}.log",
    )
    Path(f"{REPO_DIR}/.prep_steps/kp-{ds}").touch()
    results.commit()
    return ds


@app.function(
    image=env_image, volumes=RUN_VOLUMES, cpu=8, memory=16384, timeout=24 * 3600
)
def prep():
    """Code-only checkout at COMMIT plus the mirrored data, then prep.sh. Skips if already prepared."""
    import os
    import shutil
    import subprocess

    done = f"{WORK}/PREP_DONE"
    if os.path.exists(done):
        return open(done).read()
    if os.path.exists(
        f"{REPO_DIR}/.prep_steps"
    ):  # resume: prep.sh skips finished steps
        # Keypoints per dataset in parallel containers (each dataset numbers its instances on its own).
        todo = [
            ds
            for ds in KP_ARGS
            if not os.path.exists(f"{REPO_DIR}/.prep_steps/kp-{ds}")
        ]
        print("keypoints:", list(kp_step.map(todo)), flush=True)
        results.reload()
        run("bash /app/prep.sh", REPO_DIR, f"{WORK}/prep-resume.log")
        return finish_prep(done)
    shutil.rmtree(WORK, ignore_errors=True)
    os.makedirs(WORK)
    sh = lambda *a, cwd=WORK: subprocess.run(list(a), cwd=cwd, check=True)  # noqa: E731
    sh("git", "clone", "--filter=blob:none", "--no-checkout", REPO, REPO_DIR)
    sh("git", "sparse-checkout", "set", "--no-cone", "/*", "!/Data/", cwd=REPO_DIR)
    sh("git", "checkout", COMMIT, cwd=REPO_DIR)
    aec, pucp = f"{REPO_DIR}/Data/AEC", f"{REPO_DIR}/Data/PUCP_PSL_DGI156"
    os.makedirs(f"{aec}/Videos", exist_ok=True)
    portal = "/datasets/perusil-aec/portal"
    sh(
        "bsdtar",
        "-xf",
        f"{portal}/2020-2021_LSP_peru1235_videos.rar",
        "-C",
        aec,
        "Videos/RawVideo",
    )
    sh(
        "bsdtar",
        "-xf",
        f"{portal}/XXXX_LSP_peru1235_SRT.rar",
        "-C",
        aec,
        "SRT/SRT_SIGN",
    )
    shutil.copytree("/datasets/pucp-dgi/Videos/original", f"{pucp}/Videos/original")
    shutil.copytree("/datasets/pucp-dgi/SRT", f"{pucp}/SRT")
    Path(f"{REPO_DIR}/Data/list5.csv").write_text(LIST5)
    results.commit()
    run("bash /app/prep.sh", REPO_DIR, f"{WORK}/prep.log")
    return finish_prep(done)


def finish_prep(done: str):
    import os

    counts = {
        s: len(os.listdir(f"{CL_DIR}/project/data/mp4/{s}"))
        for s in ("train", "val", "test")
    }
    Path(done).write_text(str(counts))
    results.commit()
    return str(counts)


@app.function(
    image=env_image,
    volumes=RUN_VOLUMES,
    gpu="A10G",
    cpu=8,
    memory=32768,
    timeout=6 * 3600,
)
def train_one(
    cnn: str, length: int, lr: str, stride: int, seed: int, tag: str = "full"
):
    """The authors' train.py then predict.py (arguments of their experiments.py) for one configuration and seed."""
    import glob
    import os

    version = f"{tag}_{cnn}_l{length}_lr{lr}_s{stride}_seed{seed}"
    out_dir = f"/results/{tag}/{version}"
    os.makedirs(out_dir, exist_ok=True)
    summary = f"{out_dir}/summary.csv"
    if os.path.exists(f"{out_dir}/DONE"):
        return open(f"{out_dir}/DONE").read()
    common = (
        f"--log_dir {out_dir}/log --dataset handcrop_poseflow --num_workers 4 --sequence_length {length} "
        f"--temporal_stride {stride} --learning_rate {lr} --gradient_clip_val=1 --gpus 1 --cnn {cnn} "
        f"--num_layers 4 --num_heads 8 --batch_size 4 --accumulate_grad_batches 8 --data_dir project/data/mp4 "
        f"--model VTN_HCPF --num_classes 5 --seed {seed} --version {version} --csv_name {summary}"
    )
    run(f"python train.py {common}", CL_DIR, f"{out_dir}/train.log")
    ckpts = sorted(
        glob.glob(f"{out_dir}/log/VTN_HCPF/{version}/checkpoints/bestLoggedModel*.ckpt")
    )
    assert ckpts, "no checkpoint written"
    run(
        f"python predict.py {common} --checkpoint {ckpts[-1]} --submission_template data/test_labels.csv "
        f"--out {out_dir}/predOutputs.csv --subject pucpSubject.csv",
        CL_DIR,
        f"{out_dir}/predict.log",
    )
    text = open(summary).read()
    Path(f"{out_dir}/DONE").write_text(text)
    results.commit()
    return text


CHECK = """
import torch, torchvision, pytorch_lightning, torchmetrics, cv2, pandas, sklearn, pysrt, scenedetect, av
from torchvision.io import read_video
print(torch.__version__, torchvision.__version__, pytorch_lightning.__version__, torchmetrics.__version__,
      cv2.__version__, av.__version__, torch.cuda.is_available())
frames, _, info = read_video("/tmp/clip.mp4", pts_unit="sec", start_pts=0, end_pts=1)
print("read_video", tuple(frames.shape), info)
"""


@app.function(image=env_image, volumes=RUN_VOLUMES, gpu="A10G", timeout=1200)
def check_env():
    """Import the pinned stack, decode one second of video through torchvision.io.read_video, run MediaPipe."""
    import subprocess

    subprocess.run(
        "bsdtar -xOf /datasets/perusil-aec/portal/2020-2021_LSP_peru1235_videos.rar "
        "Videos/RawVideo/ira_alegria.mp4 > /tmp/clip.mp4",
        shell=True,
        check=True,
    )
    Path("/tmp/check.py").write_text(CHECK)
    run("python /tmp/check.py", "/tmp", "/tmp/check.log")
    print(open("/tmp/check.log").read())
    mp = "import mediapipe as mp; print('mediapipe', mp.__version__, mp.solutions.holistic.Holistic)"
    subprocess.run(["/opt/mp/bin/python", "-c", mp], check=True)


@app.function(volumes={"/results": results}, timeout=24 * 3600)
def preflight_remote():
    """Full data preparation, then one configuration and seed end to end (rn18, length 15, lr 1e-4, stride 1, seed 11)."""
    print(prep.remote(), flush=True)
    return train_one.remote("rn18", 15, "1e-4", 1, 11, "preflight")


@app.local_entrypoint()
def preflight():
    """Spawn preflight_remote so that `modal run --detach` does not depend on the local client."""
    print("preflight call:", preflight_remote.spawn().object_id)


# Table 2: cnn x sequence length x learning rate x stride, seeds of the authors' summary CSVs
GRID = [
    (cnn, length, lr, stride, seed)
    for cnn in ("rn18", "rn34")
    for length in (10, 15)
    for lr in ("1e-4", "1e-5", "1e-6")
    for stride in (1, 2)
    for seed in (11, 21, 31)
]


@app.function(volumes={"/results": results}, timeout=24 * 3600)
def full_remote():
    """Every Table 2 configuration and seed; finished ones are skipped by train_one's DONE marker."""
    assert len(GRID) == 72
    out = list(train_one.starmap(GRID, return_exceptions=True))
    failed = [(g, repr(o)) for g, o in zip(GRID, out) if isinstance(o, Exception)]
    print(
        f"{len(GRID) - len(failed)} of {len(GRID)} done; failed: {failed}", flush=True
    )
    return failed


@app.local_entrypoint()
def full():
    print("full call:", full_remote.spawn().object_id)
