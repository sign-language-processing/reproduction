"""Modal jobs for Sheela et al. 2022, "Indian Sign Language Translator" (Table IV).

manifest: hash every uploaded video in the shared datasets Volume and write a SHA-256 manifest.
download: fetch the complete dataset zip from the link in Modal secret `isl-jntuh-2022-download`
(key DOWNLOAD_URL), extract its videos into the Volume, then run manifest.

Table IV pipeline (gate islt-protocol), all outputs under the Volume sheela-2022-results:
split: fixed video split (per sign 10 test videos, seed 0, identical files on one side).
frames: first 201 frames per video, MediaPipe hand mask, grayscale JPEG (one container per sign).
row: one Table IV row with the template's own scripts, skipping finished steps: cnn (retrain.py, GPU),
     predict (predict_spatial.py per sign, CPU, joined in sign order), lstm (rnn_train.py and
     rnn_eval.py per epoch count, GPU).
preflight / full: local entry points (modal run modal_app.py::preflight or ::full).
"""

from pathlib import Path

import modal

PAPER = "d69ec754"
SLUG = "isl-jntuh-2022"
DATA_ROOT = f"/datasets/{SLUG}"
HERE = Path(__file__).resolve().parent
TEMPLATE = "https://github.com/hthuwal/sign-language-gesture-recognition"
TEMPLATE_COMMIT = "23419bb6193a601f2165063d9bc8b51f7a48004a"
FRAMES = (
    201  # template video-to-frame.py: "assumption only first 200 frames are important"
)
MARGIN = 0.2  # hand box enlarged by 20 % of its size per side (guess mediapipe-output)
TEST_PER_SIGN = 10
ROWS = [(200, 4000), (500, 4000), (1000, 4000), (1000, 7000), (1000, 10000)]  # Table IV
EPOCHS = (75, 100)

app = modal.App(f"islt-{PAPER}")
datasets = modal.Volume.from_name("datasets", version=2)
cache = modal.Volume.from_name("huggingface-cache", version=2)
results = modal.Volume.from_name(
    "sheela-2022-results", create_if_missing=True, version=2
)
CACHE_ENV = {"HF_HOME": "/cache/huggingface", "HF_HUB_CACHE": "/cache/huggingface/hub"}
data_image = modal.Image.debian_slim(python_version="3.11").env(CACHE_ENV)
# Study base image release v26.02.02 for simple-video-utils, plus the MediaPipe pin used by
# papers/ben-abderrahmane-2025-temporal-to-spatial.
frames_image = (
    modal.Image.from_registry(
        "ghcr.io/sign-language-processing/reproduction@sha256:305b6165d306192996358ca312d9a751fa409f43063a76dc7758880a8f905291"
    )
    .pip_install("simple-video-utils==0.7.4", "av==18.1.1", "mediapipe==0.10.18")
    .env(CACHE_ENV)
)
# Last NVIDIA TensorFlow 1.15 image (Python 3.8) for the template's TF1/tflearn code. Modal's
# runtime needs its own Python, so the template runs through /usr/bin/python.
tf1_image = (
    modal.Image.from_registry(
        "nvcr.io/nvidia/tensorflow@sha256:9882254598d633bb2d6104787b5ea0bcb47b97aa56934192c28dc98ff7f6386a",
        add_python="3.11",
    )
    .run_commands(
        "/usr/bin/python -m pip install --no-cache-dir tflearn==0.5.0 tensorflow-hub==0.12.0 "
        "scikit-learn==1.0.2 tqdm==4.66.5",
        f"git clone {TEMPLATE} /template && git -C /template checkout {TEMPLATE_COMMIT}",
    )
    .add_local_dir(HERE / "patches", "/template/patches", copy=True)
    .run_commands(
        "git -C /template apply patches/01-rnn-train-epochs.patch patches/02-predict-spatial-frame-order.patch"
    )
    .env({**CACHE_ENV, "TFHUB_CACHE_DIR": "/results/tfhub"})
)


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


def assign_split(manifest_lines, test_per_sign=TEST_PER_SIGN, seed=0):
    """Per sign, shuffle groups of byte-identical videos and fill the test set to test_per_sign."""
    import collections
    import random

    groups = collections.defaultdict(lambda: collections.defaultdict(list))
    for line in manifest_lines:
        digest, path = line.rstrip("\n").split("  ", 1)
        parts = path.split("/")
        if len(parts) != 3 or not parts[2].lower().endswith(".mp4"):
            continue  # videos/.DS_Store
        groups[parts[1]][digest].append(parts[2])
    rng, split = random.Random(seed), {}
    for sign in sorted(groups):
        members = sorted(sorted(names) for names in groups[sign].values())
        rng.shuffle(members)
        test, train = [], []
        for names in members:
            (test if len(test) + len(names) <= test_per_sign else train).extend(names)
        assert len(test) == test_per_sign, (sign, len(test))
        stems = [Path(n).stem for n in test + train]
        assert len(stems) == len(set(stems)), f"frame names would collide in {sign}"
        split[sign] = {"train": sorted(train), "test": sorted(test)}
    return split


@app.function(
    image=data_image, volumes={"/datasets": datasets.read_only(), "/results": results}
)
def split():
    """Write /results/split.json from the dataset manifest. Deterministic; safe to re-run."""
    import hashlib
    import json

    with open(f"{DATA_ROOT}/MANIFEST.sha256", encoding="utf-8") as file:
        result = assign_split(file.readlines())
    text = json.dumps(result, indent=1, ensure_ascii=False)
    Path("/results/split.json").write_text(text, encoding="utf-8")
    results.commit()
    counts = {
        part: sum(len(v[part]) for v in result.values()) for part in ("train", "test")
    }
    print(
        json.dumps(
            {
                "signs": len(result),
                **counts,
                "sha256": hashlib.sha256(text.encode()).hexdigest(),
            }
        )
    )
    return result


def hand_mask(frame, hands, margin=MARGIN):
    """Black out everything outside the enlarged bounding boxes of the detected hands."""
    import numpy as np

    height, width = frame.shape[:2]
    mask = np.zeros((height, width), dtype=bool)
    for hand in hands or []:
        xs = [p.x * width for p in hand.landmark]
        ys = [p.y * height for p in hand.landmark]
        dx, dy = (max(xs) - min(xs)) * margin, (max(ys) - min(ys)) * margin
        x0, x1 = int(max(0, min(xs) - dx)), int(min(width, max(xs) + dx + 1))
        y0, y1 = int(max(0, min(ys) - dy)), int(min(height, max(ys) + dy + 1))
        mask[y0:y1, x0:x1] = True
    return frame * mask[..., None]


@app.function(
    image=frames_image,
    volumes={"/datasets": datasets.read_only(), "/results": results},
    cpu=4,
    memory=8192,
    timeout=6 * 3600,
)
def frames(sign: str, videos: dict, out: str = "/results/frames"):
    """Write <out>/<part>/<sign>/<stem>_frame_<n>.jpeg for the given videos ({part: [names]}).

    Mirrors template video-to-frame.py (first 201 frames, pad by repeating the last frame,
    grayscale JPEG) with the colour segmentation replaced by the MediaPipe hand mask.
    A video whose 201st frame already exists is skipped.
    """
    import cv2
    import mediapipe as mp
    from simple_video_utils.frames import read_frames_exact
    from simple_video_utils.metadata import open_video

    stats = {"videos": 0, "frames": 0, "padded": 0, "no_hand": 0, "skipped": 0}
    for part, names in videos.items():
        target = Path(out) / part / sign
        target.mkdir(parents=True, exist_ok=True)
        for name in names:
            stem = Path(name).stem
            if (target / f"{stem}_frame_{FRAMES - 1}.jpeg").exists():
                stats["skipped"] += 1
                continue
            count, gray = 0, None
            with (
                mp.solutions.hands.Hands(
                    static_image_mode=False, max_num_hands=2
                ) as hands,
                open_video(
                    f"{DATA_ROOT}/videos/{sign}/{name}", thread_type="NONE"
                ) as container,
            ):
                for frame in read_frames_exact(container):  # RGB uint8
                    found = hands.process(frame).multi_hand_landmarks
                    stats["no_hand"] += not found
                    gray = cv2.cvtColor(hand_mask(frame, found), cv2.COLOR_RGB2GRAY)
                    cv2.imwrite(str(target / f"{stem}_frame_{count}.jpeg"), gray)
                    count += 1
                    if count == FRAMES:
                        break
            assert gray is not None, f"no frame decoded from {sign}/{name}"
            stats["frames"] += count
            while (
                count < FRAMES
            ):  # template: "repeat last frame untill we get 200 frames"
                cv2.imwrite(str(target / f"{stem}_frame_{count}.jpeg"), gray)
                stats["padded"] += 1
                count += 1
            stats["videos"] += 1
    results.commit()
    print(sign, stats, flush=True)
    return sign, stats


def accuracy(log: Path, marker: str) -> float:
    """Last number after marker in a template log ('Final test accuracy = ' or 'Accuracy: ')."""
    import re

    values = re.findall(
        re.escape(marker) + r"\s*([0-9.]+)", log.read_text(errors="replace")
    )
    assert values, f"{marker!r} not found in {log}"
    return float(values[-1])


def sh(command: str, cwd: Path, log: Path):
    """Run a template command, tee its output to log, and fail on a non-zero exit.
    The log appears under its own name only on success, so re-runs never skip a failed step."""
    import subprocess

    print(f"$ (cd {cwd} && {command})", flush=True)
    cwd.mkdir(parents=True, exist_ok=True)
    partial = log.with_name(log.name + ".part")
    with open(partial, "w") as out:
        process = subprocess.Popen(
            command,
            shell=True,
            cwd=cwd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        for line in process.stdout:
            out.write(line)
            if "accuracy" in line.lower() or "Error" in line or "Traceback" in line:
                print(line, end="", flush=True)
    assert process.wait() == 0, f"exit {process.returncode}: {command} (see {partial})"
    partial.rename(log)


GPU = dict(
    image=tf1_image,
    volumes={"/results": results, "/cache/huggingface": cache},
    gpu="A10G",
    cpu=8,
    memory=65536,
    ephemeral_disk=512 * 1024,
    timeout=24 * 3600,
)
PY, TEMPLATE_DIR = "/usr/bin/python", "/template"


@app.function(**GPU)
def cnn(batch: int, steps: int, root: str = "/results"):
    """retrain.py for one row. The first row caches all bottlenecks and archives them for the others."""
    root = Path(root)
    out = root / f"cnn-b{batch}-s{steps}"
    out.mkdir(parents=True, exist_ok=True)
    bottlenecks, archive = Path("/tmp/bottlenecks"), root / "bottlenecks.tar"
    if not (out / "retrained_graph.pb").exists():
        if archive.exists():
            sh(f"tar -xf {archive} -C /tmp", Path("/tmp"), out / "untar.log")
        sh(
            f"{PY} {TEMPLATE_DIR}/retrain.py --image_dir {root}/frames/train --bottleneck_dir {bottlenecks} "
            f"--how_many_training_steps {steps} --train_batch_size {batch} --summaries_dir /tmp/summaries "
            f"--output_graph {out}/retrained_graph.pb --output_labels {out}/retrained_labels.txt",
            out,
            out / "retrain.log",
        )
        if (
            not archive.exists()
        ):  # retrain.py caches every bottleneck before training starts
            sh(
                f"tar -cf {archive}.part -C /tmp bottlenecks && mv {archive}.part {archive}",
                Path("/tmp"),
                out / "tar.log",
            )
        results.commit()
    return accuracy(out / "retrain.log", "Final test accuracy = ")


@app.function(
    image=tf1_image,
    volumes={"/results": results},
    cpu=8,
    memory=16384,
    timeout=6 * 3600,
)
def predict(out: str, part: str, sign: str, root: str = "/results", batch: int = 100):
    """predict_spatial.py on one sign folder, through a local view of symlinks to its frames."""
    import os
    import shutil
    import tempfile

    target = Path(out) / "pred" / part / f"{sign}.pkl"
    if target.exists():
        return str(target)
    scratch = Path(tempfile.mkdtemp())  # containers are reused across inputs
    view, work = scratch / "view" / sign, scratch / "work"
    view.mkdir(parents=True)
    source = Path(root) / "frames" / part / sign
    for name in os.listdir(source):
        (view / name).symlink_to(source / name)
    flag = " --test" if part == "test" else ""
    sh(
        f"{PY} {TEMPLATE_DIR}/predict_spatial.py {out}/retrained_graph.pb {view.parent} --batch_size {batch}{flag}",
        work,
        work / "predict.log",
    )
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(
        work / f"predicted-frames-final_result-{part}.pkl", target.with_suffix(".part")
    )
    target.with_suffix(".part").rename(target)
    results.commit()
    return str(target)


def join(out: Path, part: str, signs: list):
    """Concatenate per-sign predictions in sorted sign order, as one predict_spatial.py run would list them."""
    import pickle

    dump = out / f"predicted-frames-final_result-{part}.pkl"
    if not dump.exists():
        frames = []
        for sign in sorted(signs):
            with open(
                out / "pred" / part / f"{sign}.pkl", "rb"
            ) as file:  # this pipeline's own output
                frames.extend(pickle.load(file))
        assert len(frames) % FRAMES == 0, (part, len(frames))
        with open(dump.with_suffix(".part"), "wb") as file:
            pickle.dump(
                frames, file, protocol=4
            )  # protocol 4: readable by the template's Python 3.8
        dump.with_suffix(".part").rename(dump)
    return dump


@app.function(**GPU)
def lstm(out: str, signs: list, epochs: tuple = EPOCHS):
    """Join the per-sign predictions, then rnn_train.py and rnn_eval.py for each epoch count."""
    out = Path(out)
    train, test = join(out, "train", signs), join(out, "test", signs)
    results.commit()
    scores = {}
    for epoch_count in epochs:
        run = out / f"lstm{epoch_count}"
        if not (run / "eval.log").exists():
            (run / "checkpoints").mkdir(parents=True, exist_ok=True)
            labels = f"--label_file {out}/retrained_labels.txt"
            sh(  # rnn_train.py asks before saving; answer yes
                f"yes y | {PY} {TEMPLATE_DIR}/rnn_train.py {train} model {labels} --epochs {epoch_count}",
                run,
                run / "train.log",
            )
            sh(
                f"{PY} {TEMPLATE_DIR}/rnn_eval.py {test} model {labels}",
                run,
                run / "eval.log",
            )
            results.commit()
        scores[f"lstm{epoch_count}_accuracy"] = accuracy(run / "eval.log", "Accuracy: ")
    return scores


@app.function(volumes={"/results": results}, timeout=24 * 3600)
def row(
    batch: int,
    steps: int,
    epochs: tuple = EPOCHS,
    root: str = "/results",
    predict_batch: int = 100,
):
    """One Table IV row: cnn, then predict for every sign and part in parallel, then lstm."""
    import json

    metrics = {
        "batch": batch,
        "steps": steps,
        "cnn_accuracy": cnn.remote(batch, steps, root),
    }
    out = f"{root}/cnn-b{batch}-s{steps}"
    results.reload()
    signs = sorted(p.name for p in Path(f"{root}/frames/train").iterdir())
    jobs = [
        (out, part, sign, root, predict_batch)
        for part in ("train", "test")
        for sign in signs
    ]
    list(predict.starmap(jobs))
    metrics.update(lstm.remote(out, signs, epochs))
    Path(out, "metrics.json").write_text(json.dumps(metrics, indent=1))
    results.commit()
    print(json.dumps(metrics), flush=True)
    return metrics


@app.function(volumes={"/results": results})
def listing(dump: str):
    """Check that each 201-frame block of a joined prediction file holds one class (time order is patched)."""
    import pickle

    with open(dump, "rb") as file:
        frames = pickle.load(file)
    blocks = [frames[i : i + FRAMES] for i in range(0, len(frames), FRAMES)]
    assert all(len({label for _, label in block}) == 1 for block in blocks)
    return f"{len(blocks)} blocks of {FRAMES} frames, one class each"


@app.local_entrypoint()
def preflight():
    """3 signs x 6 videos (5 train, 1 test), 50 CNN steps, 2 LSTM epochs, under /results/preflight."""
    import time

    chosen = {
        sign: v for sign, v in split.remote().items() if sign in ("0", "a", "hello")
    }
    start = time.time()
    for sign, stats in frames.starmap(
        [
            (
                s,
                {"train": v["train"][:5], "test": v["test"][:1]},
                "/results/preflight/frames",
            )
            for s, v in chosen.items()
        ]
    ):
        print(sign, stats)
    print(f"frames: {time.time() - start:.0f} s for {3 * 6 * FRAMES} frames")
    start = time.time()
    # 64, not 100: predict_spatial.py squeezes a 1-frame last batch (201 test frames per sign).
    print(row.remote(100, 50, (2,), "/results/preflight", 64))
    print(
        "sequences:",
        listing.remote(
            "/results/preflight/cnn-b100-s50/predicted-frames-final_result-test.pkl"
        ),
    )
    print(f"row: {time.time() - start:.0f} s")


@app.function(volumes={"/results": results}, timeout=24 * 3600)
def pipeline():
    """Frames for all 3,801 videos, then row 1 (builds the bottleneck cache), then rows 2-5 in parallel."""
    assignment = split.remote()
    for sign, stats in frames.starmap([(s, v) for s, v in assignment.items()]):
        print(sign, stats, flush=True)
    rows = [row.remote(*ROWS[0])]
    rows += list(row.starmap(ROWS[1:]))
    return rows


@app.local_entrypoint()
def full():
    """Spawn the pipeline and return: with `modal run --detach` it no longer depends on the local client."""
    call = pipeline.spawn()
    print("pipeline call:", call.object_id)


@app.function(image=tf1_image, volumes={"/results": results}, cpu=8, timeout=3 * 3600)
def evidence():
    """Write /results/evidence.json: pip freeze of the template's Python and SHA-256 of every retained output."""
    import hashlib
    import json
    import subprocess

    def sha(path):
        digest = hashlib.sha256()
        with open(path, "rb") as handle:
            for block in iter(lambda: handle.read(1 << 24), b""):
                digest.update(block)
        return digest.hexdigest()

    freeze = subprocess.run(
        [PY, "-m", "pip", "freeze"], capture_output=True, text=True, check=True
    ).stdout
    Path("/results/pip-freeze-tf1.txt").write_text(freeze)
    keep = ["split.json", "bottlenecks.tar", "pip-freeze-tf1.txt"]
    for batch, steps in ROWS:
        out = f"cnn-b{batch}-s{steps}"
        keep += [
            f"{out}/{n}"
            for n in (
                "metrics.json",
                "retrain.log",
                "retrained_graph.pb",
                "retrained_labels.txt",
            )
        ]
        keep += [
            f"{out}/predicted-frames-final_result-{p}.pkl" for p in ("train", "test")
        ]
        keep += [
            f"{out}/lstm{e}/{n}"
            for e in EPOCHS
            for n in ("train.log", "eval.log", "result.txt")
        ]
    keep += sorted(
        str(p.relative_to("/results"))
        for p in Path("/results/tfhub").rglob("*")
        if p.is_file()
    )
    hashes = {
        name: {
            "sha256": sha(f"/results/{name}"),
            "size_bytes": Path(f"/results/{name}").stat().st_size,
        }
        for name in keep
    }
    Path("/results/evidence.json").write_text(json.dumps(hashes, indent=1))
    results.commit()
    print(
        json.dumps(
            {
                k: v["sha256"][:12]
                for k, v in hashes.items()
                if "tfhub" in k or k.endswith("tar")
            }
        )
    )
