from __future__ import annotations

import base64
import hashlib
import json
import os
import queue
import shutil
import subprocess
import sys
import time
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

INPUT_ROOT = Path("/kaggle/input")
WORKING_ROOT = Path("/kaggle/working")
TEMP_ROOT = Path("/kaggle/temp/vietregdialog")
OUTPUT_DIR = WORKING_ROOT / "outputs"
FROZEN_RUN_BUNDLE: str | None = None


def run_training(
    command: list[str],
    selected: list[str],
    requested_workers: int,
    gpu_count: int,
    output_dir: Path,
) -> None:
    workers = min(requested_workers, gpu_count, len(selected))
    if workers < 2:
        print(
            f"Training sequentially: requested_workers={requested_workers}, GPUs={gpu_count}",
            flush=True,
        )
        subprocess.run(command, check=True, env=os.environ.copy())
        return
    start = command.index("--models")
    end = start + 1
    while end < len(command) and not command[end].startswith("--"):
        end += 1
    pending = queue.Queue()
    for key in selected:
        pending.put(key)
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    devices = visible.split(",") if visible else [str(i) for i in range(gpu_count)]

    def worker(index):
        while True:
            try:
                key = pending.get_nowait()
            except queue.Empty:
                return
            env = os.environ.copy()
            env.update(
                CUDA_VISIBLE_DEVICES=devices[index],
                OMP_NUM_THREADS="2",
                MKL_NUM_THREADS="2",
                PYTHONUNBUFFERED="1",
            )
            job = command[: start + 1] + [key] + command[end:]
            directory = output_dir / key
            directory.mkdir(parents=True, exist_ok=True)
            manifest_path = directory / "run_manifest.json"
            manifest = json.loads(manifest_path.read_text())
            manifest["execution"] = {
                "parallel_workers": workers,
                "visible_gpu_count": gpu_count,
                "worker_gpu": devices[index],
            }
            manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
            print(f"Starting {key} on GPU {devices[index]} (all requested seeds)", flush=True)
            begun = time.monotonic()
            log_path = directory / "training.log"
            with log_path.open("w") as log:
                process = subprocess.Popen(
                    job, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
                )
                assert process.stdout is not None
                for line in process.stdout:
                    log.write(line)
                    log.flush()
                    if line.lstrip().startswith('{"epoch":'):
                        print(f"[{key}] {line.strip()}", flush=True)
                process.wait()
            print(
                f"Finished {key}: exit={process.returncode}, elapsed={time.monotonic() - begun:.1f}s",
                flush=True,
            )
            if process.returncode:
                print(log_path.read_text(errors="replace")[-12000:], flush=True)
                raise subprocess.CalledProcessError(process.returncode, job)

    print(
        f"Independent configurations on {workers} GPUs; no shared optimizer or distributed batch",
        flush=True,
    )
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(worker, i) for i in range(workers)]
        for future in futures:
            future.result()


def find_source() -> Path:
    candidates = []
    for train_file in INPUT_ROOT.rglob("train.py"):
        parent = train_file.parent
        if (parent / "models.json").is_file() and (parent / "data.csv").is_file():
            candidates.append(parent)
    if len(candidates) != 1:
        raise RuntimeError(
            f"Expected exactly one VietRegDialog source dataset, found: {candidates}"
        )
    return candidates[0]


def restore_previous_outputs(source: Path) -> None:
    with (source / "models.json").open(encoding="utf-8") as handle:
        model_keys = set(json.load(handle))
    restored = []
    for model_file in INPUT_ROOT.rglob("model.h5"):
        model_dir = model_file.parent
        if model_dir.name not in model_keys or source in model_dir.parents:
            continue
        target = OUTPUT_DIR / model_dir.name
        shutil.copytree(model_dir, target, dirs_exist_ok=True)
        restored.append(model_dir.name)
    for model_file in INPUT_ROOT.rglob("*__model.h5"):
        model_name = model_file.name.split("__", 1)[0]
        if model_name not in model_keys:
            continue
        target = OUTPUT_DIR / model_name
        target.mkdir(parents=True, exist_ok=True)
        for artifact in model_file.parent.glob(f"{model_name}__*"):
            filename = artifact.name.split("__", 1)[1]
            shutil.copy2(artifact, target / filename)
        restored.append(model_name)
    if restored:
        print(f"Restored completed models from attached output: {sorted(set(restored))}")


def main() -> None:
    source = find_source()
    runtime_source = source
    manifests = {}
    run_config_path = source / "run_config.json"
    if FROZEN_RUN_BUNDLE is not None:
        bundle = json.loads(zlib.decompress(base64.b64decode(FROZEN_RUN_BUNDLE)))
        for filename, expected in bundle["data_sha256"].items():
            actual = hashlib.sha256((source / filename).read_bytes()).hexdigest()
            if actual != expected:
                raise RuntimeError(
                    f"Attached data changed since submission: {filename}; resubmit this run"
                )
        run_config = bundle["run_config"]
        runtime_source = TEMP_ROOT / "source"
        runtime_source.mkdir(parents=True, exist_ok=True)
        (runtime_source / "train.py").write_text(bundle["train_source"], encoding="utf-8")
        (runtime_source / "models.json").write_text(
            json.dumps(bundle["models"], ensure_ascii=False, indent=2), encoding="utf-8"
        )
        (runtime_source / "requirements-kaggle.txt").write_text(
            bundle["requirements"], encoding="utf-8"
        )
        selected = (
            list(bundle["models"]) if run_config["models"] == ["all"] else run_config["models"]
        )
        for key in selected:
            manifests[key] = {
                "kernel": bundle["kernel"],
                "model_key": key,
                "spec": bundle["models"][key],
                "run_config": run_config,
                "data_sha256": bundle["data_sha256"],
                "train_sha256": hashlib.sha256(bundle["train_source"].encode("utf-8")).hexdigest(),
                "requirements": bundle["requirements"],
            }
        print(
            f"Using frozen kernel bundle: {bundle['kernel']}; models={selected}; epochs={run_config['epochs']}"
        )
    elif run_config_path.is_file():
        run_config = json.loads(run_config_path.read_text(encoding="utf-8"))
    else:
        run_config = {
            "mode": "baseline",
            "epochs": 40,
            "patience": 8,
            "max_length": 256,
            "models": ["all"],
        }
        print(f"Run config not found at {run_config_path}; using baseline defaults")
    mode = run_config.get("mode", "baseline")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    os.environ["MPLCONFIGDIR"] = str(TEMP_ROOT / "matplotlib")
    os.environ["HF_HOME"] = str(TEMP_ROOT / "huggingface")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    print(f"Training source: {source}")
    print(f"Output directory: {OUTPUT_DIR}")
    subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "--quiet",
            "--disable-pip-version-check",
            "-r",
            str(runtime_source / "requirements-kaggle.txt"),
        ],
        check=True,
    )
    if not run_config.get("multiseed") and not run_config.get("force"):
        restore_previous_outputs(runtime_source)
    for key, manifest in manifests.items():
        model_dir = OUTPUT_DIR / key
        model_dir.mkdir(parents=True, exist_ok=True)
        (model_dir / "run_manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    command = [
        sys.executable,
        str(runtime_source / "train.py"),
        "--data-dir",
        str(source),
        "--models-config",
        str(runtime_source / "models.json"),
        "--output-dir",
        str(OUTPUT_DIR),
        "--epochs",
        str(run_config.get("epochs", 40)),
        "--schedule-epochs",
        str(run_config.get("schedule_epochs", run_config.get("epochs", 40))),
        "--patience",
        str(run_config.get("patience", 8)),
        "--max-length",
        str(run_config.get("max_length", 256)),
        "--seed",
        str(run_config.get("seed", 42)),
    ]
    command.extend(["--models", *run_config.get("models", ["all"])])
    if run_config.get("multiseed"):
        command.append("--multiseed")
        if run_config.get("num_seeds") is not None:
            command.extend(["--num-seeds", str(run_config["num_seeds"])])
        if run_config.get("seeds") is not None:
            command.extend(["--seeds", *map(str, run_config["seeds"])])
    if run_config.get("force") and mode != "quick":
        command.append("--force")
    if mode == "quick":
        command.extend(
            [
                "--train-fraction",
                str(run_config.get("train_fraction", 1.0)),
                "--val-fraction",
                str(run_config.get("val_fraction", 1.0)),
                "--force",
            ]
        )
        if not run_config.get("save_model", False):
            command.append("--no-save-model")
        if run_config.get("validation_only", True):
            command.append("--validation-only")
    print(f"Run mode: {mode}")
    import torch

    selected = list(json.loads((runtime_source / "models.json").read_text()))
    if run_config.get("models", ["all"]) != ["all"]:
        selected = list(dict.fromkeys(run_config["models"]))
    print(f"Detected CUDA GPUs: {torch.cuda.device_count()}", flush=True)
    run_training(
        command,
        selected,
        int(run_config.get("parallel_models", 1)),
        torch.cuda.device_count(),
        OUTPUT_DIR,
    )
    shutil.rmtree(TEMP_ROOT, ignore_errors=True)


# FROZEN_RUN_BUNDLE_INSERT
if __name__ == "__main__":
    main()
