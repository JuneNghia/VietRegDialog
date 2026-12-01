from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import re
import shutil
import subprocess
import time
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent

os.environ.setdefault("KAGGLE_CONFIG_DIR", str(ROOT / ".kaggle-auth"))
BUILD_ROOT = ROOT / ".kaggle-build"
DATASET_BUILD = BUILD_ROOT / "dataset"
KERNEL_BUILD = BUILD_ROOT / "kernel"
ARTIFACT_BUILD = BUILD_ROOT / "artifacts"
CSV_FILES = ("data.csv", "train.csv", "val.csv", "test.csv", "metadata.csv")
SOURCE_FILES = ("train.py", "models.json", "requirements-kaggle.txt")
DEFAULT_DATASET_SLUG = "vietregdialog-training-files"
DEFAULT_KERNEL_SLUG = "vietregdialog-model-training"
DEFAULT_ARTIFACT_SLUG = "vietregdialog-model-artifacts"
PNG_RESULT_FILES = (
    "classification_report.png",
    "confusion_matrix.png",
    "training_curves.png",
)
REPORT_RESULT_FILES = PNG_RESULT_FILES + (
    "test_metrics.json",
    "test_predictions.csv",
    "val_metrics.json",
    "val_predictions.csv",
    "run_manifest.json",
    "history.json",
    "ngram_expert.json",
)


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument(
        "command",
        choices=(
            "install-cli",
            "auth",
            "prepare",
            "upload",
            "run",
            "run-fast",
            "status",
            "logs",
            "download",
            "download-reports",
            "download-all",
            "download-version",
        ),
    )
    result.add_argument("--username", help="Kaggle username (required except install-cli/auth)")
    result.add_argument("--dataset-slug", default=DEFAULT_DATASET_SLUG)
    result.add_argument("--kernel-slug", default=DEFAULT_KERNEL_SLUG)
    result.add_argument("--artifact-slug", default=DEFAULT_ARTIFACT_SLUG)
    result.add_argument("--output", default="kaggle-results")
    result.add_argument("--models", nargs="+", default=["all"], help="Model keys, or 'all'")
    result.add_argument(
        "--models-config",
        default="models.json",
        help="Model specs JSON, including a separate tuning configuration",
    )
    result.add_argument(
        "--seed", type=int, default=42, help="Training seed frozen into the submitted job"
    )
    result.add_argument(
        "--multiseed", action="store_true", help="Run multiple seeds inside the same notebook"
    )
    result.add_argument(
        "--num-seeds", type=int, help="Number of seeds (default: 5, or length of --seeds)"
    )
    result.add_argument("--seeds", type=int, nargs="+", help="Explicit seeds; requires --multiseed")
    result.add_argument(
        "--force",
        action="store_true",
        help="Train from the pretrained checkpoint without reusing H5 artifacts",
    )
    result.add_argument(
        "--parallel-models",
        type=int,
        choices=(1, 2),
        default=1,
        help="Run independent model configurations on up to two separate GPUs",
    )
    result.add_argument(
        "--fast-epochs",
        type=int,
        default=8,
        help="Epoch budget for run-fast (1-40); LR horizon defaults to 40 unless overridden",
    )
    result.add_argument(
        "--fast-train-fraction",
        type=float,
        default=1.0,
        help="Stratified train fraction for run-fast only; reduced-data pilots are not comparable to full-data runs",
    )
    result.add_argument(
        "--fast-max-length",
        type=int,
        default=256,
        help="Token limit for run-fast only; use 128 for a cheap pilot, 256 for comparable screening",
    )
    result.add_argument(
        "--fast-schedule-epochs",
        type=int,
        default=40,
        help="LR horizon for run-fast (>= --fast-epochs); set both to 12 for a complete shortened cycle",
    )
    result.add_argument(
        "--fast-save-model",
        action="store_true",
        help="Retain the best model.h5 during a validation-only run-fast trial",
    )
    result.add_argument("--version", type=int, help="Kaggle kernel version for download-version")
    result.add_argument(
        "--download-type",
        choices=("png", "reports", "all"),
        default="reports",
        help="Files fetched by download-version (default: reports, excluding model.h5)",
    )
    return result


def require_username(value: str | None) -> str:
    username = (value or os.environ.get("KAGGLE_USERNAME", "")).strip()
    if not username:
        raise SystemExit("Missing Kaggle username. Pass --username or set KAGGLE_USERNAME.")
    return username


def kaggle_executable() -> str:
    configured = os.environ.get("KAGGLE_BIN")
    candidates = [
        Path(configured).expanduser() if configured else None,
        Path(shutil.which("kaggle")) if shutil.which("kaggle") else None,
        ROOT / ".venv-kaggle" / "bin" / "kaggle",
    ]
    for candidate in candidates:
        if candidate and candidate.is_file():
            return str(candidate)
    raise SystemExit("Kaggle CLI not found. Run: python3 kaggle_manager.py install-cli")


def run_command(arguments: list[str], *, check: bool = True) -> subprocess.CompletedProcess[str]:
    print("+", " ".join(arguments), flush=True)
    return subprocess.run(arguments, check=check, text=True)


def download_file_pattern(
    command: str, models: list[str], models_config: str = "models.json"
) -> str | None:
    requested = [model.strip().lower() for model in models if model.strip()]
    if not requested:
        raise SystemExit("Pass at least one model key after --models.")

    if "all" in requested:
        if len(requested) != 1:
            raise SystemExit("Use either --models all or explicit model keys, not both.")
        model_pattern = r"[^/]+"
    else:
        config = json.loads((ROOT / models_config).read_text(encoding="utf-8"))
        unknown = sorted(set(requested) - set(config))
        if unknown:
            valid = ", ".join(config)
            raise SystemExit(f"Unknown model(s): {', '.join(unknown)}. Valid keys: {valid}")
        model_pattern = "(?:" + "|".join(re.escape(model) for model in requested) + ")"

    if command == "download":
        filename_pattern = r".*\.png"
    elif command == "download-reports":
        filename_pattern = (
            r"(?:classification_report\.png|confusion_matrix\.png|training_curves\.png|"
            r"(?:test|val)_metrics\.json|(?:test|val)_predictions\.csv|run_manifest\.json|summary\.json|history\.json|ngram_expert\.json)"
        )
    elif command == "download-all" and requested == ["all"]:
        return None
    else:
        filename_pattern = ".*"
    return rf"^outputs/{model_pattern}/(?:seed_\d+/)?{filename_pattern}$"


def selected_model_keys(models: list[str], models_config: str = "models.json") -> list[str]:
    config = json.loads((ROOT / models_config).read_text(encoding="utf-8"))
    requested = [model.strip().lower() for model in models if model.strip()]
    if not requested:
        raise SystemExit("Pass at least one model key after --models.")
    if "all" in requested:
        if len(requested) != 1:
            raise SystemExit("Use either --models all or explicit model keys, not both.")
        return list(config)
    unknown = sorted(set(requested) - set(config))
    if unknown:
        valid = ", ".join(config)
        raise SystemExit(f"Unknown model(s): {', '.join(unknown)}. Valid keys: {valid}")
    return list(dict.fromkeys(requested))


def download_kernel_version(
    username: str,
    kernel_slug: str,
    version: int | None,
    destination: Path,
    models: list[str],
    download_type: str,
    models_config: str = "models.json",
) -> None:
    if version is None or version < 1:
        raise SystemExit("download-version requires --version with a positive integer.")

    try:
        from kaggle.api.kaggle_api_extended import KaggleApi
        from kagglesdk.kernels.types.kernels_api_service import ApiDownloadKernelOutputRequest
    except ImportError as error:
        raise SystemExit(
            "Kaggle Python package is missing. Run: python3 kaggle_manager.py install-cli"
        ) from error

    filenames = (
        PNG_RESULT_FILES
        if download_type == "png"
        else REPORT_RESULT_FILES
        if download_type == "reports"
        else REPORT_RESULT_FILES + ("model.h5", "ngram_expert.joblib")
    )
    destination.mkdir(parents=True, exist_ok=True)
    api = KaggleApi()
    api.authenticate()
    downloaded = 0
    with api.build_kaggle_client() as client:
        for model in selected_model_keys(models, models_config):
            for filename in filenames:
                remote_path = f"outputs/{model}/{filename}"
                request = ApiDownloadKernelOutputRequest()
                request.owner_slug = username
                request.kernel_slug = kernel_slug
                request.version_number = version
                request.file_path = remote_path
                try:
                    response = client.kernels.kernels_api_client.download_kernel_output(request)
                except Exception as error:
                    print(f"Skipped unavailable file: {remote_path} ({error})")
                    continue
                target = destination / remote_path
                target.parent.mkdir(parents=True, exist_ok=True)
                try:
                    with target.open("wb") as handle:
                        for chunk in response.iter_content(chunk_size=1024 * 1024):
                            if chunk:
                                handle.write(chunk)
                finally:
                    response.close()
                downloaded += 1
                print(f"Downloaded version {version}: {target}")
    if not downloaded:
        raise RuntimeError(f"No matching files found in Kaggle kernel version {version}.")


def install_cli() -> None:
    python = shutil.which("python3.11")
    if python:
        probe = subprocess.run(
            [python, "--version"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
        )
        if probe.returncode != 0:
            python = None
    if not python and shutil.which("pyenv"):
        versions = subprocess.check_output(["pyenv", "versions", "--bare"], text=True).splitlines()
        version = next((item.strip() for item in versions if item.strip().startswith("3.11")), None)
        if version:
            prefix = subprocess.check_output(["pyenv", "prefix", version], text=True).strip()
            candidate = Path(prefix) / "bin" / "python3.11"
            if candidate.is_file():
                python = str(candidate)
    if not python:
        raise SystemExit("Python 3.11 or newer is required to install the Kaggle CLI.")
    environment = ROOT / ".venv-kaggle"
    run_command([python, "-m", "venv", str(environment)])
    run_command(
        [
            str(environment / "bin" / "python"),
            "-m",
            "pip",
            "install",
            "--upgrade",
            "pip",
            "kaggle",
            "six",
        ]
    )
    print("Kaggle CLI installed. Next run: python3 kaggle_manager.py auth")


def authenticate(kaggle: str) -> None:
    probe_command = [kaggle, "kernels", "list", "--mine", "--page-size", "1"]
    probe = subprocess.run(
        probe_command,
        check=False,
        text=True,
        capture_output=True,
    )
    if probe.returncode == 0:
        print("Kaggle authentication is ready.")
        return

    print("Cached Kaggle login cannot access the API; starting a fresh OAuth login.")
    run_command([kaggle, "auth", "login", "--force"])
    verified = subprocess.run(
        probe_command,
        check=False,
        text=True,
        capture_output=True,
    )
    if verified.returncode != 0:
        error = (verified.stderr or verified.stdout).strip()
        raise RuntimeError(f"Kaggle login completed but API verification failed:\n{error}")
    print("Kaggle authentication is ready.")


def clean_and_create(path: Path) -> None:
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True)


def prepare(
    username: str,
    dataset_slug: str,
    kernel_slug: str,
    quick: bool = False,
    models: list[str] | None = None,
    fast_epochs: int = 8,
    seed: int = 42,
    force: bool = False,
    multiseed: bool = False,
    num_seeds: int | None = None,
    seeds: list[int] | None = None,
    models_config: str = "models.json",
    parallel_models: int = 1,
    fast_train_fraction: float = 1.0,
    fast_max_length: int = 256,
    fast_schedule_epochs: int = 40,
    fast_save_model: bool = False,
) -> None:
    if parallel_models not in (1, 2):
        raise ValueError("parallel_models must be 1 or 2")
    if not 0 <= seed < 2**32:
        raise ValueError("--seed must be in [0, 2**32)")
    if quick and not 1 <= fast_epochs <= 40:
        raise ValueError("--fast-epochs must be between 1 and 40")
    if quick and not fast_epochs <= fast_schedule_epochs <= 40:
        raise ValueError("Require fast_epochs <= fast_schedule_epochs <= 40")
    if not 0 < fast_train_fraction <= 1 or not 32 <= fast_max_length <= 512:
        raise ValueError("Require 0 < fast_train_fraction <= 1 and 32 <= fast_max_length <= 512")
    if not quick and (
        fast_train_fraction != 1.0
        or fast_max_length != 256
        or fast_schedule_epochs != 40
        or fast_save_model
    ):
        raise ValueError("Fast data, length and schedule options require run-fast")
    if not multiseed and (seeds is not None or num_seeds is not None):
        raise ValueError("--seeds and --num-seeds require --multiseed")
    if num_seeds is not None and not 1 <= num_seeds <= 2**32:
        raise ValueError("--num-seeds must be in [1, 2**32]")
    if seeds is not None and (
        not seeds
        or len(set(seeds)) != len(seeds)
        or any(not 0 <= value < 2**32 for value in seeds)
        or (num_seeds is not None and num_seeds != len(seeds))
    ):
        raise ValueError("Provide distinct valid seeds matching --num-seeds")
    selected_model_keys(models or ["all"], models_config)
    clean_and_create(DATASET_BUILD)
    clean_and_create(KERNEL_BUILD)
    for filename in CSV_FILES:
        source = ROOT / "data" / "dataset" / filename
        if not source.is_file():
            raise FileNotFoundError(source)
        shutil.copy2(source, DATASET_BUILD / filename)
    for filename in SOURCE_FILES:
        shutil.copy2(
            ROOT / (models_config if filename == "models.json" else filename),
            DATASET_BUILD / filename,
        )
    run_config = (
        {
            "mode": "quick",
            "epochs": fast_epochs,
            "schedule_epochs": fast_schedule_epochs,
            "patience": 8,
            "max_length": fast_max_length,
            "train_fraction": fast_train_fraction,
            "val_fraction": 1.0,
            "screening_profile": (
                "compact"
                if fast_schedule_epochs != 40
                else "pilot"
                if fast_train_fraction < 1.0 or fast_max_length != 256
                else "full_data_prefix"
            ),
            "validation_only": True,
            "save_model": fast_save_model,
            "models": models or ["all"],
        }
        if quick
        else {
            "mode": "baseline",
            "epochs": 40,
            "schedule_epochs": 40,
            "patience": 8,
            "max_length": 256,
            "models": models or ["all"],
        }
    )
    run_config.update(
        seed=seed,
        force=force,
        multiseed=multiseed,
        num_seeds=num_seeds,
        seeds=seeds,
        parallel_models=parallel_models,
    )
    (DATASET_BUILD / "run_config.json").write_text(
        json.dumps(run_config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    bundle = {
        "kernel": f"{username}/{kernel_slug}",
        "run_config": run_config,
        "models": json.loads((DATASET_BUILD / "models.json").read_text(encoding="utf-8")),
        "train_source": (DATASET_BUILD / "train.py").read_text(encoding="utf-8"),
        "requirements": (DATASET_BUILD / "requirements-kaggle.txt").read_text(encoding="utf-8"),
        "data_sha256": {
            filename: hashlib.sha256((DATASET_BUILD / filename).read_bytes()).hexdigest()
            for filename in CSV_FILES
        },
    }
    payload = base64.b64encode(
        zlib.compress(json.dumps(bundle, ensure_ascii=False).encode("utf-8"))
    ).decode("ascii")
    template = (ROOT / "kaggle" / "run_kaggle.py").read_text(encoding="utf-8")
    marker = "# FROZEN_RUN_BUNDLE_INSERT"
    if template.count(marker) != 1:
        raise RuntimeError("Kernel entrypoint is missing its frozen bundle marker")
    code = template.replace(marker, f"FROZEN_RUN_BUNDLE = {payload!r}")
    notebook = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}
        },
        "cells": [
            {
                "id": "training",
                "cell_type": "code",
                "metadata": {},
                "execution_count": None,
                "outputs": [],
                "source": code.splitlines(keepends=True),
            }
        ],
    }
    (KERNEL_BUILD / "run_kaggle.ipynb").write_text(
        json.dumps(notebook, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    dataset_metadata = {
        "title": "VietRegDialog Training Files",
        "id": f"{username}/{dataset_slug}",
        "licenses": [{"name": "other"}],
    }
    kernel_metadata = {
        "id": f"{username}/{kernel_slug}",
        "title": (
            "VietRegDialog Model Training"
            if kernel_slug == DEFAULT_KERNEL_SLUG
            else kernel_slug.replace("-", " ").title()
        ),
        "code_file": "run_kaggle.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": "true",
        "enable_gpu": "true",
        "enable_internet": "true",
        "machine_shape": "NvidiaTeslaT4",
        "dataset_sources": [f"{username}/{dataset_slug}"],
        "competition_sources": [],
        "kernel_sources": [],
        "model_sources": [],
    }
    (DATASET_BUILD / "dataset-metadata.json").write_text(
        json.dumps(dataset_metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (KERNEL_BUILD / "kernel-metadata.json").write_text(
        json.dumps(kernel_metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Prepared private dataset: {DATASET_BUILD}")
    print(f"Prepared GPU kernel: {KERNEL_BUILD}")


def prepare_artifacts(
    username: str, artifact_slug: str, downloaded_root: Path, models_config: str = "models.json"
) -> bool:
    model_files = sorted(downloaded_root.rglob("model.h5")) if downloaded_root.exists() else []
    if not model_files:
        return False
    clean_and_create(ARTIFACT_BUILD)
    copied = []
    model_keys = set(json.loads((ROOT / models_config).read_text(encoding="utf-8")))
    for model_file in model_files:
        model_name = model_file.parent.name
        if model_name not in model_keys:
            continue
        for artifact in model_file.parent.iterdir():
            if artifact.is_file():
                shutil.copy2(artifact, ARTIFACT_BUILD / f"{model_name}__{artifact.name}")
        copied.append(model_name)
    if not copied:
        return False
    metadata = {
        "title": "VietRegDialog Model Artifacts",
        "id": f"{username}/{artifact_slug}",
        "licenses": [{"name": "other"}],
    }
    (ARTIFACT_BUILD / "dataset-metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Prepared reusable model artifacts: {sorted(set(copied))}")
    return True


def upload_dataset(kaggle: str, username: str, dataset_slug: str) -> None:
    reference = f"{username}/{dataset_slug}"
    exists = (
        subprocess.run(
            [kaggle, "datasets", "files", reference],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        ).returncode
        == 0
    )
    if exists:
        run_command(
            [
                kaggle,
                "datasets",
                "version",
                "-p",
                str(DATASET_BUILD),
                "-m",
                "Update training code/data",
            ]
        )
    else:
        run_command([kaggle, "datasets", "create", "-p", str(DATASET_BUILD)])
    wait_for_dataset(kaggle, reference)


def wait_for_dataset(kaggle: str, reference: str, timeout_seconds: int = 300) -> None:
    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline:
        result = subprocess.run(
            [kaggle, "datasets", "status", reference],
            capture_output=True,
            text=True,
        )
        status = (result.stdout or result.stderr).strip().lower()
        print(f"Dataset status ({reference}): {status or 'unknown'}", flush=True)
        if result.returncode == 0 and "ready" in status:
            return
        transient = result.returncode != 0 and re.search(
            r"\b(?:403|404|429|500|502|503|504)\b", status
        )
        if any(marker in status for marker in ("error", "failed")) and not transient:
            raise RuntimeError(f"Kaggle dataset processing failed: {status}")
        time.sleep(5)
    raise TimeoutError(f"Timed out waiting for Kaggle dataset: {reference}")


def upload_artifacts(kaggle: str, username: str, artifact_slug: str) -> None:
    reference = f"{username}/{artifact_slug}"
    exists = (
        subprocess.run(
            [kaggle, "datasets", "files", reference],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        ).returncode
        == 0
    )
    if exists:
        run_command(
            [
                kaggle,
                "datasets",
                "version",
                "-p",
                str(ARTIFACT_BUILD),
                "-m",
                "Update completed model artifacts",
            ]
        )
    else:
        run_command([kaggle, "datasets", "create", "-p", str(ARTIFACT_BUILD)])
    wait_for_dataset(kaggle, reference)


def attach_artifact_dataset(username: str, artifact_slug: str) -> None:
    metadata_path = KERNEL_BUILD / "kernel-metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    reference = f"{username}/{artifact_slug}"
    if reference not in metadata["dataset_sources"]:
        metadata["dataset_sources"].append(reference)
    metadata_path.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def main() -> None:
    args = parser().parse_args()
    if args.command == "install-cli":
        install_cli()
        return
    if args.command == "prepare":
        username = require_username(args.username)
        prepare(
            username,
            args.dataset_slug,
            args.kernel_slug,
            models=args.models,
            seed=args.seed,
            force=args.force,
            multiseed=args.multiseed,
            num_seeds=args.num_seeds,
            seeds=args.seeds,
            models_config=args.models_config,
            parallel_models=args.parallel_models,
            fast_train_fraction=args.fast_train_fraction,
            fast_max_length=args.fast_max_length,
            fast_schedule_epochs=args.fast_schedule_epochs,
            fast_save_model=args.fast_save_model,
        )
        return
    kaggle = kaggle_executable()
    if args.command == "auth":
        authenticate(kaggle)
        return

    username = require_username(args.username)
    reference = f"{username}/{args.kernel_slug}"
    if args.command == "download-version":
        download_kernel_version(
            username,
            args.kernel_slug,
            args.version,
            (ROOT / args.output).resolve(),
            args.models,
            args.download_type,
            args.models_config,
        )
        return
    if args.command in {"upload", "run", "run-fast"}:
        prepare(
            username,
            args.dataset_slug,
            args.kernel_slug,
            quick=args.command == "run-fast",
            models=args.models,
            fast_epochs=args.fast_epochs,
            seed=args.seed,
            force=args.force,
            multiseed=args.multiseed,
            num_seeds=args.num_seeds,
            seeds=args.seeds,
            models_config=args.models_config,
            parallel_models=args.parallel_models,
            fast_train_fraction=args.fast_train_fraction,
            fast_max_length=args.fast_max_length,
            fast_schedule_epochs=args.fast_schedule_epochs,
            fast_save_model=args.fast_save_model,
        )
    if args.command in {"upload", "run", "run-fast"}:
        upload_dataset(kaggle, username, args.dataset_slug)
    if args.command == "upload":
        return
    if args.command in {"run", "run-fast"}:
        downloaded_results = (ROOT / args.output).resolve()
        if (
            args.command == "run"
            and not args.force
            and not args.multiseed
            and prepare_artifacts(
                username, args.artifact_slug, downloaded_results, args.models_config
            )
        ):
            upload_artifacts(kaggle, username, args.artifact_slug)
            attach_artifact_dataset(username, args.artifact_slug)
        run_command(
            [kaggle, "kernels", "push", "-p", str(KERNEL_BUILD), "--accelerator", "NvidiaTeslaT4"]
        )
    elif args.command == "status":
        run_command([kaggle, "kernels", "status", reference])
    elif args.command == "logs":
        run_command([kaggle, "kernels", "logs", reference])
    elif args.command in {"download", "download-reports", "download-all"}:
        destination = (ROOT / args.output).resolve()
        destination.mkdir(parents=True, exist_ok=True)
        command = [
            kaggle,
            "kernels",
            "output",
            reference,
            "-p",
            str(destination),
            "--force",
        ]
        file_pattern = download_file_pattern(args.command, args.models, args.models_config)
        if file_pattern:
            command.extend(["--file-pattern", file_pattern])
        run_command(command)
        print(f"Downloaded Kaggle artifacts to: {destination}")

if __name__ == "__main__":
    main()
