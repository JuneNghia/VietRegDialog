from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import random
import statistics
import time
import unicodedata
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

KAGGLE_TEMP = (
    Path("/kaggle/temp/vietregdialog")
    if Path("/kaggle").is_dir()
    else Path(__file__).resolve().parent / ".cache/vietregdialog"
)
os.environ.setdefault("MPLCONFIGDIR", str(KAGGLE_TEMP / "matplotlib"))
os.environ.setdefault("HF_HOME", str(KAGGLE_TEMP / "huggingface"))

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from torch.nn.utils import clip_grad_norm_
from torch.optim import AdamW
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm
from transformers import (
    AutoConfig,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    get_cosine_schedule_with_warmup,
)

LABELS = ["Miền Bắc", "Miền Trung", "Miền Nam"]
LABEL2ID = {label: index for index, label in enumerate(LABELS)}
ID2LABEL = {index: label for label, index in LABEL2ID.items()}
PAPER_SEEDS = [42, 123, 2024, 3407, 8888]


@dataclass
class RunConfig:
    data_dir: str = "data/dataset"
    output_dir: str = "outputs"
    epochs: int = 40
    schedule_epochs: int = 40
    learning_rate: float = 2e-5
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    max_length: int = 256
    patience: int = 8
    seed: int = 42
    num_workers: int = 0
    train_fraction: float = 1.0
    val_fraction: float = 1.0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", default=["all"], help="Model keys or 'all'")
    parser.add_argument("--models-config", default="models.json")
    parser.add_argument("--data-dir", default="data/dataset")
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument(
        "--schedule-epochs", type=int, help="LR schedule horizon; defaults to --epochs"
    )
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--multiseed", action="store_true", help="Run each model with multiple independent seeds"
    )
    parser.add_argument(
        "--num-seeds", type=int, help="Number of seeds (default: 5, or length of --seeds)"
    )
    parser.add_argument("--seeds", type=int, nargs="+", help="Explicit seeds; requires --multiseed")
    parser.add_argument(
        "--force", action="store_true", help="Retrain even if a complete H5 artifact exists"
    )
    parser.add_argument(
        "--evaluate-only", action="store_true", help="Only load existing H5 artifacts and test"
    )
    parser.add_argument(
        "--rewrite-data-dir", help="Evaluate paired originals/rewrites without training"
    )
    parser.add_argument(
        "--checkpoint-dir", type=Path, help="Existing ViSoFusion directory with five seed folders"
    )
    parser.add_argument(
        "--summarize-only",
        action="store_true",
        help="Aggregate saved test predictions without inference",
    )
    parser.add_argument(
        "--validation-only",
        action="store_true",
        help="Evaluate validation instead of test for configuration screening",
    )
    parser.add_argument("--no-class-weights", action="store_true")
    parser.add_argument("--train-fraction", type=float, default=1.0)
    parser.add_argument("--val-fraction", type=float, default=1.0)
    parser.add_argument("--no-save-model", action="store_true", help="Do not export model.h5")
    return parser.parse_args()


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_seeds(args: argparse.Namespace) -> list[int]:
    if not 0 <= args.seed < 2**32:
        raise ValueError("--seed must be in [0, 2**32)")
    if not args.multiseed:
        if args.seeds is not None or args.num_seeds is not None:
            raise ValueError("--seeds and --num-seeds require --multiseed")
        return [args.seed]
    count = (
        args.num_seeds
        if args.num_seeds is not None
        else len(args.seeds)
        if args.seeds is not None
        else 5
    )
    if not 1 <= count <= 2**32:
        raise ValueError("--num-seeds must be in [1, 2**32]")
    seeds = list(args.seeds) if args.seeds is not None else PAPER_SEEDS[:count]
    if args.seeds is not None and len(seeds) != count:
        raise ValueError("--num-seeds must match the number of --seeds")
    if len(set(seeds)) != len(seeds) or any(not 0 <= seed < 2**32 for seed in seeds):
        raise ValueError("Seeds must be distinct integers in [0, 2**32)")
    generator = random.Random(args.seed)
    while len(seeds) < count:
        seed = generator.randrange(2**32)
        if seed not in seeds:
            seeds.append(seed)
    return seeds


def choose_device() -> torch.device:
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA GPU is unavailable. Enable a GPU accelerator in the Kaggle kernel settings."
        )
    return torch.device("cuda")


def load_splits(data_dir: Path) -> dict[str, pd.DataFrame]:
    data_path = data_dir / "data.csv"
    data = pd.read_csv(data_path, encoding="utf-8-sig", dtype={"ID": str})
    required = {"ID", "Đoạn hội thoại", "region"}
    missing_columns = required.difference(data.columns)
    if missing_columns:
        raise ValueError(f"{data_dir} is missing columns: {sorted(missing_columns)}")
    if data["ID"].isna().any():
        raise ValueError("Dialogue data contains empty IDs")
    if data["ID"].duplicated().any():
        raise ValueError("Dialogue data contains duplicate IDs")
    if data["Đoạn hội thoại"].isna().any() or data["region"].isna().any():
        raise ValueError("Dialogue text and region labels must not be empty")
    unknown = sorted(set(data["region"]) - set(LABELS))
    if unknown:
        raise ValueError(f"Unknown region labels: {unknown}")

    indexed = data.set_index("ID", drop=False)
    splits: dict[str, pd.DataFrame] = {}
    seen: set[str] = set()
    for split in ("train", "val", "test"):
        id_path = data_dir / f"{split}.csv"
        id_column = pd.read_csv(id_path, encoding="utf-8-sig", dtype={"ID": str})["ID"]
        if id_column.empty or id_column.isna().any() or id_column.duplicated().any():
            raise ValueError(f"{split}.csv must contain nonempty, unique IDs")
        ids = id_column.tolist()
        missing_ids = sorted(set(ids) - set(indexed.index))
        overlap = seen.intersection(ids)
        if missing_ids:
            raise ValueError(f"{split}.csv has IDs missing from dialogue data: {missing_ids[:5]}")
        if overlap:
            raise ValueError(f"Split leakage detected in {split}: {sorted(overlap)[:5]}")
        seen.update(ids)
        frame = indexed.loc[ids].reset_index(drop=True).copy()
        frame["label"] = frame["region"].map(LABEL2ID).astype(int)
        splits[split] = frame
    return splits


def stratified_fraction(frame: pd.DataFrame, fraction: float, seed: int) -> pd.DataFrame:
    if not 0 < fraction <= 1:
        raise ValueError("Sample fractions must be in the interval (0, 1]")
    if fraction == 1:
        return frame
    sampled = (
        frame.groupby("label", group_keys=False)
        .sample(frac=fraction, random_state=seed)
        .sample(frac=1, random_state=seed)
        .reset_index(drop=True)
    )
    return sampled


def create_model(config: Any, spec: dict[str, Any], pretrained: bool) -> torch.nn.Module:
    architecture = spec.get("architecture", "sequence_classification")
    if architecture not in {"sequence_classification", "visobert_ngram_fusion"}:
        raise ValueError(f"Unknown architecture: {architecture}")
    if not pretrained:
        return AutoModelForSequenceClassification.from_config(config)
    revision = {"revision": spec["revision"]} if spec.get("revision") else {}
    return AutoModelForSequenceClassification.from_pretrained(
        spec["checkpoint"], config=config, ignore_mismatched_sizes=True, **revision
    )


def prepare_ngram_expert(
    frame: pd.DataFrame,
    model_root: Path,
    spec: dict[str, Any],
    force: bool = False,
    evaluate_only: bool = False,
    save_artifact: bool = True,
) -> tuple[Any, dict[str, Any]]:
    """Fit the fixed sparse branch on train only; share it across backbone seeds."""
    import joblib
    import sklearn
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline

    settings = spec["ngram_expert"]
    if settings.get("normalization", "NFC") != "NFC":
        raise ValueError("The n-gram expert requires NFC normalization")
    if set(frame["label"].unique()) != {0, 1, 2}:
        raise ValueError("All three labels must occur in expert training data")
    texts = [unicodedata.normalize("NFC", str(text)) for text in frame["Đoạn hội thoại"]]
    payload = {
        "settings": settings,
        "sklearn_version": sklearn.__version__,
        "texts": texts,
        "labels": frame["label"].astype(int).tolist(),
    }
    signature = hashlib.sha256(
        json.dumps(payload, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()
    path, meta_path = model_root / "ngram_expert.joblib", model_root / "ngram_expert.json"
    if path.exists() and meta_path.exists() and (not force or evaluate_only):
        metadata = json.loads(meta_path.read_text(encoding="utf-8"))
        if metadata.get("signature") == signature:
            if hashlib.sha256(path.read_bytes()).hexdigest() != metadata.get("artifact_sha256"):
                raise ValueError("N-gram expert artifact hash mismatch")
            return joblib.load(path), metadata
    if evaluate_only:
        raise FileNotFoundError(
            f"No matching n-gram expert in {model_root}; both branches are required"
        )
    vectorizer = dict(settings["tfidf"])
    vectorizer["ngram_range"] = tuple(vectorizer["ngram_range"])
    classifier = dict(settings["classifier"])
    if classifier.pop("type", "LogisticRegression") != "LogisticRegression":
        raise ValueError("The sparse expert requires LogisticRegression")
    expert = Pipeline(
        [
            ("tfidf", TfidfVectorizer(**vectorizer, dtype=np.float64)),
            ("lr", LogisticRegression(**classifier)),
        ]
    )
    expert.fit(texts, frame["label"].astype(int).to_numpy())
    metadata = {
        "signature": signature,
        "settings": settings,
        "training_samples": len(frame),
        "training_split": "train",
        "hyperparameters": "fixed_from_prior_train_only_cv",
        "class_order": [int(v) for v in expert.classes_],
        "sklearn_version": sklearn.__version__,
    }
    if save_artifact:
        model_root.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".joblib.incomplete")
        joblib.dump(expert, temporary)
        temporary.replace(path)
        metadata["artifact_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        write_json(meta_path, metadata)
    return expert, metadata


def ngram_probabilities(expert: Any, frame: pd.DataFrame) -> np.ndarray:
    classes = list(expert.classes_)
    if set(classes) != {0, 1, 2}:
        raise ValueError("N-gram class order must contain labels 0, 1, 2")
    texts = [unicodedata.normalize("NFC", str(text)) for text in frame["Đoạn hội thoại"]]
    return expert.predict_proba(texts)[:, [classes.index(i) for i in range(3)]]


class DialogueDataset(Dataset):
    def __init__(
        self, frame: pd.DataFrame, tokenizer: Any, max_length: int, word_segment: bool = False
    ):
        texts = frame["Đoạn hội thoại"].astype(str).tolist()
        if word_segment:
            from pyvi import ViTokenizer

            texts = [
                ViTokenizer.tokenize(text) for text in tqdm(texts, desc="PhoBERT word segmentation")
            ]
        self.encodings = tokenizer(texts, truncation=True, max_length=max_length, padding=False)
        self.labels = frame["label"].astype(int).tolist()
        self.ids = frame["ID"].astype(str).tolist()

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int) -> dict[str, Any]:
        item = {key: values[index] for key, values in self.encodings.items()}
        item["labels"] = self.labels[index]
        return item


def make_loaders(
    splits: dict[str, pd.DataFrame],
    tokenizer: Any,
    batch_size: int,
    max_length: int,
    word_segment: bool,
    num_workers: int,
) -> dict[str, DataLoader]:
    collator = DataCollatorWithPadding(tokenizer=tokenizer, return_tensors="pt")
    loaders = {}
    for split, frame in splits.items():
        dataset = DialogueDataset(frame, tokenizer, max_length, word_segment)
        loaders[split] = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=(split == "train"),
            collate_fn=collator,
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available(),
        )
    return loaders


def class_weights(frame: pd.DataFrame, device: torch.device, power: float = 1.0) -> torch.Tensor:
    counts = frame["label"].value_counts().reindex(range(len(LABELS)), fill_value=0).to_numpy()
    if np.any(counts == 0):
        raise ValueError("All classes must occur in the training split")
    if not 0 <= power <= 1:
        raise ValueError("class_weight_power must be in the interval [0, 1]")
    weights = (len(frame) / (len(LABELS) * counts)) ** power
    return torch.tensor(weights, dtype=torch.float32, device=device)


def move_batch(batch: dict[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    return {key: value.to(device) for key, value in batch.items()}


def accumulation_window_items(
    step: int,
    accumulation: int,
    batch_size: int,
    dataset_size: int,
) -> int:
    window_start = ((step - 1) // accumulation) * accumulation * batch_size
    return min(accumulation * batch_size, dataset_size - window_start)


@torch.inference_mode()
def predict(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    criterion: torch.nn.Module | None = None,
    expert_probabilities: np.ndarray | None = None,
    fusion_weight: float = 0.6,
) -> tuple[np.ndarray, np.ndarray, float]:
    if expert_probabilities is not None:
        if criterion is not None:
            raise ValueError("Fusion is for final evaluation; backbone CE selects checkpoints")
        expert_probabilities = np.asarray(expert_probabilities, dtype=np.float64)
        if (
            expert_probabilities.shape != (len(loader.dataset), len(LABELS))
            or not np.isfinite(expert_probabilities).all()
            or (expert_probabilities < 0).any()
            or not np.allclose(expert_probabilities.sum(1), 1, atol=1e-5)
            or not math.isfinite(fusion_weight)
            or not 0 <= fusion_weight <= 1
        ):
            raise ValueError("Invalid aligned expert probabilities or fusion weight")
    model.eval()
    predictions: list[int] = []
    labels: list[int] = []
    total_loss = 0.0
    total_items = 0
    for batch in tqdm(loader, desc="Evaluation", leave=False):
        batch = move_batch(batch, device)
        with torch.autocast(
            device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"
        ):
            outputs = model(**batch)
            loss = (
                criterion(outputs.logits, batch["labels"])
                if criterion is not None
                else outputs.loss
            )
        size = int(batch["labels"].shape[0])
        if expert_probabilities is not None:
            base_probs = outputs.logits.float().softmax(-1).cpu().numpy().astype(np.float64)
            mixed = (1 - fusion_weight) * base_probs + fusion_weight * expert_probabilities[
                total_items : total_items + size
            ]
            targets = batch["labels"].cpu().numpy()
            total_loss += float(-np.log(np.clip(mixed[np.arange(size), targets], 1e-12, 1)).sum())
            batch_predictions = mixed.argmax(1).tolist()
        else:
            total_loss += float(loss.detach().cpu()) * (size if criterion is None else 1)
            batch_predictions = outputs.logits.argmax(dim=-1).detach().cpu().tolist()
        total_items += size
        predictions.extend(batch_predictions)
        labels.extend(batch["labels"].detach().cpu().tolist())
    return np.asarray(labels), np.asarray(predictions), total_loss / max(total_items, 1)


def compact_metrics(y_true: np.ndarray, y_pred: np.ndarray, loss: float) -> dict[str, Any]:
    precision, recall, macro_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=range(len(LABELS)), average="macro", zero_division=0
    )
    return {
        "loss": float(loss),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1": float(macro_f1),
        "macro_f1": float(macro_f1),
        "precision": float(precision),
        "recall": float(recall),
        "metric_average": "macro",
    }


def save_h5(model: torch.nn.Module, path: Path, metadata: dict[str, Any]) -> None:
    temporary = path.with_suffix(".h5.incomplete")
    with h5py.File(temporary, "w") as handle:
        handle.attrs["format"] = "pytorch_state_dict_v1"
        handle.attrs["metadata"] = json.dumps(metadata, ensure_ascii=False)
        group = handle.create_group("state_dict")
        for key, tensor in tqdm(model.state_dict().items(), desc="Writing H5", leave=False):
            group.create_dataset(key, data=tensor.detach().cpu().numpy())
    temporary.replace(path)


def load_h5(model: torch.nn.Module, path: Path) -> dict[str, Any]:
    state = {}
    with h5py.File(path, "r") as handle:
        metadata = json.loads(handle.attrs.get("metadata", "{}"))
        group = handle["state_dict"]
        for key in tqdm(group.keys(), desc="Reading H5", leave=False):
            state[key] = torch.from_numpy(group[key][()])
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing or unexpected:
        raise RuntimeError(f"Invalid H5 state dict; missing={missing}, unexpected={unexpected}")
    return metadata


def training_signature(
    key: str,
    spec: dict[str, Any],
    run: RunConfig,
    use_class_weights: bool,
) -> str:
    payload = {
        "training_protocol": "sample_normalized_accumulation_v3",
        "artifact_identity_version": 2,
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "data_sha256": {
            name: hashlib.sha256((Path(run.data_dir) / name).read_bytes()).hexdigest()
            for name in ("data.csv", "train.csv", "val.csv", "test.csv")
        },
        "train_fraction": run.train_fraction,
        "val_fraction": run.val_fraction,
        "model_key": key,
        "spec": spec,
        "epochs": run.epochs,
        "schedule_epochs": run.schedule_epochs,
        "fallback_learning_rate": run.learning_rate,
        "fallback_weight_decay": run.weight_decay,
        "fallback_warmup_ratio": run.warmup_ratio,
        "max_length": run.max_length,
        "patience": run.patience,
        "seed": run.seed,
        "use_class_weights": use_class_weights,
    }
    encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def artifact_complete(model_dir: Path, expected_signature: str) -> bool:
    model_path = model_dir / "model.h5"
    if not model_path.is_file():
        return False
    try:
        with h5py.File(model_path, "r") as handle:
            metadata = json.loads(handle.attrs.get("metadata", "{}"))
    except (OSError, TypeError, ValueError, json.JSONDecodeError):
        return False
    return metadata.get("training_signature") == expected_signature


def configure_classifier_dropout(config: Any, spec: dict[str, Any]) -> None:
    if config.model_type == "modernbert":
        config.reference_compile = bool(spec.get("reference_compile", False))
        config._attn_implementation = spec.get("attn_implementation", "sdpa")
    if "hidden_dropout_prob" in spec:
        config.hidden_dropout_prob = float(spec["hidden_dropout_prob"])
    dropout = float(spec.get("classifier_dropout", 0.15))
    config.classifier_dropout = dropout
    if config.model_type in {"deberta", "deberta-v2"}:
        config.cls_dropout = dropout


def load_saved_model(
    model_dir: Path, spec: dict[str, Any], device: torch.device
) -> tuple[Any, torch.nn.Module]:
    revision = {"revision": spec["revision"]} if spec.get("revision") else {}
    tokenizer = AutoTokenizer.from_pretrained(spec["checkpoint"], use_fast=True, **revision)
    config = AutoConfig.from_pretrained(
        spec["checkpoint"],
        num_labels=len(LABELS),
        label2id=LABEL2ID,
        id2label=ID2LABEL,
        finetuning_task="vietnamese_dialect_classification",
        **revision,
    )
    configure_classifier_dropout(config, spec)
    model = create_model(config, spec, pretrained=False)
    model._vietregdialog_checkpoint_metadata = load_h5(model, model_dir / "model.h5")
    model.to(device)
    return tokenizer, model


def build_optimizer(
    model: torch.nn.Module,
    learning_rate: float,
    weight_decay: float,
    classifier_lr_multiplier: float,
) -> AdamW:
    head_markers = ("classifier", "classification_head", "score")
    no_decay_markers = ("bias", "layernorm.weight", "layer_norm.weight")
    grouped: dict[tuple[bool, bool], list[torch.nn.Parameter]] = {
        (False, False): [],
        (False, True): [],
        (True, False): [],
        (True, True): [],
    }
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        lowered = name.lower()
        is_head = any(marker in lowered for marker in head_markers)
        is_head = is_head or lowered.startswith("pooler.")
        no_decay = any(marker in lowered for marker in no_decay_markers)
        grouped[(is_head, no_decay)].append(parameter)

    parameter_groups = []
    for (is_head, no_decay), parameters in grouped.items():
        if parameters:
            parameter_groups.append(
                {
                    "params": parameters,
                    "lr": learning_rate * (classifier_lr_multiplier if is_head else 1.0),
                    "weight_decay": 0.0 if no_decay else weight_decay,
                }
            )
    return AdamW(parameter_groups)


def configure_late_lr_decay(
    scheduler: Any,
    update_steps: int,
    spec: dict[str, Any],
) -> None:
    if "late_lr_decay_start_epoch" not in spec:
        if "late_lr_decay_factor" in spec:
            raise ValueError("late_lr_decay_factor requires late_lr_decay_start_epoch")
        return
    start = float(spec["late_lr_decay_start_epoch"])
    factor = float(spec.get("late_lr_decay_factor", 1.0))
    if (
        update_steps < 1
        or not math.isfinite(start)
        or start < 0
        or not math.isfinite(factor)
        or not 0 < factor <= 1
    ):
        raise ValueError("Require positive update_steps, finite start >= 0, and 0 < factor <= 1")
    scheduler.lr_lambdas = [
        lambda step, base=base: base(step) * factor ** max(0.0, step / update_steps - start)
        for base in scheduler.lr_lambdas
    ]


def make_ema(model: torch.nn.Module, spec: dict[str, Any]) -> tuple[Any, int]:
    if "ema_decay" not in spec:
        if "ema_start_epoch" in spec:
            raise ValueError("ema_start_epoch requires ema_decay")
        return None, 0
    decay = float(spec["ema_decay"])
    start = float(spec.get("ema_start_epoch", 0))
    if (
        not math.isfinite(decay)
        or not 0 < decay < 1
        or not math.isfinite(start)
        or start < 0
        or not start.is_integer()
    ):
        raise ValueError("Require 0 < ema_decay < 1 and an integer ema_start_epoch >= 0")
    ema = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(decay), use_buffers=False)
    ema.requires_grad_(False)
    return ema, int(start)


def finish_optimizer_update(
    scheduler: Any,
    model: torch.nn.Module,
    ema: Any,
    epoch: int,
    ema_start_epoch: int,
    previous_scale: float,
    current_scale: float,
) -> None:
    if current_scale < previous_scale:
        return
    scheduler.step()
    if ema is not None and epoch > ema_start_epoch:
        ema.update_parameters(model)


def train_model(
    key: str,
    spec: dict[str, Any],
    splits: dict[str, pd.DataFrame],
    run: RunConfig,
    model_dir: Path,
    device: torch.device,
    use_class_weights: bool,
    save_model_artifact: bool,
    signature: str,
) -> tuple[Any, torch.nn.Module, list[dict[str, float]]]:
    revision = {"revision": spec["revision"]} if spec.get("revision") else {}
    tokenizer = AutoTokenizer.from_pretrained(spec["checkpoint"], use_fast=True, **revision)
    config = AutoConfig.from_pretrained(
        spec["checkpoint"],
        num_labels=len(LABELS),
        label2id=LABEL2ID,
        id2label=ID2LABEL,
        finetuning_task="vietnamese_dialect_classification",
        classifier_dropout=float(spec.get("classifier_dropout", 0.15)),
        **revision,
    )
    configure_classifier_dropout(config, spec)
    model = create_model(config, spec, pretrained=True)
    if spec.get("gradient_checkpointing"):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.to(device)

    loaders = make_loaders(
        splits,
        tokenizer,
        int(spec["batch_size"]),
        run.max_length,
        bool(spec.get("word_segment", False)),
        run.num_workers,
    )
    accumulation = int(spec.get("gradient_accumulation_steps", 1))
    update_steps = math.ceil(len(loaders["train"]) / accumulation)
    total_steps = update_steps * run.schedule_epochs
    learning_rate = float(spec.get("learning_rate", run.learning_rate))
    weight_decay = float(spec.get("weight_decay", run.weight_decay))
    warmup_ratio = float(spec.get("warmup_ratio", run.warmup_ratio))
    label_smoothing = float(spec.get("label_smoothing", 0.0))
    classifier_lr_multiplier = float(spec.get("classifier_lr_multiplier", 1.0))
    class_weight_power = float(spec.get("class_weight_power", 1.0))
    early_stopping_patience = int(spec.get("patience", run.patience))
    early_stopping_min_delta = float(spec.get("min_delta", 0.001))
    selection_metric = spec.get("selection_metric", "val_loss")
    if selection_metric not in {"val_loss", "val_macro_f1"}:
        raise ValueError("selection_metric must be val_loss or val_macro_f1")
    optimizer = build_optimizer(model, learning_rate, weight_decay, classifier_lr_multiplier)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, int(total_steps * warmup_ratio), total_steps
    )
    configure_late_lr_decay(scheduler, update_steps, spec)
    ema, ema_start_epoch = make_ema(model, spec)
    criterion = torch.nn.CrossEntropyLoss(
        weight=(
            class_weights(splits["train"], device, class_weight_power)
            if use_class_weights
            else None
        ),
        label_smoothing=label_smoothing,
        reduction="sum",
    )
    checkpoint_loss_config = {
        "definition": "cross_entropy_sum_divided_by_sample_count",
        "label_smoothing": label_smoothing,
        "class_weights": criterion.weight.detach().cpu().tolist()
        if criterion.weight is not None
        else None,
        "label_order": LABELS,
    }
    scaler = torch.amp.GradScaler("cuda")
    print(
        f"[{key}] lr={learning_rate:g}, head_lr={learning_rate * classifier_lr_multiplier:g}, "
        f"weight_decay={weight_decay:g}, warmup={warmup_ratio:g}, "
        f"label_smoothing={label_smoothing:g}, class_weight_power={class_weight_power:g}, "
        f"epochs={run.epochs}, schedule_epochs={run.schedule_epochs}, patience={early_stopping_patience}, "
        f"min_delta={early_stopping_min_delta:g}, "
        f"selection_metric={selection_metric}, "
        f"effective_batch_size={int(spec['batch_size']) * accumulation}, "
        f"loss_normalization=weighted_sum_per_sample"
    )
    if "late_lr_decay_start_epoch" in spec:
        print(
            f"[{key}] late_lr_decay_start_epoch={spec['late_lr_decay_start_epoch']}, "
            f"late_lr_decay_factor={spec.get('late_lr_decay_factor', 1.0)}, "
            "decay_progress=successful_optimizer_steps"
        )
    if ema is not None:
        print(
            f"[{key}] ema_decay={spec['ema_decay']}, ema_start_epoch={ema_start_epoch}, "
            "validation=raw_and_ema, checkpoint=ema_after_start_otherwise_raw, "
            f"selection_metric={selection_metric}"
        )

    history: list[dict[str, float]] = []
    best_val_loss = float("inf")
    best_selection = (float("-inf"), float("-inf"))
    early_stopping_best_score = float("-inf")
    stale_epochs = 0
    best_path = model_dir / "best_model.h5"
    model_dir.mkdir(parents=True, exist_ok=True)
    training_started = time.perf_counter()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    for epoch in range(1, run.epochs + 1):
        epoch_started = time.perf_counter()
        model.train()
        optimizer.zero_grad(set_to_none=True)
        train_loss = 0.0
        correct = 0
        item_count = 0
        progress = tqdm(loaders["train"], desc=f"{key} epoch {epoch}/{run.epochs}")
        for step, batch in enumerate(progress, start=1):
            batch = move_batch(batch, device)
            labels = batch.pop("labels")
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                logits = model(**batch).logits
                raw_loss = criterion(logits, labels)
            window_items = accumulation_window_items(
                step, accumulation, int(spec["batch_size"]), len(loaders["train"].dataset)
            )
            scaler.scale(raw_loss / window_items).backward()
            if step % accumulation == 0 or step == len(loaders["train"]):
                scaler.unscale_(optimizer)
                clip_grad_norm_(model.parameters(), max_norm=1.0)
                previous_scale = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                finish_optimizer_update(
                    scheduler,
                    model,
                    ema,
                    epoch,
                    ema_start_epoch,
                    previous_scale,
                    scaler.get_scale(),
                )
                optimizer.zero_grad(set_to_none=True)
            size = int(labels.shape[0])
            train_loss += float(raw_loss.detach().cpu())
            item_count += size
            correct += int((logits.argmax(dim=-1) == labels).sum().detach().cpu())
            progress.set_postfix(
                loss=f"{train_loss / item_count:.4f}", acc=f"{correct / item_count:.4f}"
            )

        y_val, p_val, val_loss = predict(model, loaders["val"], device, criterion)
        val_metrics = compact_metrics(y_val, p_val, val_loss)
        raw_val_metrics = val_metrics
        evaluation_model = model
        if ema is not None and int(ema.n_averaged) > 0:
            evaluation_model = ema.module
            with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
                y_val, p_val, val_loss = predict(
                    evaluation_model, loaders["val"], device, criterion
                )
            val_metrics = compact_metrics(y_val, p_val, val_loss)
        row = {
            "epoch": epoch,
            "train_loss": train_loss / item_count,
            "train_accuracy": correct / item_count,
            "val_loss": val_metrics["loss"],
            "val_accuracy": val_metrics["accuracy"],
            "val_f1": val_metrics["f1"],
            "val_macro_f1": val_metrics["macro_f1"],
            "epoch_compute_seconds": time.perf_counter() - epoch_started,
        }
        if "late_lr_decay_start_epoch" in spec:
            row["lr_next_step"] = float(scheduler.get_last_lr()[0])
        if ema is not None:
            row.update(
                raw_val_loss=raw_val_metrics["loss"],
                raw_val_accuracy=raw_val_metrics["accuracy"],
                raw_val_macro_f1=raw_val_metrics["macro_f1"],
                ema_updates=int(ema.n_averaged),
            )
        history.append(row)
        write_json(model_dir / "history.json", history)
        print(json.dumps(row, ensure_ascii=False))
        score = -val_metrics["loss"] if selection_metric == "val_loss" else val_metrics["macro_f1"]
        selection = (score, -val_metrics["loss"])
        if selection > best_selection:
            best_selection = selection
            best_val_loss = val_metrics["loss"]
            save_h5(
                evaluation_model,
                best_path,
                {
                    "epoch": epoch,
                    "model_key": key,
                    "architecture": spec.get("architecture", "sequence_classification"),
                    "weights": "ema" if evaluation_model is not model else "raw",
                    "selection_metric": selection_metric,
                    "selection_score": score,
                    "checkpoint_validation_loss": val_metrics["loss"],
                    "checkpoint_loss_config": checkpoint_loss_config,
                },
            )
        if score > early_stopping_best_score + early_stopping_min_delta:
            early_stopping_best_score = score
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= early_stopping_patience:
                print(f"Early stopping {key} after epoch {epoch}")
                break

    best_metadata = load_h5(model, best_path)
    model._vietregdialog_checkpoint_metadata = best_metadata
    if ema is not None:
        print(
            f"[{key}] Selected checkpoint: epoch={best_metadata['epoch']}, "
            f"weights={best_metadata['weights']}"
        )
    if save_model_artifact:
        save_h5(
            model,
            model_dir / "model.h5",
            {
                "model_key": key,
                "architecture": spec.get("architecture", "sequence_classification"),
                "checkpoint": spec["checkpoint"],
                "labels": LABELS,
                "best_val_loss": best_val_loss,
                "training_signature": signature,
                "weights": best_metadata.get("weights", "raw"),
                "best_epoch": best_metadata["epoch"],
                "selection_metric": selection_metric,
                "selection_score": best_metadata["selection_score"],
                "checkpoint_validation_loss": best_val_loss,
                "checkpoint_loss_config": checkpoint_loss_config,
            },
        )
    best_path.unlink(missing_ok=True)
    model._vietregdialog_training_seconds = time.perf_counter() - training_started
    model._vietregdialog_peak_cuda_bytes = (
        torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
    )
    return tokenizer, model, history


def write_json(path: Path, value: Any) -> None:
    with path.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)


def plot_history(
    history: list[dict[str, float]], path: Path, title: str, selection_metric: str = "val_loss"
) -> None:
    if not history:
        return
    epochs = [row["epoch"] for row in history]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(epochs, [row["train_loss"] for row in history], label="Train")
    axes[0].plot(epochs, [row["val_loss"] for row in history], label="Validation")
    axes[0].set(title=f"Loss – {title}", xlabel="Epoch", ylabel="Loss")
    axes[1].plot(epochs, [row["train_accuracy"] for row in history], label="Train")
    axes[1].plot(epochs, [row["val_accuracy"] for row in history], label="Validation")
    axes[1].set(title=f"Accuracy – {title}", xlabel="Epoch", ylabel="Accuracy", ylim=(0, 1))
    best_epoch = (
        max(history, key=lambda row: (row["val_macro_f1"], -row["val_loss"]))
        if selection_metric == "val_macro_f1"
        else min(history, key=lambda row: row["val_loss"])
    )["epoch"]
    for axis in axes:
        axis.axvline(
            best_epoch,
            color="tab:green",
            linestyle="--",
            alpha=0.7,
            label=f"Best epoch: {best_epoch}",
        )
        axis.grid(alpha=0.25)
        axis.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_classification_report(report: dict[str, Any], path: Path, title: str) -> None:
    rows = LABELS + ["macro avg", "weighted avg"]
    columns = ["precision", "recall", "f1-score", "support"]
    table = pd.DataFrame(report).transpose().reindex(rows)[columns]
    annotations = table.copy().astype(object)
    for row in rows:
        annotations.loc[row, "precision"] = f"{table.loc[row, 'precision']:.3f}"
        annotations.loc[row, "recall"] = f"{table.loc[row, 'recall']:.3f}"
        annotations.loc[row, "f1-score"] = f"{table.loc[row, 'f1-score']:.3f}"
        annotations.loc[row, "support"] = f"{int(table.loc[row, 'support'])}"
    colors = table.copy()
    colors["support"] = colors["support"] / max(float(colors["support"].max()), 1.0)
    fig, axis = plt.subplots(figsize=(8.5, 4.8))
    sns.heatmap(
        colors.astype(float),
        annot=annotations,
        fmt="",
        cmap="YlGnBu",
        vmin=0,
        vmax=1,
        linewidths=0.5,
        cbar=False,
        ax=axis,
    )
    axis.set(title=f"Classification report – {title}", xlabel="Metric", ylabel="Class")
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def evaluate_and_save(
    model: torch.nn.Module,
    tokenizer: Any,
    frame: pd.DataFrame,
    spec: dict[str, Any],
    run: RunConfig,
    model_dir: Path,
    device: torch.device,
    split_name: str = "test",
    ngram_expert: Any = None,
) -> dict[str, Any]:
    dataset = DialogueDataset(
        frame, tokenizer, run.max_length, bool(spec.get("word_segment", False))
    )
    loader = DataLoader(
        dataset,
        batch_size=int(spec["batch_size"]),
        shuffle=False,
        collate_fn=DataCollatorWithPadding(tokenizer=tokenizer, return_tensors="pt"),
    )
    is_fusion = spec.get("architecture") == "visobert_ngram_fusion"
    if is_fusion:
        if ngram_expert is None:
            raise ValueError("N-gram fusion evaluation requires the fitted sparse expert")
        weights = spec["fusion"]
        if not math.isclose(
            float(weights["backbone_weight"]) + float(weights["ngram_weight"]), 1, abs_tol=1e-12
        ):
            raise ValueError("Fusion weights must sum to one")
        y_true, y_pred, loss = predict(
            model,
            loader,
            device,
            expert_probabilities=ngram_probabilities(ngram_expert, frame),
            fusion_weight=float(weights["ngram_weight"]),
        )
    else:
        y_true, y_pred, loss = predict(model, loader, device)
    metrics: dict[str, Any] = compact_metrics(y_true, y_pred, loss)
    report = classification_report(
        y_true,
        y_pred,
        labels=list(range(len(LABELS))),
        target_names=LABELS,
        output_dict=True,
        zero_division=0,
    )
    matrix = confusion_matrix(y_true, y_pred, labels=list(range(len(LABELS))))
    metrics["classification_report"] = report
    metrics["confusion_matrix"] = matrix.tolist()
    metrics["label_order"] = LABELS
    metrics["evaluation_split"] = split_name
    metadata = getattr(model, "_vietregdialog_checkpoint_metadata", {})
    metrics["best_epoch"] = metadata.get("best_epoch", metadata.get("epoch"))
    metrics["selection_metric"] = metadata.get("selection_metric", "val_loss")
    metrics["architecture"] = spec.get("architecture", "sequence_classification")
    metrics["loss_definition"] = "unweighted_cross_entropy_without_label_smoothing_mean"
    if is_fusion:
        metrics["architecture"] = "visobert_ngram_fusion"
        metrics["fusion"] = spec["fusion"]
        metrics["ngram_expert"] = spec["ngram_expert"]
        metrics["loss_definition"] = "negative_log_likelihood_of_fused_probabilities_mean"
    metrics["checkpoint_validation_loss"] = metadata.get(
        "checkpoint_validation_loss", metadata.get("best_val_loss")
    )
    metrics["checkpoint_loss_config"] = metadata.get("checkpoint_loss_config")
    metrics["training_seconds"] = getattr(model, "_vietregdialog_training_seconds", None)
    metrics["peak_cuda_memory_bytes"] = getattr(model, "_vietregdialog_peak_cuda_bytes", None)
    if "ema_decay" in spec:
        metadata = model._vietregdialog_checkpoint_metadata
        metrics["weight_source"] = metadata["weights"]
        metrics["best_epoch"] = metadata.get("best_epoch", metadata.get("epoch"))
        metrics["ema_decay"] = float(spec["ema_decay"])
        metrics["ema_start_epoch"] = int(spec.get("ema_start_epoch", 0))
    write_json(model_dir / f"{split_name}_metrics.json", metrics)
    title = f"{spec['display_name']} ({split_name})"
    plot_classification_report(report, model_dir / "classification_report.png", title)
    predictions = frame[["ID", "Đoạn hội thoại", "region"]].copy()
    predictions["predicted_region"] = [ID2LABEL[int(value)] for value in y_pred]
    predictions["correct"] = predictions["region"] == predictions["predicted_region"]
    predictions.to_csv(
        model_dir / f"{split_name}_predictions.csv", index=False, encoding="utf-8-sig"
    )

    fig, axis = plt.subplots(figsize=(7, 5.5))
    sns.heatmap(
        matrix, annot=True, fmt="d", cmap="Blues", xticklabels=LABELS, yticklabels=LABELS, ax=axis
    )
    axis.set(title=f"Confusion matrix – {title}", xlabel="Predicted", ylabel="Actual")
    fig.tight_layout()
    fig.savefig(model_dir / "confusion_matrix.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    return metrics


def summarize_predictions(root: Path, seeds: list[int], expected_ids: list[str]) -> pd.DataFrame:
    frames = []
    metrics = []
    reference_labels = None
    for seed in seeds:
        frame = pd.read_csv(root / f"seed_{seed}/test_predictions.csv", dtype={"ID": str})
        if frame["ID"].duplicated().any() or set(frame["ID"]) != set(expected_ids):
            raise ValueError(f"Missing or duplicate prediction IDs for seed {seed}")
        frame = frame.set_index("ID").loc[expected_ids].reset_index()
        for column in ("region", "predicted_region"):
            if not frame[column].isin(LABELS).all():
                raise ValueError(f"Unknown labels in {column}, seed {seed}")
        if reference_labels is not None and frame["region"].tolist() != reference_labels:
            raise ValueError("Ground-truth labels differ between seeds")
        reference_labels = frame["region"].tolist()
        y_true = frame["region"].map(LABEL2ID).to_numpy()
        y_pred = frame["predicted_region"].map(LABEL2ID).to_numpy()
        values = compact_metrics(y_true, y_pred, 0.0)
        metrics.append(
            {
                "seed": seed,
                **{key: values[key] for key in ("accuracy", "precision", "recall", "macro_f1")},
            }
        )
        frames.append(frame.assign(seed=seed))
    predictions = pd.concat(frames, ignore_index=True)
    pd.DataFrame(metrics).to_csv(root / "metrics_by_seed.csv", index=False)
    write_json(
        root / "metrics_summary.json",
        {
            "seeds": seeds,
            "samples_per_seed": len(expected_ids),
            "units": "fraction",
            "std_ddof": 1,
            "metrics": {
                key: {
                    "mean": statistics.mean(row[key] for row in metrics),
                    "std": statistics.stdev(row[key] for row in metrics)
                    if len(seeds) > 1
                    else None,
                }
                for key in ("accuracy", "precision", "recall", "macro_f1")
            },
        },
    )
    y_true = predictions["region"].map(LABEL2ID).to_numpy()
    y_pred = predictions["predicted_region"].map(LABEL2ID).to_numpy()
    matrix = confusion_matrix(y_true, y_pred, labels=list(ID2LABEL))
    pd.DataFrame(matrix, index=LABELS, columns=LABELS).to_csv(
        root / "confusion_matrix_pooled.csv", encoding="utf-8-sig"
    )
    write_json(
        root / "classification_report_pooled.json",
        classification_report(
            y_true,
            y_pred,
            labels=list(ID2LABEL),
            target_names=LABELS,
            output_dict=True,
            zero_division=0,
        ),
    )
    errors = []
    incorrect = predictions[predictions["region"] != predictions["predicted_region"]]
    for (id_, label, predicted), group in incorrect.groupby(["ID", "region", "predicted_region"]):
        errors.append(
            {
                "ID": id_,
                "region": label,
                "predicted_region": predicted,
                "seeds_with_error": len(group),
                "total_seeds": len(seeds),
                "seeds": ",".join(str(seed) for seed in group["seed"]),
                "dialogue": group["Đoạn hội thoại"].iloc[0] if "Đoạn hội thoại" in group else "",
            }
        )
    pd.DataFrame(
        errors,
        columns=[
            "ID",
            "region",
            "predicted_region",
            "seeds_with_error",
            "total_seeds",
            "seeds",
            "dialogue",
        ],
    ).to_csv(
        root / "errors_by_id.csv",
        index=False,
        encoding="utf-8-sig",
    )
    return predictions


def summarize_pairs(original: pd.DataFrame, rewritten: pd.DataFrame, destination: Path) -> None:
    pairs = original[["seed", "ID", "region", "predicted_region"]].merge(
        rewritten[["seed", "ID", "region", "predicted_region"]],
        on=["seed", "ID", "region"],
        suffixes=("_original", "_rewrite"),
        validate="one_to_one",
    )
    if len(pairs) != len(original) or len(pairs) != len(rewritten):
        raise ValueError("Original/rewrite predictions do not form complete pairs")
    pairs.to_csv(destination / "paired_predictions.csv", index=False, encoding="utf-8-sig")
    rows = []
    for seed, frame in pairs.groupby("seed"):
        for region in ["all", *LABELS]:
            group = frame if region == "all" else frame[frame["region"] == region]
            old, new = group["predicted_region_original"], group["predicted_region_rewrite"]
            row = {
                "seed": int(seed),
                "region": region,
                "n": len(group),
                "original_accuracy": float(old.eq(group["region"]).mean()),
                "rewrite_accuracy": float(new.eq(group["region"]).mean()),
                "RLR": float(old.eq(new).mean()),
            }
            if region == "all":
                for name, values in [("original", old), ("rewrite", new)]:
                    row[f"{name}_macro_f1"] = compact_metrics(
                        group["region"].map(LABEL2ID).to_numpy(),
                        values.map(LABEL2ID).to_numpy(),
                        0.0,
                    )["macro_f1"]
            row.update({f"predicted_{label}_count": int(new.eq(label).sum()) for label in LABELS})
            rows.append(row)
    pd.DataFrame(rows).to_csv(
        destination / "paired_metrics_by_seed.csv", index=False, encoding="utf-8-sig"
    )
    aggregated = []
    for region in ["all", *LABELS]:
        group = [row for row in rows if row["region"] == region]
        values = {
            key: {
                "mean": statistics.mean(row[key] for row in group),
                "std": statistics.stdev(row[key] for row in group),
            }
            for key in group[0]
            if key not in {"seed", "region", "n"}
        }
        aggregated.append({"region": region, "samples_per_seed": group[0]["n"], "metrics": values})
    write_json(
        destination / "paired_summary.json",
        {
            "mode": "inference_only",
            "seeds": sorted(pairs["seed"].unique().tolist()),
            "RLR_definition": "P(prediction_original == prediction_rewrite) on the same seed and ID",
            "units": "fractions for rates; counts for predicted-label distributions",
            "std_ddof": 1,
            "aggregate": aggregated,
        },
    )


def evaluate_rewrites(args: argparse.Namespace, seeds: list[int]) -> None:
    import joblib
    import sklearn

    if (
        not args.evaluate_only
        or args.force
        or args.validation_only
        or not args.multiseed
        or set(seeds) != set(PAPER_SEEDS)
        or args.models != ["visobert_ngram_fusion"]
        or args.checkpoint_dir is None
        or args.train_fraction != 1
        or args.val_fraction != 1
    ):
        raise ValueError(
            "Paired evaluation requires --evaluate-only, --checkpoint-dir, ViSoFusion and the five paper seeds; training options are not allowed"
        )
    original_splits = load_splits(Path(args.data_dir))
    rewrite_splits = load_splits(Path(args.rewrite_data_dir))
    columns = ["ID", "Đoạn hội thoại", "region"]
    for split in ("train", "val"):
        if original_splits[split][columns].to_dict("records") != rewrite_splits[split][
            columns
        ].to_dict("records"):
            raise ValueError(f"The {split} split must remain unchanged")
    rewritten = rewrite_splits["test"]
    if len(rewritten) != 201 or rewritten["region"].value_counts().to_dict() != {
        label: 67 for label in LABELS
    }:
        raise ValueError("The paper protocol requires 201 reviewed test rewrites, 67 per region")
    ids = rewritten["ID"].tolist()
    original = original_splits["test"].set_index("ID", drop=False).loc[ids].reset_index(drop=True)
    if original["region"].tolist() != rewritten["region"].tolist():
        raise ValueError("Rewrite source labels changed")
    spec = json.loads(Path(args.models_config).read_text(encoding="utf-8"))["visobert_ngram_fusion"]
    data_hashes = {
        name: hashlib.sha256((Path(args.data_dir) / name).read_bytes()).hexdigest()
        for name in ("data.csv", "train.csv", "val.csv", "test.csv")
    }
    source = args.checkpoint_dir.resolve()
    destination = (Path(args.output_dir) / "visobert_ngram_fusion").resolve()
    if source.is_relative_to(destination) or destination.is_relative_to(source):
        raise ValueError("Evaluation outputs must be separate from the checkpoint directory")
    artifacts = []
    for seed in seeds:
        model_dir = source / f"seed_{seed}"
        manifest = json.loads((model_dir / "run_manifest.json").read_text(encoding="utf-8"))
        if manifest.get("seed") != seed:
            raise ValueError(f"Checkpoint seed mismatch: {seed}")
        for field in ("architecture", "checkpoint", "revision", "fusion", "ngram_expert"):
            if manifest["spec"].get(field) != spec.get(field):
                raise ValueError(f"Checkpoint configuration mismatch: seed={seed}, field={field}")
        if any(
            manifest.get("data_sha256", {}).get(name) != value
            for name, value in data_hashes.items()
        ):
            raise ValueError(f"Checkpoint source data hashes do not match: seed={seed}")
        if int(manifest.get("run_config", {}).get("max_length", 256)) != args.max_length:
            raise ValueError("Token length differs from the training manifest")
        with h5py.File(model_dir / "model.h5", "r") as handle:
            metadata = json.loads(handle.attrs["metadata"])
        if metadata.get("training_signature") != manifest.get(
            "training_signature"
        ) or not manifest.get("training_signature"):
            raise ValueError("Checkpoint and training manifest signatures do not match")
        expert_path = model_dir / "ngram_expert.joblib"
        if not expert_path.exists():
            expert_path = source / "ngram_expert.joblib"
        expert_meta = json.loads(expert_path.with_suffix(".json").read_text(encoding="utf-8"))
        if (
            expert_meta.get("settings") != spec["ngram_expert"]
            or expert_meta.get("artifact_sha256")
            != hashlib.sha256(expert_path.read_bytes()).hexdigest()
            or expert_meta.get("signature") != manifest.get("ngram_expert_signature")
        ):
            raise ValueError("Saved n-gram expert does not match the training manifest")
        if expert_meta.get("sklearn_version") != sklearn.__version__:
            raise ValueError(
                f"Use scikit-learn {expert_meta.get('sklearn_version')} to load this saved expert"
            )
        saved = pd.read_csv(model_dir / "test_predictions.csv", dtype={"ID": str})
        if saved["ID"].duplicated().any() or set(saved["ID"]) != set(original_splits["test"]["ID"]):
            raise ValueError("Saved original test predictions are incomplete")
        artifacts.append((seed, model_dir, expert_path, saved.set_index("ID")))
    destination.mkdir(parents=True, exist_ok=False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    inventory = []
    for seed, model_dir, expert_path, saved in artifacts:
        tokenizer, model = load_saved_model(model_dir, spec, device)
        expert = joblib.load(expert_path)
        for condition, frame in [("original", original), ("rewrite", rewritten)]:
            output = destination / condition / f"seed_{seed}"
            output.mkdir(parents=True)
            evaluate_and_save(
                model,
                tokenizer,
                frame,
                spec,
                RunConfig(max_length=args.max_length),
                output,
                device,
                ngram_expert=expert,
            )
            if condition == "original":
                current = pd.read_csv(output / "test_predictions.csv", dtype={"ID": str}).set_index(
                    "ID"
                )
                if (
                    current.loc[ids, "predicted_region"].tolist()
                    != saved.loc[ids, "predicted_region"].tolist()
                ):
                    raise ValueError(
                        f"Original inference does not reproduce the saved predictions: seed={seed}"
                    )
        inventory.append(
            {
                "seed": seed,
                "model_sha256": hashlib.sha256((model_dir / "model.h5").read_bytes()).hexdigest(),
                "expert_sha256": hashlib.sha256(expert_path.read_bytes()).hexdigest(),
            }
        )
        del model, tokenizer, expert
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    old = summarize_predictions(destination / "original", seeds, ids)
    new = summarize_predictions(destination / "rewrite", seeds, ids)
    summarize_pairs(old, new, destination)
    write_json(
        destination / "checkpoint_inventory.json",
        {"mode": "inference_only", "device": str(device), "artifacts": inventory},
    )
    print(f"Paired evaluation complete; no training or refitting. Results: {destination}")


def main() -> None:
    args = parse_args()
    seeds = resolve_seeds(args)
    if args.rewrite_data_dir:
        if args.summarize_only:
            raise ValueError("Use paired evaluation and --summarize-only separately")
        evaluate_rewrites(args, seeds)
        return
    if args.checkpoint_dir:
        raise ValueError("--checkpoint-dir requires --rewrite-data-dir")
    if args.summarize_only:
        if not args.multiseed:
            raise ValueError("--summarize-only requires --multiseed")
        config = json.loads(Path(args.models_config).read_text(encoding="utf-8"))
        selected = list(config) if args.models == ["all"] else args.models
        ids = pd.read_csv(Path(args.data_dir) / "test.csv", dtype={"ID": str})["ID"].tolist()
        for key in selected:
            if key not in config:
                raise ValueError(f"Unknown model: {key}")
            summarize_predictions(Path(args.output_dir) / key, seeds, ids)
        return
    schedule_epochs = args.schedule_epochs if args.schedule_epochs is not None else args.epochs
    if args.epochs < 1 or schedule_epochs < args.epochs:
        raise ValueError("Require 1 <= epochs <= schedule_epochs")
    run = RunConfig(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        epochs=args.epochs,
        schedule_epochs=schedule_epochs,
        learning_rate=args.learning_rate,
        max_length=args.max_length,
        patience=args.patience,
        seed=args.seed,
        train_fraction=args.train_fraction,
        val_fraction=args.val_fraction,
    )
    seed_everything(run.seed)
    device = choose_device()
    print(f"Using device: {device}")
    with Path(args.models_config).open(encoding="utf-8") as handle:
        model_specs = json.load(handle)
    selected = list(model_specs) if args.models == ["all"] else args.models
    unknown = sorted(set(selected) - set(model_specs))
    if unknown:
        raise ValueError(f"Unknown models {unknown}; choices: {list(model_specs)}")

    output_dir = Path(run.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    splits = load_splits(Path(run.data_dir))
    splits["train"] = stratified_fraction(splits["train"], run.train_fraction, run.seed)
    splits["val"] = stratified_fraction(splits["val"], run.val_fraction, run.seed)
    print(
        f"Samples: train={len(splits['train'])}, val={len(splits['val'])}, "
        f"test={len(splits['test'])}"
    )
    for key in selected:
        spec = model_specs[key]
        if args.multiseed and not spec.get("revision"):
            spec["revision"] = AutoConfig.from_pretrained(spec["checkpoint"])._commit_hash
        model_root = output_dir / key
        manifest_path = model_root / "run_manifest.json"
        manifest = (
            json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
        )
        ngram_expert = None
        if spec.get("architecture") == "visobert_ngram_fusion":
            ngram_expert, expert_metadata = prepare_ngram_expert(
                splits["train"],
                model_root,
                spec,
                force=args.force,
                evaluate_only=args.evaluate_only,
                save_artifact=not args.no_save_model,
            )
            manifest["ngram_expert_signature"] = expert_metadata["signature"]
        records = []
        if args.multiseed:
            (model_root / "summary.json").unlink(missing_ok=True)
        for seed in seeds:
            seed_run = replace(run, seed=seed)
            seed_everything(seed)
            model_dir = model_root / f"seed_{seed}" if args.multiseed else model_root
            model_dir.mkdir(parents=True, exist_ok=True)
            signature = training_signature(key, spec, seed_run, not args.no_class_weights)
            write_json(
                model_dir / "run_manifest.json",
                {
                    **manifest,
                    "model_key": key,
                    "spec": spec,
                    "seed": seed,
                    "seeds": seeds,
                    "multiseed": args.multiseed,
                    "run_config": {**manifest.get("run_config", {}), **asdict(seed_run)},
                    "training_signature": signature,
                    "data_sha256": {
                        name: hashlib.sha256((Path(run.data_dir) / name).read_bytes()).hexdigest()
                        for name in ("data.csv", "train.csv", "val.csv", "test.csv")
                    },
                },
            )
            complete = artifact_complete(model_dir, signature)
            if complete and not args.force:
                print(f"[{key} seed={seed}] Matching artifact found: load model.h5")
                tokenizer, model = load_saved_model(model_dir, spec, device)
                history = []
            else:
                if args.evaluate_only:
                    raise FileNotFoundError(
                        f"[{key} seed={seed}] No matching artifact in {model_dir}"
                    )
                print(f"[{key} seed={seed}] Fine-tuning {spec['checkpoint']}")
                tokenizer, model, history = train_model(
                    key,
                    spec,
                    splits,
                    seed_run,
                    model_dir,
                    device,
                    not args.no_class_weights,
                    not args.no_save_model,
                    signature,
                )
            plot_history(
                history,
                model_dir / "training_curves.png",
                spec["display_name"],
                spec.get("selection_metric", "val_loss"),
            )
            evaluation_split = "val" if args.validation_only else "test"
            metrics = evaluate_and_save(
                model,
                tokenizer,
                splits[evaluation_split],
                spec,
                seed_run,
                model_dir,
                device,
                split_name=evaluation_split,
                ngram_expert=ngram_expert,
            )
            records.append(
                {"seed": seed, **{m: metrics[m] for m in ("accuracy", "precision", "recall", "f1")}}
            )
            print(
                f"[{key} seed={seed}] {evaluation_split} macro-F1={metrics['macro_f1']:.4f}, accuracy={metrics['accuracy']:.4f}"
            )
            del model, tokenizer
            gc.collect()
            torch.cuda.empty_cache()
        if args.multiseed:
            write_json(
                model_root / "summary.json",
                {
                    "model": key,
                    "seeds": seeds,
                    "n": len(records),
                    "evaluation_split": evaluation_split,
                    "metric_average": "macro",
                    "std_ddof": 1,
                    "units": "fraction",
                    "per_seed": records,
                    "metrics": {
                        m: {
                            "mean": statistics.mean(r[m] for r in records),
                            "std": statistics.stdev(r[m] for r in records)
                            if len(records) > 1
                            else None,
                        }
                        for m in ("accuracy", "precision", "recall", "f1")
                    },
                },
            )
    print(f"Done. Results: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
