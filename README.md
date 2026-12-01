# VietRegDialog

Research code for **Representing Vietnamese Regional Linguistic Diversity in Digital Media: Dialect Recognition and the Effects of AI-Based Text Rewriting**.

The study introduces **VietRegDialog**, a dataset of **3,313 dialogue segments from 12 Vietnamese television series**, and investigates two questions: identifying regional representation in dialogue and examining how these predictions change after LLM-based text rewriting.

The three labels, **Northern, Central, and Southern**, are *regional representation labels*. They describe regional representation in television dialogue rather than speakers' geographical origins, identities, or natural dialects.

## What this code implements

Starting from prepared and annotated dialogue data, the scripts support:

- Training and evaluating six language encoders using a fixed split by television series.
- Implementing **ViSoFusion**, which combines ViSoBERT with character-level TF-IDF n-grams and Logistic Regression.
- Aggregating metrics across five seeds, pooling confusion matrices, and exporting misclassified examples for qualitative analysis.
- Generating rewrite proposals with Qwen and evaluating paired original/reviewed texts using the same ViSoFusion checkpoints.

ViSoFusion uses character n-grams of length 2–5 and combines probabilities as follows:

```text
P(region | dialogue) = 0.4 × P_ViSoBERT + 0.6 × P_ngram
```

The n-gram branch is fitted only on the training set. The encoder, n-gram branch, label order, and fusion weights remain fixed during test and rewrite evaluation.

## Research results

The following results are reported in the study, expressed as **percentages — mean ± sample SD across five seeds**:

| ViSoFusion evaluation condition | Samples per seed | Accuracy | Macro-F1 | RLR |
| --- | ---: | ---: | ---: | ---: |
| Full original test set | 745 | 98.792 ± 0.164 | 98.487 ± 0.223 | — |
| Original texts in the paired subset | 201 | 97.41 ± 0.42 | 97.40 ± 0.42 | — |
| Rewritten texts with the same IDs | 201 | 69.15 ± 0.93 | 67.61 ± 1.24 | 70.65 ± 0.70 |

Results for the 201-sample subset are computed on the same IDs before and after rewriting and should not be compared directly with metrics on the full 745-sample test set. RLR measures prediction stability; it does not directly establish the preservation or loss of all dialectal features. Reproducing these values requires the corresponding data version, five checkpoints, and experimental environment.

## Repository contents

| Component | Purpose |
| --- | --- |
| [`train.py`](train.py) | Training, checkpoint loading for paired evaluation, and metric/error aggregation. |
| [`models.json`](models.json) | Model checkpoints and hyperparameters. |
| [`rewrite.py`](rewrite.py) | Test sample selection, Qwen rewrite proposal generation, and structural edit validation. |
| [`kaggle_manager.py`](kaggle_manager.py) | Preparing and submitting jobs, checking status, and downloading Kaggle outputs. |
| [`kaggle/run_kaggle.py`](kaggle/run_kaggle.py) | Entrypoint for execution on Kaggle GPUs. |
| [`requirements-kaggle.txt`](requirements-kaggle.txt) | Dependencies to install in addition to PyTorch. |

## Models, checkpoints, and versions

Qwen is the LLM used to generate rewrite proposals; the six encoders are used for classification. ViSoFusion is the proposed fusion configuration.

| Model | Checkpoint | Version / variant | Revision pinned in code |
| --- | --- | --- | --- |
| Qwen2.5-7B-Instruct | [`Qwen/Qwen2.5-7B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct) | Qwen 2.5, 7B, Instruct | `a09a35458c702b33eeacc393d103063234e8bc28` |
| BamiBERT | [`Qualcomm-AI-Research/BamiBERT`](https://huggingface.co/Qualcomm-AI-Research/BamiBERT) | - | - |
| ViSoBERT | [`uitnlp/visobert`](https://huggingface.co/uitnlp/visobert) | - | - |
| **ViSoFusion** | [`uitnlp/visobert`](https://huggingface.co/uitnlp/visobert) + TF-IDF / Logistic Regression | ViSoBERT with character n-grams of length 2–5 | `196a62afad9cbe4f52a54aabad828b13f0eec59a` |
| PhoBERT | [`vinai/phobert-base-v2`](https://huggingface.co/vinai/phobert-base-v2) | base-v2 | - |
| XLM-RoBERTa | [`FacebookAI/xlm-roberta-base`](https://huggingface.co/FacebookAI/xlm-roberta-base) | base | - |
| GoiBERT | [`TwoheartsTechnologies/GoiBERT-M`](https://huggingface.co/TwoheartsTechnologies/GoiBERT-M) | M | - |
| Vietnamese ELECTRA | [`NlpHUST/electra-base-vn`](https://huggingface.co/NlpHUST/electra-base-vn) | base-vn | `e52ff405b922a64778f843d0c75f4df7147fcdfa` |

A dash indicates that the configuration does not specify a version number or pin a revision. A revision is a checkpoint commit hash, distinct from the Transformers library version. Multi-seed runs resolve any unpinned revisions and record them in `run_manifest.json`.

Qwen is loaded with **NF4 4-bit double quantization**, **FP16** computation, and **greedy decoding** (`do_sample=False`). The prompt and edit validation rules are included in `rewrite.py`.

## Data format and access

| Local directory | Train | Validation | Test |
| --- | ---: | ---: | ---: |
| `data/dataset/` — original data | 1,641 | 927 | 745 |
| `data_rewrite/` — reviewed data | 1,641 | 927 | 201 |

Each directory has the following structure:

```text
data.csv       Dialogue text, regional labels, and source information
metadata.csv   Statistics by television series, region, and split
train.csv      Training IDs, in a single ID column
val.csv        Validation IDs, in a single ID column
test.csv       Test IDs, in a single ID column
```

`data.csv` must contain the columns `ID`, `Đoạn hội thoại` (dialogue text), and `region`. The accepted `region` values are `Miền Bắc` (Northern), `Miền Trung` (Central), and `Miền Nam` (Southern). These Vietnamese column names and label values must be preserved for compatibility with the code. Retain the fixed split by television series rather than creating a new random split.

In `data_rewrite/`, the training and validation sets remain unchanged. The test set contains **201 reviewed rewrites, 67 per region**, preserving the IDs and source labels of the original test samples. These rewrites are used only for evaluation.

## Environment and experimental configuration

Training requires **Python 3.11+ and a CUDA GPU**. Install a suitable PyTorch build for your GPU, then install the remaining dependencies:

```bash
pip install -r requirements-kaggle.txt
```

Checkpoint evaluation supports CPU execution; CSV aggregation does not require a GPU. Loading existing checkpoints requires an environment compatible with training, particularly the scikit-learn version recorded in `ngram_expert.json`.

Evaluation uses **five fixed seeds: 42, 123, 2024, 3407, 8888**, up to 40 epochs, and a maximum encoder input length of 256 tokens. Model-specific hyperparameters are defined in `models.json`; each run records its configuration and data hashes in a manifest.

**Reproducibility scope of the current configuration:** the six encoders select checkpoints using `val_loss`, while ViSoFusion uses `val_macro_f1`. ViSoBERT and ViSoFusion also differ in per-step batch size (8/32), gradient accumulation (8/2), and `min_delta` (0.001/0); both have an effective batch size of 64. Their comparison therefore does not constitute an ablation that holds all factors except the n-gram branch constant. Matching the reported results requires the manifests and artifacts from the corresponding runs; changing the checkpoint selection criterion creates a different experimental setting.

## Running the experiments

### 1. Train and evaluate on the original test set

```bash
python train.py --models all --data-dir data/dataset --output-dir outputs/original \
  --multiseed --seeds 42 123 2024 3407 8888
```

This command runs the six encoders and ViSoFusion. Replace `all` with a model key from `models.json` to run one configuration. Checkpoints, manifests, and predictions are written to `outputs/original/<model_key>/seed_<seed>/`. The n-gram branch is saved in the ViSoFusion directory and shared across seeds.

### 2. Aggregate metrics and prediction errors

```bash
python train.py --models all --data-dir data/dataset --output-dir outputs/original \
  --multiseed --seeds 42 123 2024 3407 8888 --summarize-only
```

This command reads saved predictions without training or running inference again. Each model directory contains:

| File | Contents |
| --- | --- |
| `metrics_by_seed.csv`, `metrics_summary.json` | Accuracy, Macro-Precision, Macro-Recall, and Macro-F1 per seed, plus mean ± sample SD (`ddof=1`). |
| `confusion_matrix_pooled.csv` | A confusion matrix pooling **3,725 predictions = 5 × 745**; rows are source labels and columns are predictions, ordered Northern–Central–Southern. |
| `classification_report_pooled.json` | Per-region Precision/Recall/F1 computed from pooled predictions. |
| `errors_by_id.csv` | Sample ID, source label, incorrect prediction, number of seeds with that error, seed list, and dialogue. |

Rates are stored as fractions between 0 and 1; multiply **both the mean and SD by 100** when reporting percentages. Per-region metrics from the pooled matrix differ from averages of per-region metrics across seeds. Linguistic characteristics and explanations of errors require contextual analysis; the exported error file identifies cases for examination.

### 3. Evaluate original and rewritten texts using the same checkpoints

Use the reviewed rewrites and five ViSoFusion checkpoints from the original experiment, together with their manifests, saved n-gram branch, and original test predictions:

```bash
python train.py --models visobert_ngram_fusion --data-dir data/dataset \
  --rewrite-data-dir data_rewrite --checkpoint-dir outputs/original/visobert_ngram_fusion \
  --output-dir outputs/paired --evaluate-only \
  --multiseed --seeds 42 123 2024 3407 8888
```

`--data-dir` identifies the original data used to verify checkpoint provenance; `--rewrite-data-dir` supplies rewrites for paired evaluation. The command loads the same checkpoint for both versions of each ID, **without training, fine-tuning, or refitting the n-gram branch**. It checks IDs/labels, training and validation data, data hashes, configuration, checkpoint signatures, and n-gram artifact hashes. Predictions on the originals must reproduce the saved exports.

Outputs are written separately to `outputs/paired/visobert_ngram_fusion/`:

- `paired_predictions.csv`: **1,005 pairs = 5 × 201**, including ID, seed, source label, and original/rewrite predictions.
- `paired_metrics_by_seed.csv`, `paired_summary.json`: Accuracy, Macro-F1, RLR, and post-rewrite label distributions, aggregated across five seeds.
- `original/`, `rewrite/`: predictions and metrics per seed; `checkpoint_inventory.json`: artifact hashes and inference-only execution mode.

Do not run this experiment by replacing only `--data-dir` with `data_rewrite`: the standard training path computes a different signature from the changed data. Use the paired evaluation mode above.

**RLR — Regional Label Retention Rate:**

```text
RLR = number of pairs with identical original and rewrite predictions / N
```

For each seed, `N=201`, or `N=67` for a single region. RLR includes all pairs, even when the original prediction is incorrect. Accuracy is measured against source labels; Macro-F1 averages F1 across the three labels. Compute each seed's metrics before calculating mean ± sample SD. Label distribution columns contain sample counts rather than percentages.

### 4. Generate a new rewrite version

```bash
pip install accelerate bitsandbytes
python rewrite.py
```

The script selects 201 samples from the original test set, 67 per region, and writes proposals to `outputs/rewrite_draft.jsonl`. Qwen receives neither regional labels nor ViSoFusion predictions. Automatic checks reject changes to digits, sentence-ending punctuation, speaker labels, and overlapping edits; structural validation does not establish semantic equivalence.

The rewrite dataset used in the study underwent **AI-assisted review**: proposals were examined, revised, or rejected in context before evaluation. A Codex assistant supported this review; the historical metadata does not record its underlying model/version. The dataset **has not undergone independent semantic-fidelity validation by annotators**.

Newly generated drafts are not the reviewed dataset. Review every dialogue, record acceptance/revision/rejection decisions, and preserve events, proper names, relationships, negation, quantities, time references, and speaker turns. Leave ambiguous expressions unchanged. After review, update the text in `data_rewrite/data.csv` while preserving IDs and source labels. Do not select edits based on classifier results; the script does not perform semantic review or overwrite the reviewed dataset automatically.

## Running on Kaggle

Run management commands locally with Python 3.11; training runs on Kaggle GPUs. The script reads the original data from `data/dataset/`. Upload only data you are authorized to use and check dataset/notebook access permissions before submitting jobs.

```bash
python3 kaggle_manager.py install-cli
python3 kaggle_manager.py auth
export KAGGLE_USERNAME="YOUR_KAGGLE_USERNAME"

python3 kaggle_manager.py run --models all --multiseed --seeds 42 123 2024 3407 8888
python3 kaggle_manager.py status
python3 kaggle_manager.py logs
python3 kaggle_manager.py download-reports --output kaggle-results
python3 kaggle_manager.py download-all --output kaggle-results
```

`download-reports` retrieves reports and predictions; `download-all` also retrieves checkpoints and the n-gram branch. After downloading, use the aggregation command with `--output-dir kaggle-results`. For rewrite evaluation, point `--checkpoint-dir` to `kaggle-results/visobert_ngram_fusion` or the corresponding directory containing all five seed folders.

Run a quick check in a separate notebook:

```bash
python3 kaggle_manager.py run-fast --models visobert_ngram_fusion \
  --fast-epochs 8 --kernel-slug vietregdialog-quick
python3 kaggle_manager.py status --kernel-slug vietregdialog-quick
```

A single seed or `run-fast` is intended for checks and does not replace a full five-seed evaluation. When using a custom `--kernel-slug`, use the same name for submission, status/log inspection, and output downloads. See `python3 kaggle_manager.py --help` for all options.
