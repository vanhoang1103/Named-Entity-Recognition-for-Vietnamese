# Vietnamese NER on WikiANN

This project compares CRF and XLM-RoBERTa for Vietnamese named entity recognition using the Vietnamese (`vi`) configuration of WikiANN. The labels are person (PER), organization (ORG), location (LOC), and outside (O).

> WikiANN is derived from Wikipedia and may contain noisy automatically assigned labels. The results in this project describe performance on the Vietnamese WikiANN configuration and should not be assumed to represent news or every type of Vietnamese text.

## 1. Requirements

- Python 3.10 or 3.11
- At least 8 GB of RAM; an NVIDIA GPU is recommended for fine-tuning XLM-R. CPU execution is supported but will be slow.
- An Internet connection on the first run to download the dataset and model.

### Using an NVIDIA GPU

The default script setting (`--device auto`) prefers CUDA and uses the CPU only when PyTorch cannot detect CUDA. After installing `requirements.txt`, open [PyTorch Get Started](https://pytorch.org/get-started/locally/), select Windows / Pip / Python and the CUDA version recommended by the page, then run the generated installation command in the terminal used for this project. This replaces a CPU-only PyTorch installation with a CUDA-enabled one. Training uses LoRA, gradient checkpointing, and mixed precision on CUDA to reduce VRAM usage.

```powershell
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CUDA unavailable')"
```

Start training only if the check prints `True` and the GPU name. You can explicitly require CUDA to avoid accidentally running on the CPU:

```powershell
python -m src.train_transformer --device cuda --batch-size 1 --max-length 96
```

To fall back to the CPU automatically when CUDA is unavailable, omit `--device cuda` or use `--device auto`. A GPU with limited VRAM may require `--batch-size 1` or `2`. To maintain a larger effective batch size while reducing peak memory use, set `--gradient-accumulation-steps`; for example, a physical batch size of 1 with 8 accumulation steps gives an effective batch size of 8.

## 2. Installation (Windows PowerShell)

```powershell
cd vietnamese-ner-wikiann
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If `py -3.11` is unavailable, install Python 3.10/3.11 or use `python -m venv .venv` instead.

## 3. Data

The data is loaded directly from Hugging Face with `datasets`; no download link from the instructor is required:

- Dataset: [unimelb-nlp/wikiann](https://huggingface.co/datasets/unimelb-nlp/wikiann)
- Configuration: `vi`
- The original `train`, `validation`, and `test` splits are used.
- Input field: `tokens`; label field: `ner_tags`

Do not commit copies of datasets or models to GitHub. An Internet connection is required on the first run; Hugging Face libraries cache the data locally. Review the dataset card and the current license/terms before distributing data or results.

### Adding PhoNER_COVID19 to the training set

The `--include-phoner-covid` option downloads the syllable-level **training** split from [VinAIResearch/PhoNER_COVID19](https://github.com/VinAIResearch/PhoNER_COVID19) at a pinned commit, saves it locally under `data/phoner_covid19/`, and appends it to the WikiANN training set. Validation and test remain WikiANN-only; no training data is mixed into them. Label mapping:

| PhoNER_COVID19 | WikiANN |
|---|---|
| `NAME` | `PER` |
| `ORGANIZATION` | `ORG` |
| `LOCATION` | `LOC` |
| Other types (`DATE`, `AGE`, diseases, patient IDs, etc.) | `O` |

PhoNER_COVID19 comes from COVID-19 news. Adding it may help in that domain but **does not guarantee** better results on all text. The `LOCATION`/`ORGANIZATION` labels and annotation guidelines may also differ between the two sources. Always compare validation F1 before drawing conclusions.

The PhoNER_COVID19 README restricts use to research/education, requires citation of the NAACL 2021 paper, and prohibits distribution of the dataset or modified versions. The downloaded data is excluded from the repository by `.gitignore`; do not include `data/phoner_covid19/` in the submission ZIP. Confirm the terms with the instructor if you need to share any artifacts.

Check the combined training-set size after downloading/combining:

```powershell
python -m src.check_data --include-phoner-covid
```

Check the dataset and label mapping:

```powershell
python -m src.check_data
```

### Verified label corrections in WikiANN training data

All 76 numeric-only ORG spans in Train were manually reviewed: 73 are years/results in competition records or the numeric album title `1989`, and are not PER/ORG/LOC entities; 3 ambiguous numeric/quote fragments were left unchanged. The 73 verified spans are listed in `data/verified_wikiann_train_corrections.json`. Before applying a change, the loader checks the exact tokens and original labels; newer manifests can specify the original and replacement label for each token to preserve valid BIO sequences when changing entity types. If the upstream data differs, processing stops with an error rather than applying a potentially incorrect change. The original dataset files are not modified.

These corrections are not applied to Validation or Test. Training also leaves corrections disabled by default to keep the baseline reproducible; enable them explicitly for an audit or a corrected-data experiment:

```powershell
python -m src.audit_dataset --apply-verified-corrections --output results/data_quality_audit_corrected.json
python -m src.train_transformer --device cuda --epochs 5 --batch-size 1 --gradient-accumulation-steps 8 --max-length 128 --learning-rate 2e-5 --lora-rank 16 --lora-alpha 32 --apply-verified-corrections --resume none
python -m src.train_crf --apply-verified-corrections --model-path models/crf_verified_corrections.joblib --output results/crf_validation_verified_corrections.json
```

Training with corrections is a new experiment; do not resume a checkpoint from the uncorrected baseline. Add `--no-promote` to save a run and its validation metrics without replacing the selected adapter in `models/xlmr_lora/`. Use this flag for ablations when you need to preserve the E5 baseline. The CRF command above saves its model and report separately and does not overwrite the baseline. Compare the baseline and corrected-data models on the same Validation split, including per-entity F1—especially ORG—before selecting a model.

## 4. Training and evaluation

### CRF baseline

`train_crf` uses only Train and Validation for model selection; Test is kept separate:

```powershell
python -m src.train_crf --include-phoner-covid
```

The model is saved to `models/crf.joblib`, and validation metrics are saved to `results/crf_validation.json`. Use the same data options for CRF and XLM-R to ensure a fair comparison.

### XLM-RoBERTa

```powershell
python -m src.train_transformer
```

By default, the script uses `xlm-roberta-base` with LoRA (rank 8, alpha 16), updating only the adapter and NER classification head. Gradient checkpointing and mixed precision are also enabled when using CUDA. On a 4 GB GPU, start with a batch size of 1 and a maximum sequence length of 96:

```powershell
python -m src.train_transformer --device cuda --epochs 3 --batch-size 1 --max-length 96 --learning-rate 2e-5 --include-phoner-covid --resume none
```

`--resume none` starts a new LoRA run with the additional data; it will not use an old checkpoint created without PhoNER. To continue an existing run, keep the same parameters and dataset flags as the original run and omit `--resume none`.

The terminal shows the device, batch progress, overall training progress, elapsed time, ETA, current loss, and batches per second. After each epoch, the script prints Validation F1 for both regular argmax and BIO-constrained decoding. Each experiment is saved by configuration under `models/xlmr_lora_runs/` and `results/xlmr_validation_<config>.json`; the model with the highest Validation F1 is placed in `models/xlmr_lora/` as the currently selected adapter. Resumable checkpoints are saved every 500 batches under `models/xlmr_checkpoints/`. When rerunning the same command with the same parameters, the latest compatible checkpoint is restored automatically. If you press `Ctrl+C`, the script also attempts to save the current position so training can continue later.

```powershell
# Automatically resume from the compatible checkpoint with the largest global step
python -m src.train_transformer --resume auto

# Start a new run without restoring an old checkpoint
python -m src.train_transformer --resume none
```

Checkpoints are used only when the training parameters match. `--resume none` always starts a new run; after stopping that run, omit `--resume none` or use `--resume auto` to continue. The script selects the compatible checkpoint with the largest global step across runs, not merely the checkpoint from the most recently created run. You can specify a checkpoint file with `--resume "models/xlmr_checkpoints/run-.../checkpoint-....pt"`. If you are switching from a run using `--max-train-samples`/`--max-eval-samples` to the full dataset, start a new run with `--resume none`. Model selection and experiments use only Validation; the training command does not calculate metrics on Test.

### Configuration experiments

Change one factor at a time, using the same validation split and number of epochs:

```powershell
# Check truncation and entity loss at max_length 128/192/256 before training
python -m src.analyze_lengths --split validation --max-lengths 128 192 256

# Rank 16, alpha 32, keeping the learning rate at 2e-5
python -m src.train_transformer --device cuda --epochs 5 --batch-size 1 --gradient-accumulation-steps 8 --max-length 128 --learning-rate 2e-5 --lora-rank 16 --lora-alpha 32 --resume none --no-promote

# Keep rank/alpha at 16/32 and change only the learning rate to 1e-5
python -m src.train_transformer --device cuda --epochs 5 --batch-size 1 --gradient-accumulation-steps 8 --max-length 128 --learning-rate 1e-5 --lora-rank 16 --lora-alpha 32 --resume none --no-promote

# Try LoRA rank 32, alpha 64
python -m src.train_transformer --device cuda --epochs 5 --batch-size 1 --gradient-accumulation-steps 8 --max-length 128 --learning-rate 2e-5 --lora-rank 32 --lora-alpha 64 --resume none --no-promote

# Compare max_length 192 and 256 after reviewing validation_length_profile.json
python -m src.train_transformer --device cuda --epochs 5 --batch-size 1 --gradient-accumulation-steps 8 --max-length 192 --learning-rate 2e-5 --lora-rank 8 --lora-alpha 16 --resume none --no-promote
python -m src.train_transformer --device cuda --epochs 5 --batch-size 1 --gradient-accumulation-steps 8 --max-length 256 --learning-rate 2e-5 --lora-rank 8 --lora-alpha 16 --resume none --no-promote

# Try increasing the ORG loss weight in a controlled way; compare validation with the default weight of 1.0
python -m src.train_transformer --device cuda --epochs 5 --batch-size 1 --gradient-accumulation-steps 8 --max-length 128 --learning-rate 2e-5 --lora-rank 8 --lora-alpha 16 --org-loss-weight 1.5 --resume none --no-promote
```

Each run above is an independent configuration; `--resume none` prevents restoring a checkpoint from another configuration. Keep the seed, dataset, and effective batch size fixed when comparing results. Use `--include-phoner-covid` only when intentionally measuring the effect of this data source, and use the same flag for every configuration being compared. Keep a configuration change only if it improves Validation F1, while also checking per-entity F1, especially ORG.

### Diagnose errors before retraining

Sample up to 200 Validation errors, selected in a round-robin manner across False Negative, False Positive, Boundary Error, and Classification Error categories. The report includes the sentence, gold/predicted spans, and separate indicators for boundary/type errors:

```powershell
python -m src.evaluate_transformer --model-dir models/xlmr_lora --split validation --batch-size 1 --error-analysis --error-limit 200 --output results/xlmr_validation_analysis.json --error-output results/xlmr_validation_errors.json
```

Audit BIO labels, count multi-token entities, and list surface forms assigned multiple types for manual review (different types do not automatically mean a label is incorrect):

```powershell
python -m src.audit_dataset
```

The audit analyzes only Train and Validation; do not use Test to modify the model or data. Add `--include-phoner-covid` to inspect the combined training data.

### Current diagnostic results and baseline

The currently selected LoRA adapter uses rank 16/alpha 32, learning rate `2e-5`, and 5 epochs, trained on 20,000 WikiANN training sentences. Its BIO-constrained Validation F1 is **0.8233**; PER is **0.8662**, LOC is **0.8382**, and ORG is **0.7619**. The latest analysis of this adapter counted 921 classification errors, 680 boundary errors, 261 false negatives, and 541 false positives. The 200-error sample contains 50 examples per category; ORG→LOC confusions account for 14 of the 50 classification errors in the sample. These are prediction errors compared with WikiANN labels; the WikiANN labels have not been independently verified as ground truth.

The Train/Validation audit found 0 invalid BIO sentences. Surface forms with multiple types (41 in Train, 15 in Validation) and numeric-only ORG entities (76/7,364 = **1.03%** in Train; 30/3,621 = **0.83%** in Validation) are **candidates for manual review**, not confirmed label errors. See `results/data_quality_audit.json` for entities with context. At max length 128, only one Validation sentence is truncated, and no entity tokens are lost; no sentences are truncated at 192/256. Therefore, there is no evidence that increasing the maximum length would significantly improve results on this split.

`results/xlmr_final_test.json` contains an older Test result for the rank-8 configuration, not the current rank-16 adapter. Do not use it to claim Test performance for the new baseline. Since Test has been inspected before, clearly label any rerun as a reference evaluation.

### Full XLM-R fine-tuning

This mode is available on suitable GPUs:

```powershell
python -m src.train_transformer --fine-tuning full --device cuda --epochs 5 --batch-size 1 --gradient-accumulation-steps 8 --max-length 128 --learning-rate 2e-5 --resume none
```

Full fine-tuning requires substantial VRAM; the program intentionally rejects GPUs with less than 16 GiB. The current 4 GB RTX 3050 is not suitable. Run this experiment on a larger GPU; do not attempt full fine-tuning on this GPU. LoRA and full fine-tuning results are stored under separate configurations, and inference/evaluation reads the model type from `training_config.json`.

### Validation and Test evaluation

Run on Validation to measure regular argmax versus BIO-constrained decoding and per-entity F1:

```powershell
python -m src.evaluate_transformer --model-dir models/xlmr_lora --split validation
```

Only after selecting an adapter using Validation F1, run the final Test evaluation once:

```powershell
python -m src.evaluate_transformer --model-dir models/xlmr_lora --split test
python -m src.evaluate_crf
```

These commands refuse to overwrite an existing Test report unless `--overwrite` is passed. To evaluate an individual XLM-R candidate, provide its directory under `models/xlmr_lora_runs/<config-hash>`. The XLM-R report includes raw argmax metrics, BIO-constrained metrics, and Precision/Recall/F1 for each entity type. The final reports are saved to `results/xlmr_final_test.json` and `results/crf_final_test.json`, respectively.

The current LoRA adapter is stored in `models/xlmr_lora/`.

### Evaluation rules

Precision, Recall, and F1 are calculated at the entity level using `seqeval` (strict IOB2). An entity is correct only when both its type and complete boundaries match. The Viterbi decoder disallows `I-TYPE` at the beginning of a sentence and allows it only after `B-TYPE`/`I-TYPE` of the same type. Special-token, padding, and unlabeled subtoken positions (`-100`) are excluded before decoding. Each epoch reports both argmax and constrained-decoding results to measure the decoder's effect directly. The Test set is evaluated only after model selection using Validation.

## 5. Highlighting demo

After training at least one model:

```powershell
streamlit run app.py
```

The demo defaults to CRF because its current entity-level Validation F1 is higher than XLM-R on the same WikiANN split (`0.8497` versus `0.8233`). Select XLM-R from the dropdown to compare the models. Enter Vietnamese text and click **Recognize**. The demo uses a simple regular expression to split text into tokens separated by whitespace; this is a limitation of the demo and does not replace the preprocessing used for the official test split.

## 6. Reporting results

After evaluation, fill in the Test metrics from `results/crf_final_test.json` and `results/xlmr_final_test.json` in the table below (do not enter assumed results):

| Model | Precision | Recall | Entity F1 |
|---|---:|---:|---:|
| CRF | Run to fill in | Run to fill in | Run to fill in |
| XLM-RoBERTa | Run to fill in | Run to fill in | Run to fill in |

### Error analysis

After obtaining results, inspect Test examples where the model misses an entity or predicts incorrect boundaries/types. Include a few real examples, possible causes, and a note that WikiANN's automatically assigned labels may be noisy. Do not use Test to tune hyperparameters.

## 7. Project structure

```text
src/
  common.py                 Shared data loading, labels, and metrics
  check_data.py             Dataset statistics and checks
  train_crf.py              Train the CRF baseline
  train_transformer.py      Fine-tune XLM-RoBERTa
  decoding.py               Viterbi decoding for valid BIO sequences
  evaluate_crf.py           Final CRF Test evaluation
  evaluate_transformer.py   XLM-R evaluation on Validation/Test
  error_analysis.py         Categorize and sample span-level errors
  audit_dataset.py          Audit BIO labels and surface consistency
  analyze_lengths.py        Measure truncation and entity loss by max length
  evaluation.py             Shared evaluation and reporting
  inference.py              Prediction and BIO-to-span conversion
app.py                      Streamlit demo
```

## 8. Citations

Cite the WikiANN/multilingual NER dataset using the information on its dataset card and the original dataset paper. Also cite XLM-RoBERTa if it is used. Record the dataset download date, library versions, training parameters, seed, and experimental results in the report to make the work reproducible.
