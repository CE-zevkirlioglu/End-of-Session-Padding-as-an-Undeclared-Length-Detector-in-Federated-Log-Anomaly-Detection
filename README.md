# End-of-session padding as an undeclared length detector in federated log anomaly detection

Code and result tables for the manuscript

> C. E. Zevkirlioğlu and B. Yılmazel, "End-of-Session Padding as an Undeclared Length Detector in Federated Log Anomaly Detection: A Controlled Protocol Study" (manuscript in preparation).

The study measures how much of the reported F1 of a next-event prediction detector (a DeepLog-style LSTM) comes from the way sessions shorter than the prediction window are handled. Two evaluation protocols are compared that differ only in the treatment of the padding symbol:

- **masked**: padding positions are removed before the recurrent layer and are never a target;
- **padding-inclusive**: the padding symbol is an ordinary vocabulary item, and every short session yields one extra end-of-session target.

The experiments use HDFS and BGL from the Loghub collection, a centralized setting and 20 federated configurations (10 clients, four training schemes), with five seeds each.

## Contents

```
src/fllog/          library: parsing, sessions, windows and the two protocols, model, training, federated loop, evaluation
scripts/            pipeline and experiment scripts (see below)
paper/              scripts that build the tables and figures of the manuscript from the report tables
configs/default.yaml            default settings (window, model size, partition, decision rule)
configs/runs/*.json             one entry per federated experiment: options, seeds and record names
results_tables/     tables of the published runs: the tables behind the manuscript and the report tables they were built from (CSV)
tests/              unit tests (pytest)
```

`src/fllog/fl.py` also contains training options that this study does not use. The experiments of the manuscript use only FedAvg, head sharing and local-only training.

## Terms used in file names, options and output columns

| Term | Meaning |
|---|---|
| `masked`, `padding_included` | the two protocols (`m` and `p` in folder names and cell codes, training protocol first: `mm`, `mp`, `pm`, `pp`) |
| `head_sharing` | only the output layer is averaged across clients |
| `fedavg` | all layers are averaged |
| `local` | local-only training (no exchange) |
| `iid`, `dir0.5`, `dir0.1` | IID and Dirichlet client partitions |
| `natural` | natural BGL partition (by rack row) |
| `plain` | plain arrangement (no prior correction, client threshold) |
| `calibrated` | calibrated arrangement (prior correction and threshold scheme chosen on validation data) |
| `calibrated+short` | calibrated arrangement with the declared short-session bound |
| `short`, `long` | sessions with at most W events, and longer ones |
| `unseen` | test sessions whose event sequence occurs in no normal training session |
| `train`, `validation`, `test`, `drift` | the data splits (the drift slice exists only for BGL) |

## Installation

Python 3.12 or 3.13 is required.

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.lock.txt
.venv/bin/python -m pytest tests -q
```

The experiments were run with PyTorch 2.15.0 and Flower 1.44.0. `requirements.txt` lists the direct dependencies and `requirements.lock.txt` the complete set of versions.

## Data

The raw logs are not part of this repository. HDFS_v1 and BGL are distributed with Loghub (Zenodo record 8196385). Unpack them so that the following files exist:

```
data/tmp/HDFS_extracted/HDFS.log
data/tmp/HDFS_extracted/preprocessed/anomaly_label.csv
data/tmp/HDFS_extracted/preprocessed/Event_traces.csv
data/tmp/BGL_extracted/BGL.log
```

`scripts/build_sessions.py` compares its HDFS sessions with `Event_traces.csv`. The optional threshold sweep (`scripts/sweep_drain_threshold.py`) also reads `preprocessed/HDFS.log_templates.csv`.

## Pipeline

All commands are run from the repository root. Tables and figures of the report scripts are written to `outputs/`, processed data to `data/processed/` and run records to `results/`.

```bash
# 1. parsing (Drain), sessions, labels and splits
python scripts/parse_logs.py --dataset HDFS
python scripts/parse_logs.py --dataset BGL
python scripts/build_sessions.py --dataset HDFS
python scripts/build_sessions.py --dataset BGL

# 2. client partitions (IID, Dirichlet, natural BGL partition) and the federated vocabulary
python scripts/partition_clients.py
python scripts/federated_drain.py
```

| Script | Purpose |
|---|---|
| `scripts/parse_logs.py` | parses the raw log with Drain (centralized reference) |
| `scripts/sweep_drain_threshold.py` | sweep of the Drain similarity threshold |
| `scripts/build_sessions.py` | sessions, labels, splits, and the vocabulary learned from the training split |
| `scripts/partition_clients.py` | session types and the client partitions |
| `scripts/federated_drain.py` | per-client parsing and reconciliation of the vocabulary |
| `scripts/run_centralized.py`, `scripts/report_centralized.py` | centralized runs and their tables |
| `scripts/run_window_sizes.py`, `scripts/summarize_window_sizes.py` | window sizes 13 and 20, unseen test sessions |
| `scripts/run_federated_protocols.py` | one federated configuration, trained under one protocol and scored under both |
| `scripts/report_federated_protocols.py`, `scripts/summarize_federated_protocols.py` | federated tables |
| `scripts/run_federated_prior.py` | the training path of the stored masked runs (see below) |
| `scripts/threshold_schemes.py`, `scripts/decision_common.py` | decision rule and threshold schemes shared by the report scripts |

## Experiments

### Centralized runs (Tables 3 and 5)

```bash
python scripts/run_centralized.py --dataset HDFS --arch standard --seeds 0 1 2 3 4
python scripts/run_centralized.py --dataset BGL  --arch standard --seeds 0 1 2 3 4
python scripts/report_centralized.py
```

Every seed is trained once under each protocol, and every model is scored under both protocols, which gives the four cells of the train-by-evaluation design. `report_centralized.py` writes the centralized tables to `outputs/tables/` (`centralized_protocol_2x2.csv`, `centralized_delta_pad.csv`, `centralized_short_long_sessions.csv`). It reports standard deviations with divisor n, whereas the manuscript reports sample standard deviations (divisor n − 1).

### Window sizes 13 and 20 and unseen test sessions (Tables 8 and 10)

```bash
python scripts/run_window_sizes.py --windows 13 20 --seeds 0 1 2 3 4
python scripts/summarize_window_sizes.py --windows 10 13 20 --out outputs/tables
```

### Federated runs (Tables 4, 6 and 9, Figures 3 and 4)

`scripts/run_federated_protocols.py` trains one configuration under the protocol given with `--train` and scores it under both protocols. The records are written to `results/protocols_<training><evaluation>/`, for example `protocols_pm` for padding-inclusive training and masked evaluation.

```bash
for D in "HDFS iid" "HDFS dir0.1" "BGL iid" "BGL dir0.1" "BGL natural"; do
  set -- $D
  for P in masked padding_included; do
    python scripts/run_federated_protocols.py --dataset $1 --scenario $2 --method head_sharing --rounds 6  --local-samples 32768 --train $P --seeds 0 1 2 3 4
    python scripts/run_federated_protocols.py --dataset $1 --scenario $2 --method fedavg       --rounds 6  --local-samples 32768 --train $P --seeds 0 1 2 3 4
    python scripts/run_federated_protocols.py --dataset $1 --scenario $2 --method local        --rounds 6  --local-samples 32768 --train $P --seeds 0 1 2 3 4
    python scripts/run_federated_protocols.py --dataset $1 --scenario $2 --method fedavg       --rounds 50 --local-samples 4096 --eval-every 5 --train $P --seeds 0 1 2 3 4
  done
done
```

`configs/runs/protocols_pp.json` and `configs/runs/protocols_mm.json` list the runs that were made for the manuscript with their options, seeds and durations. In the manuscript, the masked runs of FedAvg with 50 rounds and of local-only training were taken from records that had been produced earlier with the same training path (`scripts/run_federated_prior.py`). The loop above trains them with `run_federated_protocols.py` instead, which the report script accepts in their place.

The report and summary tables are then produced with

```bash
python scripts/report_federated_protocols.py --out outputs/tables --rule
python scripts/summarize_federated_protocols.py --tables outputs/tables
```

### Tables and figures of the manuscript

```bash
python paper/make_tables.py results_tables/protocols_per_run.csv results_tables
python paper/exposure_and_baselines.py data/processed/HDFS/sessions/sessions.parquet data/processed/BGL/sessions/sessions.parquet results_tables
python paper/make_figures.py data/processed/HDFS/sessions/sessions.parquet data/processed/BGL/sessions/sessions.parquet results_tables results_tables/protocols_per_client.csv outputs/figures
```

`results_tables/protocols_per_run.csv` (one row per run, cell and arrangement) and `results_tables/protocols_per_client.csv` (one row per run and client) are the report tables of the published federated runs. The first command needs nothing else: it rebuilds the four federated tables of the manuscript from the per-run table without any training, and the files it writes are byte-identical to the stored ones. After a new set of runs, pass `outputs/tables/protocols_per_run.csv` and `outputs/tables/protocols_per_client.csv` instead. The other two commands need the session files of step 1 of the pipeline.

| Manuscript item | File in `results_tables/` | Produced by |
|---|---|---|
| Table 3 | `centralized_protocol_2x2.csv` | `scripts/report_centralized.py` |
| Centralized Δpad, single-rule results and tests (text around Table 3) | `centralized_delta_pad.csv` | `scripts/report_centralized.py` |
| Table 5 | `centralized_short_long_sessions.csv` | `scripts/report_centralized.py` |
| Table 4, Figure 3 | `fed_delta_pad.csv` | `paper/make_tables.py` |
| Table 6 | `fed_train_eval.csv` | `paper/make_tables.py` |
| Table 7 | `exposure_by_window.csv` | `paper/exposure_and_baselines.py` |
| Table 8 | `window_summary.csv` | `scripts/summarize_window_sizes.py` |
| Table 9 | `declared_channel.csv` | `paper/make_tables.py` |
| Table 10 | `unseen_summary.csv` | `scripts/summarize_window_sizes.py` |
| Differences between schemes (Section 5.3) | `method_differences.csv` | `paper/make_tables.py` |
| Frequency rule and length-only detector (Section 5.2) | `hdfs_baselines.txt` | `paper/exposure_and_baselines.py` |
| Session-length groups at three window sizes | `window_length_groups.csv` | `scripts/summarize_window_sizes.py` |
| One row per centralized HDFS run at the three window sizes | `window_per_run.csv` | `scripts/summarize_window_sizes.py` |
| One row per federated run, cell and arrangement | `protocols_per_run.csv` | `scripts/report_federated_protocols.py` |
| One row per federated run and client (Figure 4) | `protocols_per_client.csv` | `scripts/report_federated_protocols.py` |

The three centralized tables give every value as mean ± standard deviation with divisor n, as `report_centralized.py` writes them. Table 3 of the manuscript shows the same means with sample standard deviations (divisor n − 1).

## Hardware and repeatability

The main experiments were run on an Apple M2 machine with the MPS backend. The runs with windows of 13 and 20 events were made on a Linux machine on the CPU. One centralized run (HDFS, window 10, seed 0, both protocols) was repeated on that machine, and the F1 values of the four cells differed from the original ones by at most 0.14 points. Repeating a run on the same machine gave identical session scores. On other hardware or with other library versions the last digits of the results can differ.

## Relation to the code that produced the results

The experiments of the manuscript were run with a working copy of this code in which file names, identifiers, command-line options, names on disk and report labels were in Turkish. This repository is that code translated into English. The translation was meant to change names and texts only. Three things differ from the working copy on purpose:

- **Number format in report tables.** Tables written by the report scripts use a decimal point, a comma for thousands and the percent sign after the number. The working copy used the Turkish format.
- **Row order in some tables.** Tables whose rows are sorted by a label follow the English labels, so `natural` now comes after `iid` and `calibrated` before `plain`. The values in the rows are the same.
- **Labels of the random streams.** Every random stream (data split, client partition, initial weights, client sampling) is seeded by hashing a label, and those labels were Turkish words. `src/fllog/seed.py` keeps the nine words in the table `PUBLISHED_STREAM_LABELS` and maps the English labels to them before hashing. Splits, partitions and initial weights are therefore the same as in the published runs. These nine words are the only Turkish left in the code.

### Where the stored tables come from

Every file under `results_tables/` holds output of the working copy, that is, of the published runs. None of them was produced by running the full experiments again with the translated code. Run records written by the working copy (`.json` and `.npz` files under `results/`) carry the old key names and are not part of this repository.

| Files | State |
|---|---|
| `fed_delta_pad.csv`, `fed_train_eval.csv`, `declared_channel.csv`, `method_differences.csv`, `exposure_by_window.csv`, `hdfs_baselines.txt` | byte-identical to the files of the working copy |
| `window_summary.csv`, `unseen_summary.csv`, `window_per_run.csv`, `window_length_groups.csv` | files renamed and header rows translated, every other line byte-identical |
| `protocols_per_run.csv`, `protocols_per_client.csv` | column names and category labels renamed (31 and 3 distinct labels), no numeric cell changed |
| `centralized_protocol_2x2.csv`, `centralized_delta_pad.csv`, `centralized_short_long_sessions.csv` | labels and number format converted to what `report_centralized.py` writes, all 240 numbers equal to the originals |

### How the translation was checked

1. **Unit tests.** The 84 unit tests pass in both versions.
2. **End-to-end comparison on synthetic logs.** Both versions were run on the same synthetic logs in HDFS, BGL and Thunderbird format, with small training budgets, in 51 steps each: parsing, session building, the Drain threshold sweep, client partitioning, federated Drain, centralized training and its report, runs with windows of 13 and 20 events (the second with `--full-evaluation`) and their summary, federated runs with head sharing, FedAvg and local training under both protocols, a run with `--save-weights`, the federated report and summary scripts, `paper/exposure_and_baselines.py`, and the Thunderbird pipeline from parsing to federated runs. All steps finished without error in both versions. Each version wrote 361 output files (session and partition files, model weights, score arrays, run records, tables and figures). The files were paired one to one, and 13.6 million numbers in them were compared. All were identical. Timings, the device name, the PyTorch version and file sizes were left out (312 fields), and the 20 figures were only checked for presence because their labels differ by language. The translated code in this comparison is the code of this repository. Only the training budgets in two scripts and the names of the stored runs that the report script looks for were reduced, in the same way in both versions.
3. **Tables of the manuscript from the published per-run table.** `paper/make_tables.py results_tables/protocols_per_run.csv` reproduces `fed_delta_pad.csv`, `fed_train_eval.csv`, `declared_channel.csv` and `method_differences.csv` byte for byte, and the script of the working copy gives the same four files from the table with the old names. `paper/make_figures.py` drew pixel-identical figures in the two versions.

### Limits

- The full experiments on the real logs were not repeated with the translated code. The evidence for equal behaviour is the comparison on synthetic logs with small budgets and the reproduction of the four federated tables.
- The stored tables other than those four were not regenerated with the translated code. `exposure_by_window.csv` and `hdfs_baselines.txt` need the session files of the real logs, and the window-size and centralized tables need the run records of the working copy. The scripts that write them were run in the comparison of point 2 on synthetic data.
- `paper/make_tables.py` and `paper/make_figures.py` need five seeds per configuration and were therefore not part of point 2. They were checked as described in point 3.
- The command-line entry of `scripts/threshold_schemes.py` reads the records of an earlier experiment series (`results/federated_base/`) that no script of this repository writes. It was not run. The report scripts import its functions, and those were exercised in point 2.
- The synthetic logs follow the line formats of the three datasets and nothing else. They say nothing about detection quality.

## Licence

MIT, see `LICENSE`.
