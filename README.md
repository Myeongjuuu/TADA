# TADA

Implementation of **Multi-Scale Temporal Fusion Network with Encoding-Guided
Reciprocal Re-ranking for ECoG-to-Text Semantic Decoding**.

This repository provides data preparation, lag-resolved GPT-2 encoding,
shared neural alignment, model training, and source/held-out participant evaluation.

## Method

The subsections follow Section II of the paper.

![Overview of existing approaches and the proposed TADA framework (Fig. 1)](results/figures/fig1_tada_framework.png)

### A. Lag-Resolved Encoding and Shared Neural Alignment

**Lag-resolved encoding.** A ridge regression model predicts high-gamma responses
from contextual word embeddings at each temporal lag relative to word onset.
Performance is the held-out Pearson correlation across significant electrodes.

![Lag-resolved encoding of contextual word embeddings](results/figures/lag_resolved_semantic_encoding.svg)

Each point is a 200-ms response window centered at that lag. Thin curves are individual
participants, and bars above the plot mark the three decoding windows. This plot supplements Section II-A and is not printed in the paper.

**Shared neural alignment.** For cross-subject retrieval, ECoG responses are aligned
with a shared response model (SRM) at three word-onset-aligned temporal scales:
short (+25 to +275 ms), medium (-162.5 to +462.5 ms) and long (-600 to +900 ms).
SRM is fitted independently for each window and temporal bin on source-participant
outer-training responses. The projection for a held-out participant is estimated
from that participant's training ECoG only, without text targets or test words.

### B. Temporal-Aware Multi-Scale Fusion Decoding

A shared temporal encoder with scale-specific layer normalization processes each
SRM-projected response. The concatenated representation is fused by a sparse
mixture of six experts, keeping the top two. Routing is conditioned on a per-scale
*alignment-reliability* descriptor estimated from unlabeled training ECoG: the
participant's per-window correlation with the source-participant average. Training
combines point-wise embedding regression, semantic hard-negative ranking and
expert load balancing.

### C. Encoding-Guided Reciprocal Re-ranking

At inference, a ridge encoding model predicts the SRM-aligned neural response to
each candidate text embedding. Brain-to-text similarity and text-to-neural
consistency are z-scored across candidates and summed with a re-ranking weight.
The encoding model and weight are selected on source-participant validation data
only, and EGR does not modify the trained decoder.

## Install

Use Linux/WSL with Python 3.10-3.12. Install a PyTorch build matching your GPU,
then install the package and SRM dependencies:

```bash
python -m pip install -e '.[srm]'
python -c "from mpi4py import MPI; from brainiak.funcalign.srm import SRM; print(MPI.Get_library_version())"
```

## Prepare inputs

Run from the repository root. Download the official preprocessed high-gamma
and stimuli from [Podcast ECoG / OpenNeuro ds005574](https://openneuro.org/datasets/ds005574)
(Bash, Python and `wget` required), then obtain the significant-electrode mask:

```bash
bash scripts/download_official_preprocessed.sh data/source/ds005574
python scripts/fetch_electrode_metadata.py
python scripts/run_experiments.py --stage prepare
```

Expected source files:

```text
data/source/ds005574/
  derivatives/ecogprep/sub-XX/ieeg/sub-XX_task-podcast_desc-highgamma_ieeg.fif
  stimuli/podcast_transcript.csv
  stimuli/gpt2-xl/transcript.tsv
  stimuli/gpt2-xl/features.hdf5    # layer-24
data/metadata/all_subject_sig.csv
```

The electrode mask is pinned to Podcast Benchmark revision
`beac7e932d77f08a934520a7e84f369a7e6d03c8` and checked by SHA-256.
The dataset downloader resolves upstream `main`; strict replication requires
the original validated source snapshot. Dataset and external inputs retain
their upstream license and attribution requirements.

## Run the paper experiments

```bash
# Section II-A: lag-resolved encoding analysis and its plot
python scripts/run_experiments.py --stage figure

# Tables I-III: train and evaluate every decoding method
python scripts/run_experiments.py --stage decoding --device cuda

# Fig. 2: scoring-strategy comparison, after the decoding (or egr) stage
python scripts/run_experiments.py --stage egr-scoring
```

Select an individual method with `--stage pca`, `srm`, `short`, `medium`, `long`,
`multi`, or `egr`. `--stage all` performs preparation, the encoding analysis,
all decoding experiments, and the Fig. 2 comparison sequentially. `--dry-run` prints commands without
executing them or writing files.

| Paper method | Stage | Variant | Generated output |
|---|---|---|---|
| PCA / PCA+HA | `pca` | `pca` / `pca_ha` | `results/pca/` |
| SRM | `srm` | `direct` | `results/srm_cnn/` |
| Short-only | `short` | `matched_short_combined` | `results/short/` |
| Medium-only | `medium` | `matched_direct_combined` | `results/medium/` |
| Long-only | `long` | `matched_long_combined` | `results/long/` |
| Multi-scale (w/o EGR) | `multi` | `multiscale_fusion_combined` | `results/multi/` |
| TADA (w/ EGR) | `egr` | multi-scale decoder + z-scored ridge re-ranking | `results/egr/` |

The optional `--stage multi-gate` trains the softmax-gate fusion control
(`multiwindow_combined`), which earlier versions of this repository used as the
multi-scale decoder. To reproduce the earlier EGR, run
`run_encoding_guided_rerank.py --decoder-variant multiwindow_combined --score-mode raw`.

Every method evaluates eight held-out configurations: 01, 03, 04, 05, 06, 07,
08, 09. Each configuration trains the decoder on the other seven participants.
`sub-XX/summary.json` records per-fold source and held-out AUC-ROC, pairwise
accuracy, Top-10, Top-50 and MRR, together with the run configuration.
For EGR these are `source_base_mean`, `source_egr_mean`, `held_out_base_mean`
and `held_out_egr_mean`. Other methods use variant-specific `source_mean`
and `held_out_mean`.

Defaults: five chronological folds, target PCA50, SRM k=5/100 iterations,
seed 0, maximum 100 epochs, patience 10, batch size 32, source validation 0.1.
Short/medium/long/multi use the combined point-wise and hard-negative ranking loss.
PCA and PCA+HA use the matched medium-window decoder. EGR's entry point trains
and evaluates its base decoder in the same run; ridge alpha and score weight
are selected on source validation data. Re-ranking does not update the decoder.

To recover table means, average source participants and folds within each
held-out configuration, then calculate mean and sample SD across the eight
configurations. Held-out statistics use the eight participant-level means.
Optional reproduction of the paper's AUC significance tests:

```bash
python scripts/analyze_statistics.py
```

This optional step requires completed five-fold medium, long, multi and EGR runs.
It is not needed to train or evaluate models.

## Reference results and tables

![Comparison of retrieval scoring strategies in held-out cross-subject evaluation (Fig. 2)](results/figures/fig2_egr_scoring.png)

Fig. 2 compares base, encoding-only, candidate-shuffled EGR and full EGR scoring
(*p*<sub>Holm</sub> < 0.05). Participant-level values and tests are in
`results/egr_scoring_strategies/`; redraw it with `python scripts/plot_egr_scoring.py`.

Selected reference configurations and fold metrics are included under
`results/`, with generated tables in `reports/`. Check all 160 tabulated
means and sample SDs without downloading data or installing scientific packages:

```bash
python scripts/summarize_paper.py --check-manuscript
```

For tables from a complete new run, use:

```bash
python scripts/summarize_paper.py --layout run --results-root results --output-dir results/tables
```

See [the paper-to-code mapping](docs/PAPER_MAP.md),
[reproduction instructions](docs/REPRODUCE.md), and
[data layout](data/README.md) for details.

## Paths and test runs

The runner accepts `--source-root`, `--electrode-file`, `--cache-root` (parent
of the three cache folders), `--output-root`, and `--held-out-subjects`.
Use these options to reuse previously prepared inputs. For a short test run:

```bash
python scripts/run_experiments.py --stage decoding --held-out-subjects 03 --max-words 300 --epochs 2 --patience 2 --outer-folds 2 --output-root results/smoke
```

This limited run checks training/evaluation wiring, not scientific performance.
It uses all eight participants' existing caches but evaluates one held-out
participant. Full paper runs omit the debugging limits.

## Code

```text
src/tada/models.py              residual temporal encoder and multi-window fusion decoders
src/tada/losses.py              semantic hard-negative mining and ranking loss
src/tada/srm_cnn_baseline.py    SRM, preprocessing, baseline and retrieval metrics
src/tada/multiwindow_srm.py      multi-window projections, alignment reliability, decoder training
scripts/                       data preparation, training/evaluation, figure analysis
```

The figure analysis uses GPT-2 semantic encoding with 200-ms windows, a 50-ms
step, and ridge alpha 100.

References: [Podcast Benchmark](https://github.com/hassonlab/podcast-benchmark),
[SRM-Encoding](https://github.com/pritamarnab/SRM-Encoding). The gated expert
mixture builds on MIND (Yin et al., ICASSP 2026).
