# Paper-to-code mapping

**Multi-Scale Temporal Fusion Network with Encoding-Guided Reciprocal
Re-ranking for ECoG-to-Text Semantic Decoding**.

| Paper item | Entry point | Included reference results |
|---|---|---|
| Fig. 1: framework overview | drawn figure | `figures/fig1_tada_framework.{png,pdf}` |
| Fig. 2: retrieval scoring strategies | `analyze_egr_scoring.py`, `plot_egr_scoring.py` | `egr_scoring_strategies/`, `figures/fig2_egr_scoring.{png,pdf}` |
| Section II-A: lag-resolved encoding | `run_lag_resolved_encoding.py`, `plot_lag_resolved_encoding_svg.py` | `lag_resolved_semantic_encoding/`, `figures/lag_resolved_semantic_encoding.svg` (not printed in the paper) |
| PCA / PCA+HA | `run_pca_alignment_baselines.py` | `pca_alignment_baselines/`, variants `pca`, `pca_ha` |
| SRM | `run_srm_cnn_baseline.py` | `heo2026_srm_cnn_baseline_all/`, variant `direct` |
| Short-only | `run_multiwindow_srm.py` | `short_only_control/`, variant `matched_short_combined` |
| Medium-only | `run_multiwindow_srm.py` | `multiwindow_srm_all/`, variant `matched_direct_combined` |
| Long-only | `run_multiwindow_srm.py` | `matched_long_control/`, variant `matched_long_combined` |
| Multi-scale (w/o EGR) | `run_multiwindow_srm.py` | `multiscale_fusion/`, variant `multiscale_fusion_combined` |
| TADA (w/ EGR) | `run_encoding_guided_rerank.py` | `encoding_guided_rerank/` |
| Table aggregation and paired tests | `summarize_paper.py` | `reports/paper_tables.md`, `reports/paired_tests.json` |
| Paired tests on new runs | `analyze_statistics.py` | generated `results/statistics.json` |

Entry points are in `scripts/`; reference result paths are relative to
`results/`. Original result directory names are retained. New experiments use
the output directories listed in the README.

## Implementation

| Paper section | Code |
|---|---|
| II-A. Lag-Resolved Encoding and Shared Neural Alignment | `scripts/run_lag_resolved_encoding.py`; SRM in `src/tada/srm_cnn_baseline.py` and `src/tada/multiwindow_srm.py` |
| II-B. Temporal-Aware Multi-Scale Fusion Decoding | `src/tada/models.py`, `src/tada/losses.py`, `src/tada/multiwindow_srm.py` |
| II-C. Encoding-Guided Reciprocal Re-ranking | `scripts/run_encoding_guided_rerank.py` |

* `src/tada/models.py`: residual temporal encoder; `MultiScaleFusionDecoder` is
  the multi-scale temporal fusion decoder and `MultiWindowTemporalEncoder` the softmax-gate control.
* `src/tada/losses.py`: semantic hard-negative mining and ranking loss.
* `src/tada/srm_cnn_baseline.py`: SRM projection, preprocessing, retrieval
  metrics and SRM baseline.
* `src/tada/multiwindow_srm.py`: window-specific projection, alignment-reliability
  descriptors and decoder training.
* `scripts/run_encoding_guided_rerank.py`: ridge encoder and z-scored re-ranking.

## Reference result conventions

* Medium-only uses `multiwindow_srm_sub03/sub-03/summary.json` for
  participant 03 and `multiwindow_srm_all/` for the other seven configurations.
* Some reference summaries omit top-level source means. `summarize_paper.py`
  obtains these from the five per-fold `source_mean` dictionaries.
* Long-only corresponds to `matched_long_combined`; SRM corresponds to
  `direct`.
* `multiwindow_combined` entries in `multiwindow_srm_all/` and
  `multiwindow_srm_sub03/`, and `heldout_significance.json`, are results of the earlier softmax-gate decoder.
  They are retained for comparison and do not enter the current tables.
* `multiscale_fusion/` and the `held_out_base` rows of `encoding_guided_rerank/` come from separate
  deterministic runs with matching metrics.
* EGR significance pairs `held_out_base_mean` and `held_out_egr_mean` from the
  same run.
* Reference JSON files contain configurations and fold metrics. Validation
  histories and machine-specific absolute paths are omitted.
* `configs/manuscript_tables.json` contains the 160 means and sample SDs
  printed in Tables I-III, with shared rows stored once.
