# Paper-to-Code Index

## Core Method

- `src/models/transformer_model.py`: `AlignmentMLP` and the graph-aware
  `EdgeGINProjector` used by direct atom alignment and GRA.
- `src/frameworks/markov_bridge.py`: teacher-target loading, graph- and
  atom-level alignment losses, EdgeGIN projection, and semantic-token handling.
- `src/alignment/pca_utils.py`: train-split PCA fitting, transformation, cache
  creation, and normalization for pretrained representations.
- `src/data/retrobridge_dataset.py`: reaction graph construction, atom-order
  bookkeeping, dummy-node padding, and split loading.
- `train.py`: construction of the model, data module, optimizer, callbacks, and
  training loop.

## Main Configurations

- Baselines: `configs/retrobridge_base*.yaml`.
- Graph-level alignment: `configs/retrobridge_aligny_*.yaml`.
- Direct atom-level alignment: `configs/retrobridge_alignx_unirxn_node.yaml`.
- Graph-aware representation alignment: `configs/retrobridge_ours_edgegin*.yaml`.
- Semantic-token entanglement: `configs/retrobridge_reg_*.yaml`.

The selected GRA configuration specifies Layer 4, two EdgeGIN layers, a
256-dimensional target, teacher instance normalization, and alignment weight
0.5. The baseline and GRA configs also record seed 42, batch size 128, five
generator layers, eight attention heads, learning rate 2e-4, and 1,000 epochs.

## Sampling and Evaluation

- `sample_checkpoint.py`: repeated discrete-diffusion sampling from a checkpoint.
- `evaluate_topk.py`: top-k exact-match evaluation.
- `compute_diversity.py`: candidate diversity.
- `compute_topk_by_rc.py`: results grouped by reaction-center complexity.
- `evaluate_topk_frequency_mt.py`: frequency ranking with forward-consistency
  fields when locally available.
- `eval_csv_helpers.py`: shared sampled-CSV aggregation.
- `generate_trajectories.py`, `convert_trajectories_to_csv.py`, and
  `analyze_trajectories*.py`: trajectory generation and diagnostics.

## Teacher Preprocessing

- `export_samples_for_unirxn.py`: exports reactions for teacher encoding.
- `extract_layer4_nodes_repa.py`: extracts atom-level teacher features.
- `apply_pca_to_sample_nodes.py`: applies the fitted node PCA transform.
- `tools/embeddings/*.py`: graph-token dimensionality and pooling utilities.

## Technical Supplement Analyses

- `paper_analysis/exp1_*.py`: representation probes and CKA-style analysis.
- `paper_analysis/exp2_failure_analysis.py`: success/failure and candidate
  recovery partitions.
- `paper_analysis/exp3_rerank_sensitivity.py`: fixed and adaptive similarity
  reranking sweeps.
- `paper_analysis/exp4_*.py`: exploratory open-search and route-replay analyses.

The separate SynBridge backbone, pretrained encoder implementations, and their
weights are not redistributed in this archive. The shared alignment logic and
the analysis interfaces used around those artifacts are included.

