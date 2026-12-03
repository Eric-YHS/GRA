# Graph-Oriented Representation Alignment (GRA)

Official implementation of **Graph-Oriented Representation Alignment for Diffusion-Based Molecular Graph Retrosynthesis** (AAAI 2027, Main Technical Track).

**Authors:** Jiahai Huang, Anjie Qiao, Zhen Wang\*, Defu Lian, Yutong Lu  
(*\*Corresponding author: `wangzh665@mail.sysu.edu.cn`*)

## Overview

Graph-Oriented Representation Alignment (**GRA**) adapts representation alignment from visual diffusion to discrete molecular graph diffusion for template-free single-step retrosynthesis. GRA introduces a graph-aware node--edge projector (`EdgeGIN`) paired with within-molecule target normalization to reconcile structural neighborhood mismatch between frozen pretrained encoders (Uni-RXN) and noisy intermediate generator states, improving exact-match accuracy, candidate diversity, out-of-distribution generalization, zero-shot cross-dataset transfer, and training convergence speed, while enabling lightweight residual-guided candidate ranking without additional sampling.

## Repository Structure

- `src/`: Graph-transformer generator, Markov bridge objective, GRA `EdgeGIN` projector, within-molecule target normalization, data handling, metrics, and PCA preprocessing.
- `configs/`: Configuration files for the baseline, graph-level alignment, direct atom-level alignment, GRA, REG, and USPTO-50k-cluster OOD split.
- `train.py`: Main training entry point.
- `sample_checkpoint.py`: Checkpoint sampling entry point.
- `evaluate_topk.py` & `evaluate_topk_frequency_mt.py`: Top-$k$ accuracy, diversity, and residual-guided reranking evaluation scripts.
- `tools/embeddings/`: Embedding preprocessing and PCA whitening utilities.
- `paper_analysis/`: Scripts for CKA/probe diagnostics, failure analysis, and reranking analysis.
- `CODE_INDEX.md`: Mapping from paper components to source files.
- `DATA.md`: Dataset preparation and external teacher setup instructions.

## Environment

Use Python 3.10 with a hardware-compatible PyTorch build (pinned PyTorch 1.13.0 in requirements), then install dependencies:

```bash
python -m pip install -r requirements.txt
```

Forward-consistency evaluation and teacher embedding extraction additionally require Molecular Transformer and Uni-RXN in their respective environments (see `DATA.md` and `THIRD_PARTY_NOTICES.md`).

## Quick Start

After preparing datasets and pretrained teacher representations (see `DATA.md`), run training, sampling, and evaluation:

```bash
# Train GRA on USPTO-50k
python train.py --config configs/retrobridge_ours_edgegin.yaml --model RetroBridge --disable_wandb

# Sample candidate reactant graphs from a trained checkpoint
python sample_checkpoint.py --config configs/retrobridge_ours_edgegin.yaml --checkpoint CHECKPOINT_PATH --output_dir OUTPUT_DIR

# Evaluate exact-match Top-k accuracy and diversity
python evaluate_topk.py --help
```

## Citation

If you find this repository helpful, please cite our AAAI 2027 paper:

```bibtex
@inproceedings{huang2027gra,
  title     = {Graph-Oriented Representation Alignment for Diffusion-Based Molecular Graph Retrosynthesis},
  author    = {Huang, Jiahai and Qiao, Anjie and Wang, Zhen and Lian, Defu and Lu, Yutong},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

## License

See `LICENSE.txt` and `THIRD_PARTY_NOTICES.md` for license details.
