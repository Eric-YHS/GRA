# Data and Large Artifacts

No dataset rows, pretrained representations, checkpoints, or generated samples
are included in this compact archive. They exceed the upload budget and/or have
separate redistribution terms. Automatic downloads are disabled in the
packaged dataset class so that the supplement does not link to an external code
or data repository.

## Expected Local Layout

The training configs expect prepared data below:

```text
data/
  uspto50k/
    raw/
      uspto50k_train.csv
      uspto50k_val.csv
      uspto50k_test.csv
    processed_retrobridge_extra_nodes/  # generated on first use
    info_retrobridge_extra_nodes/       # generated on first use
  uspto50k_cluster/
    raw/
      uspto50k_train.csv
      uspto50k_val.csv
      uspto50k_test.csv
```

Configurations with `extra_nodes: False` use the generated directories
`processed_retrobridge/` and `info_retrobridge/` instead.

The standard split used in the paper has 40,008 training, 5,001 validation,
and 5,007 test reactions. The cluster split has 40,012 training, 5,002
validation, and 5,002 test reactions.

Teacher-dependent settings additionally expect local tensors below the
`embeddings_dir` specified by each YAML file. Graph-level targets are PCA
whitened to 64 dimensions; Uni-RXN atom-level targets are PCA whitened to 256
dimensions. PCA transforms are fit on the corresponding training split with
PCA seed 0. Continuous REG configurations use the
`react_cls_embedding_pattern` recorded in their YAML files.

Checkpoints are passed explicitly to `sample_checkpoint.py`. None are bundled
because an individual checkpoint is larger than the submission limit.
