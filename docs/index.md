# REFORM documentation

Start with the [repository overview](../README.md) for the method and benchmark results.
For a local research walkthrough, follow the [project-site preview instructions](project-site.md).

| Goal | Start here |
| --- | --- |
| Check the headline numbers without downloading models or images | [Reproducibility](reproducibility.md) |
| Rebuild masks and scores from the released maps | [Artifacts](artifacts.md) and [reproducibility](reproducibility.md#evaluate-from-fused-maps) |
| Run a released plug-in or train one | [Installation](installation.md), [command reference](usage.md), and [training](training.md) |
| Evaluate what the results support | [Benchmark data](data.md), [results](results.md), and [statistics](evaluation-and-statistics.md) |

| page | content |
|---|---|
| [installation.md](installation.md) | environment, GPU/CPU installation, Docker |
| [data.md](data.md) | the benchmark, download, folder layout, splits, duplicates |
| [models.md](models.md) | the four frozen VLMs, pinning, licences, what is read from them |
| [method.md](method.md) | the method step by step, with every equation of the paper mapped to code |
| [training.md](training.md) | training a plug-in: data sampling, augmentation, text augmentation, losses, checkpoints |
| [segmentator.md](segmentator.md) | patches, patch cache, fusion, patch-policy learning, prediction |
| [decision-and-ensemble.md](decision-and-ensemble.md) | ensemble, decision layer and its choices on validation data |
| [evaluation-and-statistics.md](evaluation-and-statistics.md) | metric, evaluation outputs, bootstrap, paired non-inferiority, Holm |
| [results.md](results.md) | all results of the paper and where each number comes from |
| [ablations.md](ablations.md) | every row of the ablation table: definition, provenance, how to re-run |
| [configuration.md](configuration.md) | every configuration key |
| [usage.md](usage.md) | command-line reference with inputs and outputs of each step |
| [artifacts.md](artifacts.md) | released plug-ins and maps, file layout, checksums |
| [reproducibility.md](reproducibility.md) | reproduction levels, verification performed, tolerances, known sources of variation, compute |
| [troubleshooting.md](troubleshooting.md) | common problems |
| [maintenance.md](maintenance.md) | for maintainers: releases, dependency updates, re-verification |
