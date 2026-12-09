# Troubleshooting

| symptom | cause and fix |
|---|---|
| `... resolves to revision ..., pinned d673b88...` | the BiomedBERT tokenizer in the Hugging Face cache is not the pinned one: run `python scripts/download_vlms.py`, and keep `HF_HUB_OFFLINE=1` (the default of `reform`) |
| `sha256 ... differs from the pinned ...` | a model or data file changed or is incomplete: delete it from the cache and download again |
| `FileNotFoundError: <dataset>/<split>: N files missing` | `REFORM_DATA_ROOT` does not point at the unpacked data |
| `cache size mismatch for ...` | the patch cache was built from other images; rebuild it with `reform cache` |
| prediction is slow, GPU idle | prediction is CPU-bound; give it ≥ 12 cores and set `OMP_NUM_THREADS` to about 4 per process when running several in parallel |
| `checkpoint mismatch: missing=... unexpected=...` | the fusion depth or an override does not match the checkpoint (`n_fuse` from `configs/members.yaml`, same `--override` as in training) |
| `KeyError: 'last'` when predicting with `--head last` | a policy for that checkpoint is needed: `reform learn-policy --heads best last` |
| small differences from the paper at level 2 or 3 | expected; see "Known sources of variation" in `reproducibility.md` |
