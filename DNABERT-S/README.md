# Place pretrained DNABERT-S files in this directory

This directory is `ProBio-FusePU/DNABERT-S/` at the **repository root**.

Upload the **complete** DNABERT-S model files here yourself, including
`config.json`, the tokenizer files, model weight files (e.g. `pytorch_model.bin`
or `model.safetensors` / shards), and any required custom Python model files.
Avoid adding an extra nested `DNABERT-S` directory: `config.json` should be
at `ProBio-FusePU/DNABERT-S/config.json`.

Source: https://huggingface.co/zhihan1996/DNABERT-S

**Alternatively**, run `python download_model.py` from the repository root.
The training code itself is offline-only and never silently downloads weights.

Weight files are intentionally excluded from Git by `.gitignore`.
