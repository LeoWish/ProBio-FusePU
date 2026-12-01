"""OPTIONAL: explicitly download official model weights into root DNABERT-S/.

The training pipeline never downloads checkpoints automatically.
"""
from configuration import CHECKPOINT, HF_MODEL_ID, make_directories


def main():
    from huggingface_hub import snapshot_download
    make_directories()
    print(f"Downloading {HF_MODEL_ID} into {CHECKPOINT}")
    snapshot_download(repo_id=HF_MODEL_ID, local_dir=str(CHECKPOINT))
    print("Done. The training pipeline will load files locally.")


if __name__ == "__main__":
    main()
