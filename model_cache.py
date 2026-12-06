import os
import sys
from pathlib import Path


_REQUIRED_FILE_GROUPS = (
    (("model.safetensors", "pytorch_model.bin"), "model.safetensors or pytorch_model.bin"),
    (("config.json",), "config.json"),
    (("modules.json",), "modules.json"),
    (("sentence_bert_config.json",), "sentence_bert_config.json"),
    (
        (
            "tokenizer.json",
            "sentencepiece.bpe.model",
            "spiece.model",
            "sentencepiece.model",
            "tokenizer.model",
        ),
        "tokenizer.json or sentencepiece model",
    ),
    (("1_Pooling/config.json",), "1_Pooling/config.json"),
)


def _cache_base():
    try:
        from huggingface_hub.constants import HF_HUB_CACHE

        return Path(HF_HUB_CACHE)
    except (ImportError, OSError, ValueError):
        return Path(
            os.environ.get(
                "HF_HUB_CACHE",
                str(
                    Path(
                        os.environ.get(
                            "HF_HOME",
                            Path.home() / ".cache" / "huggingface",
                        )
                    )
                    / "hub"
                ),
            )
        )


def _missing_files_in_snapshot(snapshot):
    return [
        label
        for filenames, label in _REQUIRED_FILE_GROUPS
        if not any((snapshot / filename).is_file() for filename in filenames)
    ]


def missing_model_files(model_name):
    snapshots = _cache_base() / f"models--{model_name.replace('/', '--')}" / "snapshots"
    if not snapshots.is_dir():
        return [label for _, label in _REQUIRED_FILE_GROUPS]

    snapshot_missing = [
        _missing_files_in_snapshot(snapshot)
        for snapshot in snapshots.iterdir()
        if snapshot.is_dir()
    ]
    if not snapshot_missing:
        return [label for _, label in _REQUIRED_FILE_GROUPS]
    if any(not missing for missing in snapshot_missing):
        return []
    return min(snapshot_missing, key=len)


def main():
    model_name = sys.argv[1]
    missing = missing_model_files(model_name)
    if missing:
        print(f"Model cache is incomplete for {model_name}. Missing files:")
        for name in missing:
            print(f"  - {name}")
        print("Download with:\n  bash scripts/download_model.sh")
        return 1
    print(f"Model cache is complete for {model_name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
