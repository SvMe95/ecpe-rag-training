"""Download the local models: the embedding model and the cross-encoder reranker.

Run once during setup::

    uv run python -m pe_rag.download_models

The files go to ``data/cache/models/<name>/`` (git-ignored). The embedding
model is required for the offline mode. The cross-encoder reranker is optional
and only downloaded with ``--with-reranker``: without it the pipeline uses a
lexical fallback reranker and says so. The course results in
``qa/eval_results.csv`` were measured with the fallback.
"""

from __future__ import annotations

import hashlib
import io
import sys
import tarfile
import urllib.request
from pathlib import Path

from pe_rag.config import MODEL_DIR

HF = "https://huggingface.co/{repo}/resolve/main/{path}"
FILES = {
    "model.onnx": "onnx/model.onnx",
    "tokenizer.json": "tokenizer.json",
    "config.json": "config.json",
}
MODELS = {
    "all-MiniLM-L6-v2": {
        "repo": "sentence-transformers/all-MiniLM-L6-v2",
        # Same model, exported to ONNX and packed by the Chroma project.
        "archive": "https://chroma-onnx-models.s3.amazonaws.com/all-MiniLM-L6-v2/onnx.tar.gz",
        "required": True,
    },
    "ms-marco-MiniLM-L6-v2": {
        "repo": "cross-encoder/ms-marco-MiniLM-L6-v2",
        "archive": "",
        "required": False,
    },
}


def _fetch(url: str, timeout: float = 60.0) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": "pe-rag-setup"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read()


def _from_hub(repo: str, target: Path) -> None:
    for name, path in FILES.items():
        data = _fetch(HF.format(repo=repo, path=path))
        (target / name).write_bytes(data)


def _from_archive(url: str, target: Path) -> None:
    with tarfile.open(fileobj=io.BytesIO(_fetch(url)), mode="r:gz") as archive:
        for member in archive.getmembers():
            name = Path(member.name).name
            # Read only the files we need, by name, instead of extracting paths
            # from the archive (no path traversal possible).
            if name in FILES and member.isfile():
                source = archive.extractfile(member)
                if source is not None:
                    (target / name).write_bytes(source.read())


def download(name: str, force: bool = False) -> bool:
    """Download one model; return True if its files are present afterwards.

    Args:
        name: Key of ``MODELS``.
        force: Download again even if the files exist.
    """
    spec = MODELS[name]
    target = MODEL_DIR / name
    target.mkdir(parents=True, exist_ok=True)
    if not force and all((target / f).exists() for f in FILES):
        print(f"{name}: already present in {target}")
        return True
    for label, action in (
        ("Hugging Face", lambda: _from_hub(spec["repo"], target)),
        ("archive mirror", lambda: _from_archive(spec["archive"], target)),
    ):
        if label == "archive mirror" and not spec["archive"]:
            continue
        try:
            action()
        except OSError as exc:
            print(f"{name}: download from {label} failed ({exc})")
            continue
        if all((target / f).exists() for f in FILES):
            digest = hashlib.sha256((target / "model.onnx").read_bytes()).hexdigest()[:16]
            print(f"{name}: downloaded from {label} (model.onnx sha256 {digest}...)")
            return True
    return False


def main() -> int:
    """Download the required models; add ``--with-reranker`` for the cross-encoder.

    The course results were measured with the lexical fallback reranker, so the
    optional cross-encoder is downloaded only on request.

    Returns:
        A non-zero exit code if a required model is missing.
    """
    wanted = [n for n in MODELS if MODELS[n]["required"] or "--with-reranker" in sys.argv]
    missing = [name for name in wanted if not download(name, "--force" in sys.argv)]
    for name in missing:
        hint = "required for offline mode" if MODELS[name]["required"] else "optional"
        print(f"{name}: not available ({hint})")
    return 1 if any(MODELS[name]["required"] for name in missing) else 0


if __name__ == "__main__":
    sys.exit(main())
