#!/usr/bin/env python3
"""
faiss_index.py

Build and query a FAISS index over canonical French prompts for fast retrieval.

Typical workflow:
  1) Build index (offline):
     python faiss_index.py build --model runs/e5_ir --canonicals-file data/canonicals_1006.txt --out-dir runs/index_e5

  2) Query (online / debug):
     python faiss_index.py query --model runs/e5_ir --index runs/index_e5/faiss.index --meta runs/index_e5/meta.json --text "quelle langue vous parlez" --topk 10

Canonical file formats supported:
  - TXT: one canonical per line
  - JSONL: each line is {"id": "...", "text": "..."} (or keys configurable)

Outputs:
  - faiss.index   (FAISS index)
  - meta.json     (id/text mapping + embedding/model metadata)

Notes:
  - Uses cosine similarity via normalized embeddings + IndexFlatIP.
  - Keep canonical IDs stable to ensure reproducible downstream behavior.
"""

from __future__ import annotations

import json
import hashlib
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Optional, Literal

import numpy as np
import typer

try:
    import faiss  # type: ignore
except ImportError as e:
    raise SystemExit(
        "faiss is not installed. Install one of:\n"
        "  uv pip install faiss-cpu\n"
        "  uv pip install faiss-gpu\n"
    ) from e

from sentence_transformers import SentenceTransformer


app = typer.Typer(add_completion=False, no_args_is_help=True)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def l2_normalize(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    # x: [n, d]
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.clip(norms, eps, None)


def detect_format(path: Path) -> Literal["txt", "jsonl"]:
    suffix = path.suffix.lower()
    if suffix in {".jsonl", ".json"}:
        return "jsonl"
    return "txt"


def read_canonicals(
    canonicals_file: Path,
    *,
    file_format: Optional[Literal["txt", "jsonl"]] = None,
    jsonl_id_key: str = "id",
    jsonl_text_key: str = "text",
    delimiter: str = "\t",
) -> list[dict[str, str]]:
    """
    Returns list of {"id": str, "text": str} items.
    """
    fmt = file_format or detect_format(canonicals_file)
    items: list[dict[str, str]] = []

    if fmt == "txt":
        # One per line. Optionally allow "id<TAB>text"
        with canonicals_file.open("r", encoding="utf-8") as f:
            for i, line in enumerate(f, start=1):
                s = line.strip()
                if not s:
                    continue
                if delimiter in s:
                    cid, text = s.split(delimiter, 1)
                    cid, text = cid.strip(), text.strip()
                    if not cid or not text:
                        continue
                    items.append({"id": cid, "text": text})
                else:
                    # assign stable ids by order (still stable if file order stable)
                    items.append({"id": f"c{i-1}", "text": s})

    elif fmt == "jsonl":
        with canonicals_file.open("r", encoding="utf-8") as f:
            for ln, line in enumerate(f, start=1):
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                if jsonl_id_key not in obj or jsonl_text_key not in obj:
                    raise ValueError(
                        f"JSONL line {ln} missing keys {jsonl_id_key!r}/{jsonl_text_key!r}: {obj}"
                    )
                cid = str(obj[jsonl_id_key]).strip()
                text = str(obj[jsonl_text_key]).strip()
                if cid and text:
                    items.append({"id": cid, "text": text})
    else:
        raise ValueError(f"Unsupported format: {fmt}")

    # Validate uniqueness
    seen = set()
    for it in items:
        if it["id"] in seen:
            raise ValueError(f"Duplicate canonical id: {it['id']}")
        seen.add(it["id"])

    if not items:
        raise ValueError(f"No canonicals loaded from {canonicals_file}")

    return items


@dataclass
class IndexMeta:
    index_type: str
    dim: int
    normalized: bool
    metric: str
    model_name_or_path: str
    canonicals_file: str
    canonicals_sha256: str
    num_canonicals: int
    ids: list[str]
    texts: list[str]


def save_meta(meta: IndexMeta, path: Path) -> None:
    path.write_text(json.dumps(asdict(meta), ensure_ascii=False, indent=2), encoding="utf-8")


def load_meta(path: Path) -> IndexMeta:
    obj = json.loads(path.read_text(encoding="utf-8"))
    return IndexMeta(**obj)


@app.command()
def build(
    model: str = typer.Option(..., "--model", help="SentenceTransformer path or HF model name."),
    canonicals_file: Path = typer.Option(..., "--canonicals-file", exists=True, file_okay=True),
    out_dir: Path = typer.Option(..., "--out-dir", help="Output directory for faiss.index and meta.json."),
    file_format: Optional[str] = typer.Option(None, "--format", help="txt or jsonl (auto if omitted)."),
    jsonl_id_key: str = typer.Option("id", "--jsonl-id-key"),
    jsonl_text_key: str = typer.Option("text", "--jsonl-text-key"),
    txt_delimiter: str = typer.Option("\t", "--txt-delimiter", help="If canonicals.txt uses id<TAB>text."),
    batch_size: int = typer.Option(256, "--batch-size"),
    normalize: bool = typer.Option(True, "--normalize/--no-normalize", help="Normalize embeddings for cosine/IP."),
    use_fp16: bool = typer.Option(False, "--fp16/--no-fp16", help="Use fp16 encoding if supported."),
    index_type: str = typer.Option("flatip", "--index-type", help="Currently only flatip supported."),
) -> None:
    """
    Build FAISS index from canonicals.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    index_path = out_dir / "faiss.index"
    meta_path = out_dir / "meta.json"

    fmt = None
    if file_format is not None:
        ff = file_format.lower()
        if ff not in {"txt", "jsonl"}:
            raise typer.BadParameter("--format must be txt or jsonl")
        fmt = ff  # type: ignore

    canonicals = read_canonicals(
        canonicals_file,
        file_format=fmt,  # type: ignore[arg-type]
        jsonl_id_key=jsonl_id_key,
        jsonl_text_key=jsonl_text_key,
        delimiter=txt_delimiter,
    )
    ids = [c["id"] for c in canonicals]
    texts = [c["text"] for c in canonicals]

    typer.echo(f"Loading model: {model}")
    st = SentenceTransformer(model)

    typer.echo(f"Encoding {len(texts):,} canonicals (batch_size={batch_size}, fp16={use_fp16})...")
    emb = st.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=False,
        # SentenceTransformer supports precision argument in newer versions; keep compatible:
        # precision="float16" if use_fp16 else "float32",
    )

    # Ensure float32 for FAISS (most robust)
    if emb.dtype != np.float32:
        emb = emb.astype(np.float32, copy=False)

    if normalize:
        emb = l2_normalize(emb)

    dim = emb.shape[1]
    typer.echo(f"Embedding matrix: shape={emb.shape}, dim={dim}, normalized={normalize}")

    if index_type.lower() != "flatip":
        raise typer.BadParameter("Only --index-type flatip is supported in this script.")

    index = faiss.IndexFlatIP(dim)
    index.add(emb)

    faiss.write_index(index, str(index_path))
    typer.echo(f"Wrote FAISS index to: {index_path}")

    meta = IndexMeta(
        index_type="IndexFlatIP",
        dim=dim,
        normalized=normalize,
        metric="cosine" if normalize else "inner_product",
        model_name_or_path=model,
        canonicals_file=str(canonicals_file),
        canonicals_sha256=sha256_file(canonicals_file),
        num_canonicals=len(texts),
        ids=ids,
        texts=texts,
    )
    save_meta(meta, meta_path)
    typer.echo(f"Wrote meta to: {meta_path}")


@app.command()
def query(
    model: str = typer.Option(..., "--model", help="SentenceTransformer path or HF model name."),
    index: Path = typer.Option(..., "--index", exists=True, file_okay=True),
    meta: Path = typer.Option(..., "--meta", exists=True, file_okay=True),
    text: str = typer.Option(..., "--text", help="Query text (French transcription)."),
    topk: int = typer.Option(10, "--topk"),
    batch_size: int = typer.Option(64, "--batch-size"),
) -> None:
    """
    Query an existing FAISS index and print top-k canonicals.
    """
    m = load_meta(meta)
    idx = faiss.read_index(str(index))

    typer.echo(f"Loaded index: {index} (dim={m.dim}, normalized={m.normalized}, metric={m.metric})")
    st = SentenceTransformer(model)

    q = st.encode(
        [text],
        batch_size=batch_size,
        show_progress_bar=False,
        convert_to_numpy=True,
        normalize_embeddings=False,
    ).astype(np.float32, copy=False)

    if m.normalized:
        q = l2_normalize(q)

    scores, ids = idx.search(q, topk)
    scores = scores[0].tolist()
    ids = ids[0].tolist()

    typer.echo(f"\nQuery: {text}\n")
    for rank, (i, s) in enumerate(zip(ids, scores), start=1):
        if i < 0 or i >= len(m.ids):
            continue
        typer.echo(f"{rank:>2}. score={s:.4f}  id={m.ids[i]}  text={m.texts[i]}")


@app.command()
def info(
    index: Path = typer.Option(..., "--index", exists=True, file_okay=True),
    meta: Path = typer.Option(..., "--meta", exists=True, file_okay=True),
) -> None:
    """
    Show basic info about an index.
    """
    m = load_meta(meta)
    idx = faiss.read_index(str(index))
    typer.echo(json.dumps(asdict(m), ensure_ascii=False, indent=2))
    typer.echo(f"\nFAISS ntotal: {idx.ntotal}")


if __name__ == "__main__":
    app()

