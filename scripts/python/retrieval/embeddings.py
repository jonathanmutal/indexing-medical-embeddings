#!/usr/bin/env python3
"""
Train a bi-encoder (SentenceTransformer) for canonical mapping from (variant;canonical) pairs.

Input format (one per line):
canonical;variant

Example:
bonjour;bonjour madame
quelles langues parlez-vous ?;quelle langue vous parlez
"""
from __future__ import annotations

import json
import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Optional
from collections import OrderedDict, defaultdict

import typer
import torch
from torch.utils.data import DataLoader
from sentence_transformers import SentenceTransformer, InputExample, losses, evaluation, util


app = typer.Typer(add_completion=False, no_args_is_help=True)


@dataclass
class TrainConfig:
    train_file: Path
    output_dir: Path
    base_model: str = "intfloat/multilingual-e5-base"
    eval_file: Optional[Path] = None
    canonicals_file: Optional[Path] = None  # <-- NEW: inventory of all canonicals (1006)

    epochs: int = 3
    batch_size: int = 32
    grad_accum: int = 1  # exposed for logging; ST fit doesn't natively use it

    lr: float = 2e-5
    warmup_ratio: float = 0.1
    max_len: int = 128
    seed: int = 42

    fp16: bool = False
    bf16: bool = False

    save_every: int = 0  # steps; 0 disables
    num_workers: int = 0
    delimiter: str = ";"


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def read_pairs(path: Path, delimiter: str = ";") -> list[InputExample]:
    examples: list[InputExample] = []
    with path.open("r", encoding="utf-8") as f:
        for ln, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            parts = line.split(delimiter)
            if len(parts) < 2:
                raise ValueError(f"Bad line {ln} in {path}: expected 'canonical{delimiter}variant' got: {line!r}")
            canonical = parts[0].strip()
            variant = delimiter.join(parts[1:]).strip()  # keep delimiter inside text if any
            if not canonical or not variant:
                continue
            examples.append(InputExample(texts=[variant, canonical]))
    return examples


def read_canonicals(path: Path) -> list[str]:
    canonicals: list[str] = []
    with path.open("r", encoding="utf-8") as f:
        for ln, line in enumerate(f, start=1):
            c = line.strip()
            if not c:
                continue
            canonicals.append(c)
    # dedupe while preserving order
    return list(OrderedDict.fromkeys(canonicals).keys())


def make_ir_evaluator(
    dev_examples: list[InputExample],
    canonicals: list[str],
    name: str = "dev",
    recall_k: list[int] = [1, 5, 10],
    mrr_k: list[int] = [10],
    ndcg_k: list[int] = [10],
) -> evaluation.InformationRetrievalEvaluator:
    """
    IR evaluation for canonical mapping:
      queries = variants
      corpus  = all canonicals (inventory)
      relevant_docs[qid] = {canonical_id}
    """
    corpus = {f"c{i}": c for i, c in enumerate(canonicals)}
    canon2id = {c: f"c{i}" for i, c in enumerate(canonicals)}

    queries = {}
    relevant_docs = defaultdict(set)

    for qi, ex in enumerate(dev_examples):
        variant, canonical = ex.texts[0], ex.texts[1]
        qid = f"q{qi}"
        queries[qid] = variant

        if canonical not in canon2id:
            raise ValueError(
                f"Dev canonical not found in canonicals inventory: {canonical!r}\n"
                f"Fix: pass --canonicals-file with your full canonical list (e.g., 1006 lines)."
            )
        relevant_docs[qid].add(canon2id[canonical])

    return evaluation.InformationRetrievalEvaluator(
        queries=queries,
        corpus=corpus,
        relevant_docs=relevant_docs,
        name=name,
        score_functions={"cos_sim": util.cos_sim},
        mrr_at_k=mrr_k,
        ndcg_at_k=ndcg_k,
        accuracy_at_k=recall_k,           # SBERT calls it accuracy@k; for single relevant doc it's recall@k
        precision_recall_at_k=recall_k,
        batch_size=16,
    )


@app.command()
def train(
    train_file: Path = typer.Option(..., "--train-file", exists=True, file_okay=True, dir_okay=False),
    output_dir: Path = typer.Option(..., "--output-dir"),
    base_model: str = typer.Option("intfloat/multilingual-e5-base", "--base-model"),
    eval_file: Optional[Path] = typer.Option(None, "--eval-file", exists=True, file_okay=True, dir_okay=False),
    canonicals_file: Optional[Path] = typer.Option(
        None,
        "--canonicals-file",
        exists=True,
        file_okay=True,
        dir_okay=False,
        help="One canonical per line (full inventory, e.g., 1006). Required for IR evaluator.",
    ),

    epochs: int = typer.Option(3, "--epochs"),
    batch_size: int = typer.Option(32, "--batch-size"),
    grad_accum: int = typer.Option(1, "--grad-accum", help="Logged only (SentenceTransformer.fit doesn't apply GA directly)."),

    lr: float = typer.Option(2e-5, "--lr"),
    warmup_ratio: float = typer.Option(0.01, "--warmup-ratio"),
    max_len: int = typer.Option(128, "--max-len"),

    fp16: bool = typer.Option(False, "--fp16", help="Use AMP mixed precision."),
    bf16: bool = typer.Option(False, "--bf16", help="Use AMP mixed precision (bf16 if supported)."),

    seed: int = typer.Option(42, "--seed"),
    save_every: int = typer.Option(500, "--save-every", help="Save checkpoint/eval every N steps; 0 disables."),
    num_workers: int = typer.Option(0, "--num-workers"),
    delimiter: str = typer.Option(";", "--delimiter"),
) -> None:
    """
    Train a SentenceTransformer bi-encoder for canonicalization.

    Data format: canonical;variant (one per line).
    """
    if fp16 and bf16:
        raise typer.BadParameter("Choose only one: --fp16 or --bf16")

    cfg = TrainConfig(
        train_file=train_file,
        output_dir=output_dir,
        base_model=base_model,
        eval_file=eval_file,
        canonicals_file=canonicals_file,
        epochs=epochs,
        batch_size=batch_size,
        grad_accum=grad_accum,
        lr=lr,
        warmup_ratio=warmup_ratio,
        max_len=max_len,
        seed=seed,
        fp16=fp16,
        bf16=bf16,
        save_every=save_every,
        num_workers=num_workers,
        delimiter=delimiter
    )

    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    (cfg.output_dir / "config.json").write_text(json.dumps(cfg.__dict__, indent=2, default=str), encoding="utf-8")

    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("TRANSFORMERS_NO_ADVISORY_WARNINGS", "1")

    typer.echo(f"Config written to: {cfg.output_dir / 'config.json'}")
    typer.echo(f"Loading base model: {cfg.base_model}")

    set_seed(cfg.seed)

    model = SentenceTransformer(cfg.base_model)
    model.max_seq_length = cfg.max_len

    typer.echo(f"Reading train pairs from: {cfg.train_file}")
    train_examples = read_pairs(cfg.train_file, delimiter=cfg.delimiter)
    typer.echo(f"Train examples: {len(train_examples):,}")

    train_loader = DataLoader(
        train_examples,
        shuffle=True,
        batch_size=cfg.batch_size,
        drop_last=False,
        num_workers=cfg.num_workers,
        pin_memory=False,
    )

    train_loss = losses.MultipleNegativesRankingLoss(model)

    evaluator = None
    if cfg.eval_file is not None:
        typer.echo(f"Reading eval pairs from: {cfg.eval_file}")
        dev_examples = read_pairs(cfg.eval_file, delimiter=cfg.delimiter)
        typer.echo(f"Eval examples:  {len(dev_examples):,}")

        if cfg.canonicals_file is None:
            raise typer.BadParameter(
                "You set --eval-file but not --canonicals-file. "
                "IR evaluation needs the full canonical inventory (e.g., 1006 canonicals)."
            )

        canonicals = read_canonicals(cfg.canonicals_file)
        typer.echo(f"Canonicals in inventory: {len(canonicals):,}")
        evaluator = make_ir_evaluator(dev_examples, canonicals, name="dev")

    warmup_steps = int(len(train_loader) * cfg.epochs * cfg.warmup_ratio)
    typer.echo(f"Warmup steps: {warmup_steps:,}")
    typer.echo(f"Batch size:   {cfg.batch_size}")
    typer.echo(f"Grad accum:   {cfg.grad_accum}  (note: logged; not applied by SentenceTransformer.fit)")
    typer.echo(f"Max length:   {cfg.max_len}")
    typer.echo(f"AMP:          {'bf16' if cfg.bf16 else ('fp16' if cfg.fp16 else 'off')}")
    typer.echo(f"{cfg}")

    use_amp = cfg.fp16 or cfg.bf16

    print("Starting fit...", flush=True)
    model.fit(
        train_objectives=[(train_loader, train_loss)],
        epochs=cfg.epochs,
        warmup_steps=warmup_steps,
        evaluator=evaluator,
        optimizer_params={"lr": cfg.lr},
        output_path=str(cfg.output_dir),
        use_amp=use_amp,
        evaluation_steps=cfg.save_every if cfg.save_every > 0 else None,
        checkpoint_path=str(cfg.output_dir) if cfg.save_every > 0 else None,
        checkpoint_save_steps=cfg.save_every if cfg.save_every > 0 else None,
        show_progress_bar=True,
    )

    print("Finished fit.", flush=True)
    typer.echo(f"Done. Model saved to: {cfg.output_dir}")


if __name__ == "__main__":
    app()

