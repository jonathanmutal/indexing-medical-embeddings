#!/usr/bin/env python3
from __future__ import annotations
import random
from pathlib import Path
from collections import defaultdict
import typer

app = typer.Typer(add_completion=False)


def read_data(path: Path, delimiter: str):
    groups = defaultdict(list)

    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            canonical, variant = line.split(delimiter, 1)
            groups[canonical.strip()].append(variant.strip())

    return groups


def write_split(path: Path, data, delimiter: str):
    with path.open("w", encoding="utf-8") as f:
        for canonical, variants in data.items():
            for v in variants:
                f.write(f"{canonical}{delimiter}{v}\n")


@app.command()
def split(
    input_file: Path = typer.Option(..., exists=True),
    out_dir: Path = typer.Option(Path("data_splits")),
    train_ratio: float = 0.9,
    dev_ratio: float = 0.05,
    test_ratio: float = 0.05,
    seed: int = 42,
    delimiter: str = ";",
):
    """
    Split canonical dataset while preserving variants per intent.
    Each canonical contributes variants to all splits.
    """

    random.seed(seed)
    out_dir.mkdir(parents=True, exist_ok=True)

    groups = read_data(input_file, delimiter)

    train, dev, test = defaultdict(list), defaultdict(list), defaultdict(list)

    for canonical, variants in groups.items():
        random.shuffle(variants)

        n = len(variants)
        n_train = int(n * train_ratio)
        n_dev = int(n * dev_ratio)

        train[canonical] = variants[:n_train]
        dev[canonical] = variants[n_train:n_train + n_dev]
        test[canonical] = variants[n_train + n_dev:]

    write_split(out_dir / "train.tsv", train, delimiter)
    write_split(out_dir / "dev.tsv", dev, delimiter)
    write_split(out_dir / "test.tsv", test, delimiter)

    # stats
    def count(d): return sum(len(v) for v in d.values())

    typer.echo(f"Canonicals: {len(groups)}")
    typer.echo(f"Train: {count(train)} examples")
    typer.echo(f"Dev:   {count(dev)} examples")
    typer.echo(f"Test:  {count(test)} examples")
    typer.echo(f"Saved to {out_dir}")


if __name__ == "__main__":
    app()

