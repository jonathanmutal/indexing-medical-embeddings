# BabelDr Indexing Training

This repository trains a `SentenceTransformer` embedding model for canonical sentence retrieval, and then builds a FAISS index for fast deployment-time lookup.

The workflow has two main steps:

1. **Train embeddings** from pairs of `canonical;variant` sentences.
2. **Deploy retrieval** by building and querying a FAISS index over the canonical sentences.

---

## Repository structure

```text
.
├── requirements.txt
├── scripts/
│   ├── bash/
│   │   └── data/
│   │       └── split_data.sh
│   ├── python/
│   │   ├── data/
│   │   │   └── split_canonicals.py
│   │   ├── retrieval/
│   │   │   └── embeddings.py
│   │   └── deploy/
│   │       └── faiss_index.py
│   └── slurm/
│       └── retrieval/
│           └── embeddings.slurm
```

---

## Installation

The project is designed to be run with `uv`.

```bash
# Clone the repository
cd babeldr-indexing-training

# Create and synchronize the environment
uv venv .env
source .env/bin/activate
uv pip install -r requirements.txt
```

If you do not use `uv`, you can install the requirements with `pip`:

```bash
python -m venv .env
source .env/bin/activate
pip install -r requirements.txt
```

> Note: `requirements.txt` contains CUDA-enabled PyTorch packages. If you run on CPU or on a machine with a different CUDA version, you may need to adapt the PyTorch installation.

---

## Data format

The training file must contain one pair per line:

```text
canonical;variant
```

Example:

```text
bonjour;bonjour madame
quelles langues parlez-vous ?;quelle langue vous parlez
avez-vous de la fièvre ?;est-ce que vous avez de la température ?
```

The first column is the **canonical sentence**.
The second column is a **variant**, for example a paraphrase, ASR output, user query, or noisy form.

The default delimiter is `;`. You can change it with `--delimiter`.

---

## Step 1 — Split the data

Given a full file such as:

```text
data/canonicals_variants.tsv
```

run:

```bash
uv run ./scripts/python/data/split_canonicals.py \
  --input-file data/canonicals_variants.tsv \
  --out-dir data/splits \
  --train-ratio 0.9 \
  --dev-ratio 0.05 \
  --test-ratio 0.05 \
  --delimiter ";"
```

This creates:

```text
data/splits/train.tsv
data/splits/dev.tsv
data/splits/test.tsv
```

You can also use the shell wrapper:

```bash
bash scripts/bash/data/split_data.sh data/canonicals_variants.tsv data/splits
```

---

## Canonical inventory file

For evaluation and FAISS deployment, prepare a file containing the full list of canonical sentences.

Example:

```text
data/canonicals.txt
```

Format:

```text
bonjour
quelles langues parlez-vous ?
avez-vous de la fièvre ?
```

This file should contain **one canonical sentence per line**.

---

## Step 2 — Train the embedding model

The main training script is:

```text
scripts/python/retrieval/embeddings.py
```

It fine-tunes a SentenceTransformer bi-encoder using `MultipleNegativesRankingLoss`.

Basic command:

```bash
uv run ./scripts/python/retrieval/embeddings.py train \
  --train-file data/splits/train.tsv \
  --eval-file data/splits/dev.tsv \
  --canonicals-file data/canonicals.txt \
  --base-model intfloat/multilingual-e5-base \
  --output-dir runs/emb_retriever \
  --epochs 3 \
  --batch-size 32 \
  --lr 2e-5 \
  --max-len 128 \
  --seed 42 \
  --delimiter ";"
```

With mixed precision on GPU:

```bash
uv run ./scripts/python/retrieval/embeddings.py train \
  --train-file data/splits/train.tsv \
  --eval-file data/splits/dev.tsv \
  --canonicals-file data/canonicals.txt \
  --base-model intfloat/multilingual-e5-base \
  --output-dir runs/emb_retriever \
  --epochs 3 \
  --batch-size 64 \
  --lr 2e-5 \
  --max-len 128 \
  --fp16
```

The trained model is saved in:

```text
runs/emb_retriever/
```

The folder can then be used as the `--model` argument when building or querying a FAISS index.

---

## Training arguments

| Argument | Description | Default |
|---|---|---|
| `--train-file` | Training pairs in `canonical;variant` format | required |
| `--eval-file` | Development pairs for retrieval evaluation | optional |
| `--canonicals-file` | Full canonical inventory, required when using `--eval-file` | optional |
| `--base-model` | Base SentenceTransformer model | `intfloat/multilingual-e5-base` |
| `--output-dir` | Directory where the trained model is saved | required |
| `--epochs` | Number of training epochs | `3` |
| `--batch-size` | Batch size | `32` |
| `--lr` | Learning rate | `2e-5` |
| `--warmup-ratio` | Warmup proportion | `0.01` |
| `--max-len` | Maximum input sequence length | `128` |
| `--fp16` | Use mixed precision | disabled |
| `--bf16` | Use bfloat16 mixed precision | disabled |
| `--save-every` | Save/evaluate every N steps | `500` |
| `--delimiter` | Pair delimiter | `;` |

---

## Training on SLURM

A SLURM template is available at:

```text
scripts/slurm/retrieval/embeddings.slurm
```

Example:

```bash
sbatch scripts/slurm/retrieval/embeddings.slurm -- \
  train \
  --train-file data/splits/train.tsv \
  --eval-file data/splits/dev.tsv \
  --canonicals-file data/canonicals.txt \
  --base-model intfloat/multilingual-e5-base \
  --output-dir runs/emb_retriever \
  --epochs 3 \
  --batch-size 64 \
  --lr 2e-5 \
  --max-len 128 \
  --fp16
```

Depending on the cluster, you may need to adapt:

```bash
#SBATCH --partition=shared-gpu
#SBATCH --gres=gpu:nvidia_geforce_rtx_2080_ti:1
module load Python/3.10.4
module load CUDA/12.1.1
```

Also check the line:

```bash
source ./scripts/load_modules.sh
```

If this file does not exist in your repository or cluster environment, remove the line or replace it with your own module-loading script.

---

# Deployment with FAISS

After training the embedding model, build a FAISS index over the canonical sentences.

The deployment script is:

```text
scripts/python/deploy/faiss_index.py
```

It supports three commands:

```bash
build   # build a FAISS index
query   # test retrieval from the index
info    # inspect index metadata
```

---

## Step 3 — Build the FAISS index

Use the trained model folder as `--model`:

```bash
uv run ./scripts/python/deploy/faiss_index.py build \
  --model runs/emb_retriever \
  --canonicals-file data/canonicals.txt \
  --out-dir runs/faiss_index \
  --batch-size 256
```

This creates:

```text
runs/faiss_index/faiss.index
runs/faiss_index/meta.json
```

The index uses cosine similarity by default through normalized embeddings and `IndexFlatIP`.

---

## Supported canonical file formats

### Plain text

One canonical per line:

```text
avez-vous de la fièvre ?
avez-vous mal à la tête ?
```

or with explicit IDs:

```text
c001	avez-vous de la fièvre ?
c002	avez-vous mal à la tête ?
```

### JSONL

```jsonl
{"id": "c001", "text": "avez-vous de la fièvre ?"}
{"id": "c002", "text": "avez-vous mal à la tête ?"}
```

Build with JSONL:

```bash
uv run ./scripts/python/deploy/faiss_index.py build \
  --model runs/emb_retriever \
  --canonicals-file data/canonicals.jsonl \
  --format jsonl \
  --out-dir runs/faiss_index
```

---

## Step 4 — Query the FAISS index

Example:

```bash
uv run ./scripts/python/deploy/faiss_index.py query \
  --model runs/emb_retriever \
  --index runs/faiss_index/faiss.index \
  --meta runs/faiss_index/meta.json \
  --text "j'ai de la température" \
  --topk 10
```

Example output:

```text
Loaded index: runs/faiss_index/faiss.index

Query: j'ai de la température

 1. score=0.8432  id=c12  text=avez-vous de la fièvre ?
 2. score=0.8011  id=c88  text=avez-vous pris votre température ?
```

---

## Step 5 — Inspect the index

```bash
uv run ./scripts/python/deploy/faiss_index.py info \
  --index runs/faiss_index/faiss.index \
  --meta runs/faiss_index/meta.json
```

This prints the index metadata, including:

- model path
- embedding dimension
- similarity metric
- number of canonicals
- canonical IDs and texts

---

## Recommended production layout

For deployment, keep the trained model and FAISS artifacts together:

```text
models/
└── babeldr_retriever/
    ├── model/
    │   ├── config.json
    │   ├── modules.json
    │   └── ...
    └── faiss/
        ├── faiss.index
        └── meta.json
```

Example copy commands:

```bash
mkdir -p models/babeldr_retriever/model
mkdir -p models/babeldr_retriever/faiss

cp -r runs/emb_retriever/* models/babeldr_retriever/model/
cp runs/faiss_index/faiss.index models/babeldr_retriever/faiss/
cp runs/faiss_index/meta.json models/babeldr_retriever/faiss/
```

---

## Full workflow summary

```bash
# 1. Install
uv venv .env
source .env/bin/activate
uv pip install -r requirements.txt

# 2. Split data
uv run ./scripts/python/data/split_canonicals.py \
  --input-file data/canonicals_variants.tsv \
  --out-dir data/splits \
  --delimiter ";"

# 3. Train embedding model
uv run ./scripts/python/retrieval/embeddings.py train \
  --train-file data/splits/train.tsv \
  --eval-file data/splits/dev.tsv \
  --canonicals-file data/canonicals.txt \
  --base-model intfloat/multilingual-e5-base \
  --output-dir runs/emb_retriever \
  --epochs 3 \
  --batch-size 32 \
  --lr 2e-5 \
  --max-len 128

# 4. Build FAISS index
uv run ./scripts/python/deploy/faiss_index.py build \
  --model runs/emb_retriever \
  --canonicals-file data/canonicals.txt \
  --out-dir runs/faiss_index

# 5. Test retrieval
uv run ./scripts/python/deploy/faiss_index.py query \
  --model runs/emb_retriever \
  --index runs/faiss_index/faiss.index \
  --meta runs/faiss_index/meta.json \
  --text "j'ai de la température" \
  --topk 10
```

---

## Troubleshooting

### `faiss is not installed`

Install FAISS:

```bash
uv pip install faiss-cpu
```

or, if your environment supports it:

```bash
uv pip install faiss-gpu
```

### CUDA or PyTorch mismatch

If PyTorch cannot find CUDA, reinstall PyTorch for your machine or cluster CUDA version. On CPU-only machines, install the CPU version of PyTorch.

### Evaluation error: canonical not found

If you see an error such as:

```text
Dev canonical not found in canonicals inventory
```

make sure that `--canonicals-file` contains every canonical that appears in the development file.

### Missing `scripts/load_modules.sh` on SLURM

The SLURM script references:

```bash
source ./scripts/load_modules.sh
```

If this file is not present, remove that line or create the file with the module commands required by your cluster.

---

## Notes

- The training script uses a bi-encoder architecture: both the user variant and the canonical sentence are embedded in the same vector space.
- The FAISS index stores only canonical sentence embeddings.
- At deployment time, the user input is embedded and compared against the canonical embeddings.
- The returned canonical can then be used by the downstream BabelDr pipeline.


## Contact

Name: Jonathan Mutal
Email: jonathandmutal@gmail.com
