<h1 align="center">ColBERT-PPI</h1>

<p align="center">
  <strong>Multi-vector retrieval for protein–partner interactions</strong>
</p>

![A single vector per protein gives one comparison. ColBERT-PPI represents each residue with its own vector. Five colored residues and their matching arrows illustrate how local comparisons form an m × n residue-pair complementarity matrix.](docs/multi-vector.png)

## Output

**Residue-pair complementarity matrix** — Mean cosine similarity per residue pair across both directions.\
**Residue scores** — Row and column maxima highlight potential interface sites on each chain.\
**PPI scores** — With default calibration, the theoretical range is [−2, 2]. Higher scores rank first.

![The shared ColBERT-PPI encoder maps PHF7 and UBE2D2 to residue vectors. Row maxima of their 147 × 307 complementarity matrix give UBE2D2 residue scores. The PPI score is 0.0457, ranked 4th among 150 PHF7 candidates with scores from −0.4369 to 0.0760.](docs/interface.png)

## Installation

These commands assume Linux, Conda and a CUDA-capable GPU.

```bash
git clone https://github.com/UR-Free/ColBERT-PPI.git
cd ColBERT-PPI
conda create -n colbert-ppi python=3.10 -y
conda activate colbert-ppi
python -m pip install -r requirements.txt
```

Download the PPI weights and [SaProt](https://huggingface.co/westlake-repl/SaProt_650M_PDB).

```bash
python src/download.py ppi
hf download westlake-repl/SaProt_650M_PDB \
  pytorch_model.bin config.json vocab.txt \
  tokenizer_config.json special_tokens_map.json \
  --local-dir data/weights/backbones/SaProt_650M_PDB
```

## Usage

Score the [example protein pairs](data/examples/ppi/predict.json).

```bash
python src/predict.py
```

The script writes `pair_id` and `score` to `data/results/ppi/predictions.json` in input order.

<details>
<summary><strong>Example output</strong></summary>

Scores are rounded to four decimal places.

```json
[
  {
    "pair_id": "benchmark_1c40__B1_P02118-R:benchmark_1c40__A2_P01990-L",
    "score": 0.2668
  },
  {
    "pair_id": "benchmark_1cg5__A2_P56691-R:benchmark_1cg5__B1_P56692-L",
    "score": 0.2477
  }
]
```

</details>

<details>
<summary><strong>Score your own protein pairs</strong></summary>

Install [Foldseek](https://github.com/steineggerlab/foldseek#installation) and save one chain per PDB file. Create `pairs.csv` with unique pair IDs and paths relative to the CSV.

```csv
pair_id,structure_a,structure_b
pair_1,structures/query.pdb,structures/partner_1.pdb
pair_2,structures/query.pdb,structures/partner_2.pdb
```

```bash
python src/prepare_pairs.py --manifest pairs.csv \
  --output data/user/pairs.json
python src/predict.py --input data/user/pairs.json \
  --output data/results/my_pairs.json
```

</details>

<details>
<summary><strong>Get residue scores for both chains</strong></summary>

[`score_protein_pair`](src/colbert_ppi/scoring.py) returns the residue-pair complementarity matrix as `raw_local_matrix`. Take the maximum of each row for the first chain and of each column for the second. Each residue score is its strongest match on the partner chain.

</details>

<details>
<summary><strong>Score protein–RNA pairs</strong></summary>

Save the [ERNIE-RNA checkpoint](https://github.com/Bruce-ywj/ERNIE-RNA/blob/main/checkpoint/ERNIE-RNA_checkpoint/ERNIE-RNA_checkpoint.txt) as `data/weights/backbones/ERNIE-RNA/ERNIE-RNA_pretrain.pt`.

```bash
python -m pip install "pip<24.1"
python -m pip install -r config/requirements-pri.txt
git clone https://github.com/Bruce-ywj/ERNIE-RNA.git \
  data/weights/backbones/ERNIE-RNA/code
python src/download.py pri
python src/predict.py --task pri
```

The script scores the [example pairs](data/examples/pri/predict.json) and writes `data/results/pri/predictions.json`. For custom pairs, supply `--input` with protein tokens in `left_tokens` and RNA tokens in `right_tokens`.

</details>

## Citation

```bibtex
@article{yang2026colbertppi,
  author  = {Yang, He and Lei, Ruxin and Zhuang, Youwen and Zhang, Jian},
  title   = {Multi-vector retrieval enables residue-resolved prediction
             of protein partners by {ColBERT-PPI}},
  journal = {bioRxiv},
  year    = {2026},
  doi     = {10.64898/2026.09.19.752878}
}
```

---

[![Cumulative unique visitors to ColBERT-PPI since tracking began, counted once per UTC day](https://raw.githubusercontent.com/UR-Free/ColBERT-PPI/traffic/views.svg)](https://github.com/UR-Free/ColBERT-PPI/tree/traffic)
