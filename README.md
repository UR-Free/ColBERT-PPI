<h1 align="center">ColBERT-PPI</h1>

<p align="center">
  <strong>Multi-vector retrieval for protein–partner interactions</strong>
</p>

<p align="center">
  <a href="https://www.biorxiv.org/content/10.64898/2026.09.19.752878v1"><img src="https://img.shields.io/badge/bioRxiv-preprint-8F243E" alt="bioRxiv preprint"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue.svg" alt="MIT license"></a>
</p>

![A single vector per protein gives one comparison. ColBERT-PPI represents each residue with its own vector. Five colored residues and their matching arrows illustrate how local comparisons form an m × n similarity matrix.](docs/multi-vector.png)

ColBERT-PPI ranks candidate protein or RNA partners for a query protein. It encodes **one vector per residue or nucleotide**. For two chains of lengths *m* and *n*, the model aggregates an *m* × *n* matrix of local similarities into a single score for the pair.

## Installation

These commands assume Linux, Conda and a CUDA-capable GPU.

```bash
git clone https://github.com/UR-Free/ColBERT-PPI.git
cd ColBERT-PPI
conda create -n colbert-ppi python=3.10 -y
conda activate colbert-ppi
python -m pip install -r requirements.txt
```

From the repository root, download the protein–protein model and its [SaProt backbone](https://huggingface.co/westlake-repl/SaProt_650M_PDB).

```bash
python src/download.py ppi
hf download westlake-repl/SaProt_650M_PDB \
  pytorch_model.bin config.json vocab.txt \
  tokenizer_config.json special_tokens_map.json \
  --local-dir data/weights/backbones/SaProt_650M_PDB
```

## Usage

### Run the example

Run the predictor on the [two protein pairs included in the repository](data/examples/ppi/predict.json).

```bash
python src/predict.py
```

### Score your own protein pairs

Install [Foldseek](https://github.com/steineggerlab/foldseek#installation) and save each chain in a separate PDB file with up to 1,024 residues. The structures do not need to be aligned.

Create `pairs.csv` in the repository root. Use a unique ID for each pair and paths relative to the CSV file. Here, one query protein has two candidate partners.

```csv
pair_id,structure_a,structure_b
pair_1,structures/query.pdb,structures/partner_1.pdb
pair_2,structures/query.pdb,structures/partner_2.pdb
```

Convert the structures to tokens, then score the pairs.

```bash
python src/prepare_pairs.py --manifest pairs.csv \
  --output data/user/pairs.json
python src/predict.py --input data/user/pairs.json \
  --output data/results/my_pairs.json
```

<details>
<summary><strong>Score protein–RNA pairs</strong></summary>

Protein–RNA prediction uses the same SaProt files. Follow the [ERNIE-RNA download link](https://github.com/Bruce-ywj/ERNIE-RNA/blob/main/checkpoint/ERNIE-RNA_checkpoint/ERNIE-RNA_checkpoint.txt) and save the checkpoint as `data/weights/backbones/ERNIE-RNA/ERNIE-RNA_pretrain.pt`.

```bash
python -m pip install "pip<24.1"
python -m pip install -r config/requirements-pri.txt
git clone https://github.com/Bruce-ywj/ERNIE-RNA.git \
  data/weights/backbones/ERNIE-RNA/code
python src/download.py pri
python src/predict.py --task pri
```

The command reads the [tokenized protein–RNA pairs](data/examples/pri/predict.json) and writes `data/results/pri/predictions.json`. For custom pairs, supply `--input` with protein tokens in `left_tokens` and RNA tokens in `right_tokens`.

</details>

## Output

`predict.py` prints a JSON array with one entry per pair, in input order. Each entry contains the original `pair_id` and a numeric `score`. The protein–protein example writes `data/results/ppi/predictions.json`. Use `--output` to choose another path.

The example scores below are rounded to four decimal places.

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

To rank partners for the same query, **sort by decreasing score**. Scores measure relative compatibility. They do not estimate interaction probabilities or binding affinities.

## Citation

Yang H, Lei R, Zhuang Y, Zhang J. [Multi-vector retrieval enables residue-resolved prediction of protein partners by ColBERT-PPI](https://doi.org/10.64898/2026.09.19.752878). *bioRxiv* (2026).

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
