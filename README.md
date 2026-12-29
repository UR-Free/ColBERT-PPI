<h1 align="center">ColBERT-PPI</h1>

<p align="center">
  <strong>Multi-vector retrieval for protein–partner interactions</strong>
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

Install [Foldseek](https://github.com/steineggerlab/foldseek#installation) and save each chain in a separate PDB file. The structures do not need to be aligned.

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

### PPI scores

`predict.py` reports **one score per protein pair**. To rank candidates for the same query protein, sort by decreasing `score`.

The default JSON output contains `pair_id` and `score` in input order. The script prints the results and saves them to `data/results/ppi/predictions.json`. Use `--output` to choose another path.

<details>
<summary>View the example predictions</summary>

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

### Interface scores

Each residue’s interface score is its **highest similarity to any residue on the partner chain**. To obtain these scores in Python, take the row and column maxima of `raw_local_matrix` returned by [`score_protein_pair`](src/colbert_ppi/scoring.py). Rows correspond to the first chain and columns to the second.

In the released benchmark, PHF7 and UBE2D2 ([PDB 8JWJ](https://www.rcsb.org/structure/8JWJ)) have a **PPI score of 0.0457**. The two views of UBE2D2 compare residue score percentiles (blue to red) with the 29 reference interface residues (teal).

![PHF7 bound to UBE2D2 in PDB 8JWJ. Two matching views of UBE2D2 show predicted score percentiles and the reference interface. The strips below align both tracks across all 147 residues.](docs/interface.png)

[View all 147 residue scores and interface labels](docs/8jwj-chain-b.csv)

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
