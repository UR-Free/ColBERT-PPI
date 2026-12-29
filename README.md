<h1 align="center">ColBERT-PPI</h1>

<p align="center">
  <strong>Multi-vector retrieval for protein–partner interactions</strong>
</p>

<p align="center">
  <a href="https://www.biorxiv.org/content/10.64898/2026.09.19.752878v1"><img src="https://img.shields.io/badge/bioRxiv-preprint-8F243E" alt="bioRxiv preprint"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue.svg" alt="MIT license"></a>
</p>

![A single vector per protein gives one comparison. ColBERT-PPI compares one vector per residue. Five example arrows match the five colored residues and the rows of a schematic heatmap.](docs/multi-vector.png)

ColBERT-PPI keeps **one vector per residue**. For two proteins with *m* and *n* residues, it computes an *m* × *n* matrix of local matches and combines them into a single score to rank candidate partners.

## 🚀 Quick start

```bash
git clone https://github.com/UR-Free/ColBERT-PPI.git
cd ColBERT-PPI
conda create -n colbert-ppi python=3.10 -y
conda activate colbert-ppi
python -m pip install -r requirements.txt
python src/download.py ppi
```

From [SaProt_650M_PDB](https://huggingface.co/westlake-repl/SaProt_650M_PDB/tree/main), download `pytorch_model.bin`, `config.json`, `vocab.txt`, `tokenizer_config.json` and `special_tokens_map.json` into `data/weights/backbones/SaProt_650M_PDB/`. Then score the [example pairs](data/examples/ppi/predict.json).

```bash
python src/predict.py
```

The script writes `pair_id` and `score` to `data/results/ppi/predictions.json`. **Higher scores rank first.** Scores measure relative compatibility. They do not estimate binding probabilities or affinities.

- [GPU selection](config/ppi.json) defaults to `cuda:0`. Use `CUDA_VISIBLE_DEVICES=1 python src/predict.py` for GPU 1.
- For your own pairs, start with one PDB per chain. Follow the [Foldseek guide](data/README.md#custom-ppi-inputs), then run `python src/predict.py --input data/user/pairs.json`.

## 📊 Evaluate

Download the benchmark inputs, labels and saved predictions once.

```bash
python src/download.py benchmarks
```

| Goal | Command | Results |
| --- | --- | --- |
| Recalculate paper metrics from saved predictions | `python src/reproduce.py` | `data/results/reproduce/reproduction.json` |
| Run the PPI model on the test set | `python src/evaluate.py --task ppi --split test` | `data/results/ppi/evaluation/test/` |

Only the second command requires the [PPI model](data/README.md#released-readouts), its reference bank and SaProt.

## Models and examples

The downloader checks each archive against the [release manifest](data/weights/manifest.json) before extraction.

| Task | Checkpoint | Required backbones |
| --- | --- | --- |
| Protein–protein (PPI) | Epoch 69, with reference bank | SaProt |
| Protein–RNA (PRI) | 100% PPI initialization, seed 42, epoch 32 | SaProt and ERNIE-RNA |

<details>
<summary><strong>Score protein–RNA pairs</strong></summary>

The PRI model compares protein residues with RNA nucleotides. Keep the SaProt files, download the [ERNIE-RNA code and weights](https://github.com/Bruce-ywj/ERNIE-RNA) and set `ernie_code` and `ernie_checkpoint` in [config/pri.json](config/pri.json).

```bash
python -m pip install 'pip<24.1'
python -m pip install -r config/requirements-pri.txt
python src/download.py pri
python src/predict.py --task pri
```

The examples use pretokenized RNA. For new RNA sequences, you must supply your own preprocessing. The fairseq dependency requires Python 3.10 and may need a C/C++ compiler.

The PRI checkpoint had the highest [validation AUPRC](data/weights/manifest.json) among the three seeds with 100% PPI initialization.

</details>

<details>
<summary><strong>Run the training demo</strong></summary>

Run `python src/train.py --task ppi` or `python src/train.py --task pri` for one epoch on [ten pairs](data/examples/README.md). The PRI demo also needs the PPI checkpoint for initialization.

Demo metrics apply only to these small splits. The release omits the original training data and preprocessing.

</details>

<details>
<summary><strong>Install a downloaded archive</strong></summary>

```bash
python src/download.py ppi --archive /path/to/ColBERT-PPI-ppi-weights.zip
```

Use `pri` or `benchmarks` for the corresponding archive. Extraction stops if a target file already exists.

</details>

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
