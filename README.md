<h1 align="center">ColBERT-PPI</h1>

<p align="center">
  <strong>Multi-vector retrieval for protein–protein and protein–RNA interactions</strong>
</p>

<p align="center">
  <a href="https://www.biorxiv.org/content/10.64898/2026.09.19.752878v1"><img src="https://img.shields.io/badge/bioRxiv-preprint-8F243E" alt="bioRxiv preprint"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue.svg" alt="MIT license"></a>
</p>

<p align="center">
  <a href="#-quick-start">Quick start</a> ·
  <a href="https://github.com/UR-Free/ColBERT-PPI/releases/tag/v0.2.1-preprint">Model weights</a> ·
  <a href="data/README.md#custom-ppi-inputs">Custom inputs</a> ·
  <a href="#-evaluate">Evaluation</a> ·
  <a href="data/paper/CITATION.cff">Citation</a>
</p>

![A single-vector model represents myoglobin with one vector. ColBERT-PPI keeps 153 vectors, one for each residue. Five colored dots mark the residues corresponding to the five arrows shown.](docs/multi-vector.png)

ColBERT-PPI keeps **one vector per residue**. It ranks candidate partners by comparing individual residues and combining their local matches into a score. You can reuse the same protein vectors across many comparisons.

*Five residues of [myoglobin](https://www.rcsb.org/structure/1MBN) and their vectors are shown in matching colors.* [Drawing code](docs/draw_overview.py)

## 🚀 Quick start

### Check the scorer on CPU

Start with the bundled vectors on Linux. This check needs only NumPy and SciPy.

```bash
git clone https://github.com/UR-Free/ColBERT-PPI.git
cd ColBERT-PPI
conda create -n colbert-ppi python=3.10 -y
conda activate colbert-ppi
python -m pip install numpy==2.2.6 scipy==1.15.3
python src/check_example.py
```

Expect `"status": "PASS"`. No GPU or model weights are needed.

### Score protein pairs on GPU

Install the remaining dependencies and download the PPI checkpoint and reference bank.

```bash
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

## 🤖 For agent use

<details>
<summary><strong>Environment, checks and evaluation rules</strong></summary>

- Use the repository root and the `colbert-ppi` environment. Install `requirements.txt` and the additional PRI requirements when needed.
- Download the required assets with `python src/download.py` followed by `ppi`, `pri` or `benchmarks`. Keep checkpoints and reference banks paired. Set backbone paths in [config/](config/).
- Verify scoring with `python src/check_example.py`. For inference, check CUDA, select a free GPU and run `python src/predict.py`. Report CUDA failures. Avoid silent CPU fallback and training as an installation check.
- For tests, run `python -m pip install pytest` and `pytest -q -c src/pytest.ini`.
- Distinguish saved predictions from fresh inference. Keep test masks and scoring fixed, exclude unjudged pairs and tune on validation data only.
- Run long jobs detached. Save outputs under `data/results/` and report the command, environment, GPU, model, output paths and checks completed.

</details>

---

[Data formats](data/README.md) · [Model files](data/weights/README.md) ·
[MIT license](LICENSE) · [Issues](https://github.com/UR-Free/ColBERT-PPI/issues)
