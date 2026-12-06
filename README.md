# Wi-Fi Deauthentication Flooding Detection

An educational machine-learning pipeline for training a Random Forest classifier on the AWID-CLS-R Wi-Fi intrusion dataset and applying it to **offline packet captures**. Packet fields are extracted with `tshark` and mapped to the feature schema used during training.

This project is a research/demo tool, not a production wireless intrusion prevention system. It does not monitor a live interface or block traffic, and its predictions are not a guarantee of attack detection.

**Author:** [Abed Ayoub](https://github.com/abedayoub)

## What’s included

- `dataset_preprocessing.py` — downloads AWID-CLS-R through KaggleHub and prepares train/test data.
- `train_model.py` — trains a Random Forest model and writes local model/preprocessing artifacts.
- `results_visualization.py` — reports evaluation metrics and plots a confusion matrix.
- `deauth_flooding_detector.py` — extracts fields from a saved capture using `tshark` and classifies packets.
- `deauth_detector_demo.ipynb` — notebook walkthrough of the pipeline.
- [Model card](MODEL_CARD.md) — documents training provenance, evaluation, and intended use.

The repository includes trained model/preprocessing artifacts under `artifacts/`. For privacy, extracted traffic and packet captures are not included in the current branch; earlier published commits still contain the original demo CSV and PCAP. The AWID dataset files are not included. The preprocessing pipeline downloads AWID-CLS-R when you train a new model.

## Requirements

- Python 3.11–3.12 (CI tests both versions)
- `tshark` for offline packet-capture extraction
- Kaggle access to the dataset used by the preprocessing pipeline

The project downloads `zhiqingcui/awidclsr` through [KaggleHub](https://www.kaggle.com/datasets/zhiqingcui/awidclsr). Review the dataset's terms and access requirements before using it. The dataset is not covered by this repository's software license.

## Setup

Install `tshark` using your operating system's package manager. For Debian or Ubuntu:

```bash
sudo apt-get update
sudo apt-get install tshark
```

Create and activate a virtual environment, then install the Python dependencies:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If KaggleHub prompts for credentials or access, follow its [authentication instructions](https://github.com/Kaggle/kagglehub#authentication).

## Train and evaluate

From the project directory, train the model:

```bash
python train_model.py
```

This downloads and preprocesses AWID-CLS-R, trains the classifier, and saves the model and preprocessing objects under `artifacts/`, replacing the included model artifacts.

For evaluation and the end-to-end walkthrough, open and run `deauth_detector_demo.ipynb` in Jupyter. The evaluation uses the test split returned by the preprocessing pipeline. Dataset size can require substantial memory and processing time.

In the recorded notebook run, overall accuracy was 95.48%, but the test split is highly imbalanced: the reported recall was 0.49 for `flooding` and 0.07 for `impersonation` (macro F1: 0.59). Do not interpret accuracy alone as evidence that the classifier reliably detects attacks; review per-class metrics and validate against data representative of your environment.

## Run offline capture inference

The repository includes pre-trained model artifacts, so you can run inference without training first. To analyze your own capture, provide a file that you are authorized to inspect. For example, put a `.pcap` or `.pcapng` file at `pcap_demo/deauth_capture.pcapng`, then run:

```bash
python deauth_flooding_detector.py pcap_demo/deauth_capture.pcapng
```

The detector uses the files in `artifacts/`, invokes `tshark`, and writes extracted fields to `artifacts/extracted_features.csv` by default. Change the output path with `--csv-output`. Ensure `tshark` can read the capture. Results may differ across captures, `tshark` versions, and environments. Run `python deauth_flooding_detector.py --help` for command options.

An earlier run on the demo capture reported 3,823 packets as `flooding`; among deauthentication frames, it reported 8,344 as `normal` and 3,823 as `flooding`. The capture is no longer included in the current branch. These counts are an example, not a performance guarantee.

Only analyze traffic and captures you own or have explicit permission to inspect. Packet captures and extracted CSVs can contain MAC addresses, SSIDs, and other sensitive information. Review and sanitize your data before sharing it; generated extracted CSVs and packet captures are ignored by Git.

## Development and security checks

Install the development tools and run the local checks:

```bash
python -m pip install -r requirements-dev.txt
ruff check .
ruff format --check .
pytest
bandit -r . -x ./.venv,./tests -ll
pip-audit -s osv --timeout 20 --progress-spinner off -r requirements-dev.txt
```

GitHub Actions runs tests and Ruff on Python 3.10–3.12, plus CodeQL, Bandit, Gitleaks, and `pip-audit`. Dependabot checks Python and GitHub Actions dependencies weekly. Creating a `v*` tag runs the same quality checks and publishes a GitHub Release with generated release notes and source archives.

For stronger merge controls, enable branch protection for `main` in GitHub settings and require the CI and CodeQL checks before merging. Dependabot and security workflows can also be selected as required checks after their first successful run.

## Limitations

- The model is trained on AWID-CLS-R and may not generalize to other networks, devices, or capture conditions.
- This demo analyzes saved captures; it is not a live monitoring or response system.
- Feature availability and parsing can vary with `tshark` versions. Inspect extraction and model outputs before relying on them.
- Machine-learning model files loaded with `joblib` should be treated as executable content. Only load artifacts you generated yourself or otherwise trust.

## Citation and dataset

The preprocessing pipeline uses the AWID-CLS-R dataset distributed through KaggleHub. Please consult the dataset page for its provenance, citation guidance, and applicable terms:

- [AWID-CLS-R dataset on Kaggle](https://www.kaggle.com/datasets/zhiqingcui/awidclsr)

An external [Google Colab notebook](https://colab.research.google.com/drive/1LmX0k6WIIwsWYN4pfW1DNP48SJjbvp3E?usp=sharing) is also linked from the original project notes; access depends on its sharing settings.

## License

The code in this repository is made available under the MIT License. See [LICENSE](LICENSE). This license does not apply to AWID, packet captures, or other third-party materials.
