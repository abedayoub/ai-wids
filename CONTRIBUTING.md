# Contributing

## Development setup

Use Python 3.11–3.12 and install project and development dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-dev.txt
```

## Before opening a pull request

Run the local checks:

```bash
ruff check .
ruff format --check .
pytest
bandit -r . -x ./.venv,./tests -ll
pip-audit -s osv --timeout 20 --progress-spinner off -r requirements-dev.txt
```

Pull requests should include tests for changed behavior. Avoid adding packet captures, extracted traffic, Kaggle credentials, or other sensitive data. If a data fixture is needed, use small synthetic data or confirm that it is safe to redistribute.

The GitHub Actions workflows also run CodeQL, Gitleaks, and a Python-version test matrix.
