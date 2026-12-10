# Contributing to RoboSched

Contributions are welcome, including new simulator/policy examples, scheduling improvements, and bug fixes.

## Development Setup

```bash
git clone https://github.com/ZzzzzzHhhhhhh/RoboSched.git
cd RoboSched
pip install -e ".[dev]"
```

## Running Tests

RoboSched keeps its core dependency-free (Python 3.10+ standard library only), so the full test suite runs locally without GPUs:

```bash
PYTHONPATH=src:examples python3 -m unittest discover -s tests -v
```

## Design Guidelines

1. **Zero required third-party dependencies in `src/robosched/`**: optional integrations (e.g., `PyYAML`, `roboscope_kit`) must stay lazy-imported.
2. **No hardcoded user or cluster paths**: examples and tests must rely only on CLI arguments or environment variables.
3. **Preserve canonical evaluation accounting**: any scheduling optimization must guarantee 100% item coverage and zero duplicate records in `summary.json` and `records.json`.
