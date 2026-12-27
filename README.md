# Scratch

Things I'm building from scratch to understand how they work. This repository
is for learning, experimenting, and working through the details.

The tests are AI-generated and serve as regression checks.

## Projects

- [Attention Is All You Need](attention_is_all_you_need/)

## Setup and checks

Run commands from this repository's root (`scratch/`). The projects share
`pyproject.toml`, `uv.lock`, and the Python environment. Python 3.12 or newer
is required.

```sh
uv sync --locked
uv run --locked python -m unittest discover -s attention_is_all_you_need/tests -t . -v
uv run --locked ruff check attention_is_all_you_need
uv run --locked ruff format --check attention_is_all_you_need
```

Use package-qualified imports from the root, for example:

```python
from attention_is_all_you_need.src.model.transformer import run_transformer_forward
```
