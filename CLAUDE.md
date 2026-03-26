# Project Guidelines

## Python Environment

- Always use **uv** for environment and dependency management (`uv venv`, `uv pip install`, `uv run`, etc.)
- Never use raw `pip`, `virtualenv`, or `conda`
- Use `uv init` for new projects and `uv add` to add dependencies

## Code Style

### Readability Over Brevity

- Avoid lambdas — use named functions instead, even for short logic. A named function communicates intent.
- Avoid complex comprehensions. If a list/dict comprehension has nested loops or conditions, rewrite it as a regular loop.
- Avoid chaining more than 2-3 operations in a single expression. Break into intermediate variables with descriptive names.

### General Python Practices

- Use type hints on function signatures
- Use `pathlib.Path` instead of `os.path`
- Use f-strings for string formatting
- Use `pydantic` models instead of raw dicts for structured data
- Use context managers (`with`) for resource handling (files, connections)
- Use `logging` instead of `print` for non-trivial output
- Prefer `Enum` over string literals for fixed sets of values
- Use early returns to reduce nesting
- Keep functions short and single-purpose
