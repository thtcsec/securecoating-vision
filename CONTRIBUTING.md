# Contributing

This repository is a research prototype. Changes should preserve the existing inspection, fail-closed, and traceability contracts.

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-lock.txt
```

## Checks

```powershell
.\.venv\Scripts\python.exe -m compileall -q src dashboard scripts tests
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m pytest -q -ra
```

## Rules

- Do not commit secrets, private competition documents, or personal contact details.
- Do not change historical metrics to match later code.
- Keep PASS, REJECT, HOLD, and PENDING semantics unchanged unless a dedicated safety review says otherwise.
- Open an issue before large refactors.

See [SECURITY.md](SECURITY.md) for production-mode requirements.
