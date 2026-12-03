# Recorded scientific environments

The two lock files contain the exact installed dependency closures of the direct scientific requirements. Package metadata and PEP 508 environment markers were evaluated in each actual Python interpreter. Requested dependency extras are included.

- requirements_primary_lock.txt contains 48 distributions for Python 3.12.0, Windows x86-64, PyTorch 2.11.0+cu128 and the NVIDIA RTX 5070 execution environment.
- requirements_m7_lock.txt contains 42 distributions for Python 3.12.0, Windows x86-64 and PyTorch 2.11.0+cpu.

Install each lock in its own environment using python -m pip install -r followed by the chosen lock file. The files retain the matching PyTorch wheel index. environment_primary.json and environment_m7.json record the runtime, direct-requirement checks and selected dependency edges.

Both environments were used for the recorded scientific executions. On 2026-12-03, pip dry-run resolution with --ignore-installed and --only-binary=:all: succeeded for all 48 primary and 42 M7 pinned distributions. wheel_sources_primary.json and wheel_sources_m7.json record the resolved wheel URLs and SHA-256 hashes. Jinja2 and MarkupSafe wheel hashes absent from the primary pip report were computed after downloading those two small official-index candidates. No package installation was performed. A new installation from these lock files has not yet been tested. These snapshots pin the Windows environment actually queried; cross-platform or cross-GPU equality requires separate validation.
