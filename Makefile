PYTHON ?= .venv/bin/python

.PHONY: check gate

# Lint + offline test suite (plan step 0.8).
check:
	$(PYTHON) -m scripts.check

# Phase gate: check + tests repeated under 3 PYTHONHASHSEED values.
gate:
	$(PYTHON) -m scripts.check --gate
