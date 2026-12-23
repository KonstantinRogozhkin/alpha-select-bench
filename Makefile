PYTHON ?= python3
.PHONY: test lint baselines audit pilot pilot-diagnostic oracle

test:
	$(PYTHON) -m unittest discover -s tests -v

lint:
	ruff check .

baselines:
	$(PYTHON) -m alphaselect baselines

audit:
	$(PYTHON) -m alphaselect audit --seeds 200

pilot:
	$(PYTHON) -m alphaselect build runs/public --track explicit

pilot-diagnostic:
	$(PYTHON) -m alphaselect build runs/public-diagnostic --track diagnostic

oracle:
	uv run --no-project --with harbor==0.28.0 --python 3.12 harbor run -p runs/public/tasks -a oracle -n 6 --jobs-dir runs/jobs
