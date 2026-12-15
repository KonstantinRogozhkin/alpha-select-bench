PYTHON ?= python3
.PHONY: test baselines pilot oracle

test:
	$(PYTHON) -m unittest discover -s tests -v

baselines:
	$(PYTHON) -m alphaselect baselines

pilot:
	$(PYTHON) -m alphaselect build runs/public

oracle:
	uv run --no-project --with harbor==0.28.0 --python 3.12 harbor run -p runs/public/tasks -a oracle -n 3 --jobs-dir runs/jobs
