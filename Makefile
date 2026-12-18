.PHONY: install test notebooks report clean

# Windows (Git Bash / MSYS make) keeps the interpreter in .venv/Scripts,
# Linux and macOS in .venv/bin.
ifeq ($(OS),Windows_NT)
PY := .venv/Scripts/python.exe
else
PY := .venv/bin/python
endif

install:
	python -m venv .venv
	$(PY) -m pip install -r requirements.txt

test:
	$(PY) -m pytest tests -v

notebooks:
	$(PY) notebooks/01_main_experiments.py
	$(PY) notebooks/02_ablation_study.py
	$(PY) notebooks/03_new_dataset.py

report:
	tectonic -X compile report/main.tex --outdir report
	cp report/main.pdf Report.pdf

clean:
	rm -f report/*.aux report/*.bbl report/*.blg report/*.log report/*.out
