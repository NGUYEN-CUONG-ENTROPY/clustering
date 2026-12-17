.PHONY: test notebooks report clean

test:
	MPLCONFIGDIR=/tmp/mpl .venv/bin/python -m pytest tests/test_core.py -v

notebooks:
	MPLCONFIGDIR=/tmp/mpl .venv/bin/python notebooks/01_main_experiments.py
	MPLCONFIGDIR=/tmp/mpl .venv/bin/python notebooks/02_ablation_study.py
	MPLCONFIGDIR=/tmp/mpl .venv/bin/python notebooks/03_new_dataset.py

report:
	tectonic -X compile report/main.tex --outdir report
	cp report/main.pdf Report.pdf

clean:
	rm -f report/*.aux report/*.bbl report/*.blg report/*.log report/*.out
