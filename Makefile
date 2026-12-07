.PHONY: install test data figures report clean

install:
	pip install -e ".[dev]"

test:
	pytest -v

data:
	python production/run_benchmarks.py
	python production/run_diagnostics.py
	python production/run_instabilities.py

figures:
	python analysis/plot_benchmarks.py
	python analysis/plot_diagnostics.py
	python analysis/plot_instabilities.py

report: figures
	cd report && pdflatex -interaction=nonstopmode main.tex && pdflatex -interaction=nonstopmode main.tex

clean:
	rm -rf results/*.npz figures/*.pdf figures/*.png figures/numbers.tex