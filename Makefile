PYTHON ?= python3

.PHONY: all check experiment research package
all: pretraining-book.pdf

pretraining-book.pdf: book.tex LICENSE $(wildcard chapters/*.tex refs/*.tex code/*.py code/*.sh code/*.csv code/*.jsonl code/corpus-v1.zip glyphs/*.pdf)
	latexmk -pdf -jobname=$(@:.pdf=) -halt-on-error -interaction=nonstopmode book.tex

check:
	$(PYTHON) code/attention.py
	$(PYTHON) code/prediction.py
	$(PYTHON) code/booking.py
	$(PYTHON) code/edition.py
	$(PYTHON) code/fit.py
	$(PYTHON) code/calculus.py
	$(PYTHON) code/depth.py
	$(PYTHON) code/evidence.py
	$(PYTHON) code/quality.py
	$(PYTHON) code/check.py

	@set -e; for name in mixturelab cluster latent visualresearch scriptlab shift clusters pipeline media_input shards frontier_checks; do $(PYTHON) code/$$name.py; done
	bash -n code/launch.sh
	$(PYTHON) code/check_pretrain.py
	$(PYTHON) code/placement.py

experiment:
	$(PYTHON) code/horizons.py

research:
	$(PYTHON) code/trial.py
	$(PYTHON) code/intervention.py

package: pretraining-book.pdf
	zip -q -FS pretraining-source.zip README.md LICENSE code/LICENSE Makefile book.tex .gitignore .gitattributes chapters/*.tex refs/*.tex refs/*.csv code/*.py code/*.sh code/*.csv code/*.jsonl code/corpus-v1.zip glyphs/*.pdf
