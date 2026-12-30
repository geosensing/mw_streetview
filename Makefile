PY ?= python3

.PHONY: exhibits overtime paper
exhibits:
	mkdir -p tabs figs
	$(PY) scripts/coverage.py
	$(PY) scripts/sightings.py

overtime:
	mkdir -p overtime/tabs overtime/figs
	$(PY) overtime/scripts/analyze.py

paper: exhibits overtime
	cd paper && latexmk -pdf -interaction=nonstopmode -halt-on-error street_presence.tex
