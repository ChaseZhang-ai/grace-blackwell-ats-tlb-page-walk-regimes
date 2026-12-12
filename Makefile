PYTHON ?= python3
NVCC ?= nvcc
ARCH ?= sm_103
PROGRAMS := $(patsubst src/%.cu,build/bin/%,$(wildcard src/*.cu))

.PHONY: replay check cuda paper
replay: check
	$(PYTHON) analysis/plot.py

check:
	sha256sum -c data/SHA256SUMS
	$(PYTHON) analysis/check.py

cuda: $(PROGRAMS)

build/bin/%: src/%.cu
	mkdir -p build/bin
	$(NVCC) -O3 -std=c++17 -arch=$(ARCH) -Xcompiler=-pthread $< -o $@ -lnuma

paper: replay
	cp paper/main.tex paper/references.bib build/
	cd build && pdflatex -halt-on-error -interaction=batchmode main && bibtex main && pdflatex -halt-on-error -interaction=batchmode main && pdflatex -halt-on-error -interaction=batchmode main
