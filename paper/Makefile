# Build the IEEE conference draft.
# Requires latexmk + pdflatex + bibtex and IEEEtran (e.g. TinyTeX or TeX Live).
# If latexmk is not on PATH, try:  export PATH="$$HOME/.local/bin:$$PATH"
MAIN = main
LATEXMK = latexmk
LATEXMK_FLAGS = -pdf -interaction=nonstopmode -file-line-error -bibtex

.PHONY: all clean distclean

all: $(MAIN).pdf

$(MAIN).pdf: $(MAIN).tex refs.bib
	$(LATEXMK) $(LATEXMK_FLAGS) $(MAIN).tex

clean:
	$(LATEXMK) -c $(MAIN).tex
	rm -f $(MAIN).bbl $(MAIN).run.xml $(MAIN).bcf

distclean: clean
	$(LATEXMK) -C $(MAIN).tex
	rm -f $(MAIN).bbl $(MAIN).run.xml $(MAIN).bcf
