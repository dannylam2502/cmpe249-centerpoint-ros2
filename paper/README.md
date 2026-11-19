# paper/

IEEE conference-format LaTeX sources (`IEEEtran`, `conference` option) for the CMPE-249 final paper.

## Build

From this directory, with `latexmk` and `pdflatex` on `PATH` (TinyTeX users: `export PATH="$HOME/.local/bin:$PATH"`):

```bash
make
# if GNU make is not installed:
latexmk -pdf -interaction=nonstopmode -file-line-error -bibtex main.tex
```

The build does not require the vector figures in `figures/`; placeholders are substituted until those PDFs exist. See `figures/README.md` for the expected filenames.

Do not invent results. `\todo{...}` markers show where the Evaluation lead must insert frozen numbers.
