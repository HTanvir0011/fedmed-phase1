#!/usr/bin/env bash
# Compile the manuscript and supplement, assemble the submission folder (package.py), then test the LaTeX zip in two
# empty folders: once with the bundled main.bbl, once rebuilding it with bibtex. Usage: bash package.sh
set -u
P="/c/RR AA/paper_springer"
tex() { for i in 1 2 3; do pdflatex -interaction=nonstopmode "$1.tex" > "$1.build.log" 2>&1; [ "$i" = 1 ] && [ "${2:-}" = bib ] && bibtex "$1" > /dev/null 2>&1; done; }
pages() { python -c "import pypdfium2 as p,sys; print(len(p.PdfDocument(sys.argv[1])))" "$1"; }
check() { echo "$1: $(grep -c '^!' "$2") errors, $(grep -c 'undefined' "$2") undefined, $(grep -c 'Overfull' "$2") overfull"; }

cd "$P/manuscript" && tex main bib && check manuscript main.log
cd "$P/supplementary" && tex supplementary && check supplement supplementary.log
python "$P/figures_src/package.py" || exit 1

for mode in bundled bibtex; do
  T="$P/_ziptest/$mode"; rm -rf "$T"; mkdir -p "$T"; cd "$T"
  python -c "import zipfile,sys; zipfile.ZipFile(sys.argv[1]).extractall('.')" "$P/submission/FedCLASP_LaTeX_source.zip"
  if [ "$mode" = bibtex ]; then rm -f main.bbl; tex main bib; else tex main; fi
  check "zip test ($mode)" main.log
  echo "  pages: $(pages main.pdf) (manuscript: $(pages "$P/manuscript/main.pdf"))"
done
rm -rf "$P/_ziptest"
