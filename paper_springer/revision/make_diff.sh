#!/bin/bash
# Marked-up changes between the submitted manuscript (base/) and the revision (revised/): revised/diff/main_diff.pdf.
# latexdiff-so carries Algorithm::Diff itself (MiKTeX's latexdiff lacks the module here). Tabulars are diffed as whole
# blocks, because markup inside them breaks the booktabs rules; sn-jnl's \abstract and \keywords are marked as text.
#   bash paper_springer/revision/make_diff.sh
set -e
R="$(cd "$(dirname "$0")" && pwd)"
LD="${LATEXDIFF_SO:-/c/Users/Asus/AppData/Local/Programs/MiKTeX/scripts/latexdiff/latexdiff-so}"
D="$R/revised/diff"
mkdir -p "$D"
cp "$R"/revised/{sn-jnl.cls,sn-mathphys-num.bst,references.bib} "$R"/revised/Fig*.pdf "$D"/
cd "$D"
perl "$LD" --math-markup=0 --type=UNDERLINE --append-textcmd="abstract,keywords" \
    --config="PICTUREENV=(?:picture|DIFnomarkup|tabular\*?)[\w\d*@]*" "$R/base/main.tex" "$R/revised/main.tex" > main_diff.tex
pdflatex -interaction=nonstopmode main_diff.tex > /dev/null || true
bibtex main_diff > /dev/null || true
pdflatex -interaction=nonstopmode main_diff.tex > /dev/null || true
pdflatex -interaction=nonstopmode main_diff.tex > /dev/null || true
echo "errors: $(grep -c '^!' main_diff.log)"
grep -o 'Output written.*' main_diff.log
