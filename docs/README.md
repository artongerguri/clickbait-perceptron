# Paper and public documentation

The canonical paper is
[Perceptron-Based Text Classification for Detecting Clickbait Headlines](Perceptron-Based%20Text%20Classification%20for%20Detecting%20Clickbait%20Headlines.pdf).
[paper.tex](paper.tex) is its editable source. [paper.html](paper.html) opens the
same PDF with a short text summary; it is not a separate manually paginated
version of the paper.

The PDF uses the unmodified **IEEEtran conference class**, A4 paper and the
class's default two-column layout. IEEE recommends its conference templates
for [paper preparation](https://conferences.ieeeauthorcenter.ieee.org/write-your-paper/authoring-tools-and-templates/).
The class is maintained and distributed as [IEEEtran on CTAN](https://ctan.org/pkg/ieeetran).
No custom margins, compressed body font, or positioned footers are needed.
The paper includes an abstract, index terms, introduction, related work,
dataset, methodology, experimental protocol, results, implementation,
limitations, conclusion and numbered references.

## Build the PDF

The classifier does not require LaTeX. To rebuild the paper, install the
single-executable [Tectonic compiler](https://tectonic-typesetting.github.io/en-US/install.html)
and run this command from the repository root:

```bash
python scripts/build_paper.py
```

If the executable is outside `PATH`, provide its path. For example, with the
portable executable used for this revision:

```powershell
python scripts/build_paper.py --tectonic .venv/paper-tools/tectonic.exe
```

The build runs in a temporary directory and replaces the canonical PDF only
after compilation succeeds. Tectonic downloads required TeX packages/fonts on
first use and caches them. This revision used Tectonic 0.17.0 and IEEEtran 1.8b;
the compiler is not checked into the repository. A standard LaTeX installation
with IEEEtran, amsmath, graphicx, booktabs, cite and hyperref can also compile
`paper.tex` from `docs/` using two `pdflatex` passes, after which the output must
be copied to the canonical filename above.

Figures are read directly from `results/figures/`. When experiments change,
update the paper's tables and prose against `results/metrics.json`,
`model_comparison.csv`, the `cross_validation` section of `metrics.json`, `capitalization_robustness.csv`
and `optimization_search.json`. Rebuild and inspect every PDF page for clipped
text, table overflow, caption placement, missing references and unreadable
figures. The HTML viewer always opens that same compiled PDF, avoiding a second
paper text to keep in sync.

## Reading order

1. [Project overview and results](../README.md)
2. [Methods and experimental decisions](methodology.md)
3. [Dataset schema, provenance and cleanup](../data/README.md)
4. [Paper](Perceptron-Based%20Text%20Classification%20for%20Detecting%20Clickbait%20Headlines.pdf)
5. [Course requirement mapping and hand-in notes](submission.md)

The ignored `.private/` folder contains personal study notes. The public
documents above carry the explanations required to understand and assess the
project without those notes.
