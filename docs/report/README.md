# Technical report source

The [11-page PDF](../../output/pdf/Neural_Movie_Recommendation_Technical_Report.pdf) explains the research question, chronological data protocol, retrieval and ranking models, distillation objective, evaluation, recorded results, inference experiments, reproducibility, limitations, and references.

## Build

From the repository root, in an environment with Python 3.11 or newer:

```bash
python -m pip install -r requirements-report.txt
python scripts/build_report.py
```

Report generation does not download ratings or train a model. It regenerates the three charts from the committed original and reproduced `results.json` files, then lays out the PDF and checks that it contains exactly 11 nonempty pages.

The published PDF was built with Python 3.12.14, ReportLab 4.4.9, Matplotlib 3.10.8, and pypdf 6.21.4. It embeds the available DejaVu fonts. The builder falls back to standard PDF fonts when those system fonts are unavailable; inspect the resulting layout on a different machine.

## Edit

- `content.json` contains the page titles, text, equations, tables, citations, and figure references.
- `scripts/build_report.py` controls typography, diagrams, page geometry, and layout validation.
- `scripts/build_report_figures.py` reads the two committed experiment reports and generates the PNG/SVG figures in `assets/`.
- `output/pdf/Neural_Movie_Recommendation_Technical_Report.pdf` is the final report.

Paths above are relative to the repository root, except `content.json` and `assets/`, which are in this directory. Equations use ReportLab paragraph subscripts and superscripts. Text blocks support a small set of inline paragraph tags, including bold, italics, and hyperlinks.

The builder raises an error if a page overflows; it does not silently truncate content or add a twelfth page. After substantive edits, render and inspect every page:

```bash
mkdir -p /tmp/movie-report-preview
pdftoppm -png output/pdf/Neural_Movie_Recommendation_Technical_Report.pdf \
  /tmp/movie-report-preview/page
```

The source snapshot cited by the report is `523fea614fcd6c1fd8abfec3f6da036b9f1c136e`. The PDF and its build files were added later. The original experiment artifacts remain unchanged, and the report keeps original and reproduced CPU timing results separate.
