# IEEE-Style Report

This directory contains the IEEE-style conference paper for the DNA sequence classification project.

## Files

- `DNA_Classification_Report.tex` - LaTeX source file
- `DNA_Classification_Report.pdf` - Compiled PDF (generate after training)

## Compiling the Report

### Prerequisites

Install a LaTeX distribution:
- **Windows**: MiKTeX or TeX Live
- **Mac**: MacTeX
- **Linux**: ```sudo apt-get install texlive-full```

### Compilation

```bash
cd report
pdflatex DNA_Classification_Report.tex
pdflatex DNA_Classification_Report.tex  # Run twice for references
```

Or use an online LaTeX editor like Overleaf.

## Filling in Results

After training all models (`python train_all.py`), fill in the placeholders marked with `[XX.X]` and `[INSERT ...]` using:

1. **Table 1 (Overall Performance)**: Use values from `results/metrics/model_comparison.csv`
2. **Table 2 (Per-Class)**: Use F1 scores from `results/metrics/*_metrics.json` files
3. **Figures**: Replace paths with actual generated figures from `results/figures/`
4. **Interpretations**: Add analysis based on confusion matrices and metrics

## Report Structure (4-6 pages)

- **Abstract** (~150 words): Summary of problem, methods, and key findings
- **Introduction** (~1 page): Background, motivation, research question
- **Methods** (~1.5 pages): Dataset, preprocessing, model architectures, training
- **Results** (~1.5 pages): Tables and figures with performance metrics
- **Discussion** (~1 page): Interpretation, limitations, future work
- **Conclusion** (~0.5 page): Key takeaways
- **References**: Properly formatted IEEE citations

## Tips

1. Keep figures high quality (DPI 300+)
2. Use precise language and passive voice
3. Cite related work appropriately
4. Explain biological interpretations where relevant
5. Be honest about limitations

## IEEE Format

The template uses the official IEEE conference format:
- Two-column layout
- 10pt font
- Specific section formatting
- IEEE-style citations

For more details: https://www.ieee.org/conferences/publishing/templates.html
