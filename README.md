# CoDeF manuscript

Draft of an Elsevier article about the forecaster in the `TS_MoE` code repository: *CoDeF: Pattern-specialized mixture-of-experts residual diffusion for multivariate time series forecasting*. It uses the class `elsarticle` with numbered references. The compiled version is `main.pdf`.

The orange notes in the PDF mark what the authors still have to decide or supply. `\draftnotesfalse` in `main.tex` hides them, and `\linenumberstrue` switches on line numbers for review.

## Files

| Path | Content |
|---|---|
| `main.tex`, `sections/` | Manuscript source |
| `references.bib` | 93 references, all cited |
| `tables/` | Tables written by `scripts/build_tables.py`; do not edit |
| `figures/` | Plots written by `scripts/build_figures.py`, and two diagrams with their TikZ source |
| `highlights.docx` | Highlights, a separate Word file as Elsevier asks |
| `data/` | The values behind every table and plot, exported from `TS_MoE` |
| `scripts/` | Export, tables, figures and checks |

## Build

```
latexmk -pdf main.tex
```

The diagrams are compiled separately, for example `pdflatex -output-directory /tmp/diagram figures/fig_denoiser.tex`. Use a new output folder each time, because TeX prefers an old copy of the source that it finds there.

## Update the numbers

```
pip install numpy scipy matplotlib openpyxl
python scripts/export_data.py /path/to/TS_MoE
python scripts/build_tables.py
python scripts/build_figures.py
python scripts/check_numbers.py
```

`check_numbers.py` recomputes the statements in the text from `data/` and looks for them in the source. It lists each sentence that no longer matches, which helps after new experiments.

Three files in `data/` do not come from the export:

- `published_l96.csv`: values copied from the S-Mamba and TimePro papers.
- `selection_protocols.csv`: the validation-selected columns are copied from the experiment notes in `TS_MoE` (snapshot `84eb28c`). The errors of the single settings are not stored there.
- `untrained_parameters.csv`: written by `scripts/check_untrained_modules.py /path/to/TS_MoE`, which needs PyTorch.

## Open points before submission

Experiments:

1. The configurations behind the main table were chosen by test MSE. Repeat the selection by validation loss for all 48 settings, with one shared set of modules and several seeds (Sections 5.2 and 5.5).
2. The gradient shield (`base_grad_scale=0`) leaves the modules that compute the variate tokens and the summary vector untrained. Shield only the base forecast and rerun (Section 4.8).
3. The baseline errors have no logs and no stated source, and some differ strongly from published values (Appendix F). Rerun or document them. Add TimesNet and forecasters based on diffusion or mixtures of experts.
4. The reference and the variants of the ablation differ in attention heads and numerical precision, and most variants have one seed (Section 5.6).

Text:

1. Authors, affiliations, target journal, CRediT roles, funding, competing interests and the address of the code.
2. The meaning of the name CoDeF, and how the coefficients of the routing prior (Eq. 16) were chosen.
3. The declaration on generative AI and the captions of Figs. 1 and 2, which have to describe the final process.

## Elsevier

- The guide of the target journal decides on the length of the abstract (now 247 words), the number of keywords (now six) and the required statements. It has not been checked yet, because no journal has been chosen.
- Highlights: three to five bullets of at most 85 characters each, uploaded as a separate file.
- Editorial Manager cannot process subfolders, nor two files that differ only in their extension. Before uploading, put all files in one folder, adapt the paths, and leave out the TikZ sources of the diagrams.
- The declaration of competing interests is also requested as a separate form.
- A graphical abstract is optional. Elsevier does not accept one made with general-purpose AI image tools.
