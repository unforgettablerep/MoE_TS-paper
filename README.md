# CoDeF manuscript

Draft of an Elsevier article about the forecaster in the `TS_MoE` code repository: *CoDeF: Pattern-specialized mixture-of-experts residual diffusion for multivariate time series forecasting*. It uses the class `elsarticle` with numbered references. The compiled version is `main.pdf`.

The orange notes in the PDF mark what the authors still have to decide or supply. `\draftnotesfalse` in `main.tex` hides them, and `\linenumberstrue` switches on line numbers for review.

## Files

| Path | Content |
|---|---|
| `main.tex`, `sections/` | Manuscript source |
| `references.bib` | 94 references, all cited, none older than 2017 |
| `reference_check.csv` | The official record of every reference (link) and the fields that agree with it |
| `tables/` | Tables written by `scripts/build_tables.py`; do not edit |
| `figures/` | Plots written by `scripts/build_figures.py`, and the two model diagrams, each as PDF and as editable Visio file (`.vsdx`) |
| `highlights.docx` | Highlights, a separate Word file as Elsevier asks |
| `data/` | The values behind every table and plot, exported from `TS_MoE` |
| `scripts/` | Export, tables, figures and checks |

## Build

```
latexmk -pdf main.tex
```

## Change the diagrams

Figs. 1 and 2 exist as `figures/fig_architecture` and `figures/fig_denoiser`. There are two ways to change them:

- In Visio: edit the `.vsdx` file and export it as PDF under the same name. All shapes and labels are native, and the page has the printed size (164.5 mm wide).
- In the script: change `scripts/build_diagrams.py` and run `python scripts/build_diagrams.py`. It needs `pdflatex` with TikZ and txfonts, and it overwrites both PDFs and both Visio files, including changes made in Visio.

Labels in the PDFs are set by LaTeX, labels in the Visio files are plain text in Times New Roman, so formulas look slightly different. LibreOffice opens the Visio files too, but draws larger arrowheads and shifts some subscripts.

## Update the numbers

```
pip install numpy scipy matplotlib openpyxl
python scripts/export_data.py /path/to/TS_MoE
python scripts/build_tables.py
python scripts/build_figures.py
python scripts/check_numbers.py
```

`check_numbers.py` recomputes the statements in the text from `data/` and looks for them in the source. It lists each sentence that no longer matches, which helps after new experiments.

`lookback.csv` is a mixture: the export replaces the rows of CoDeF with those of `output/lookback/CoDeF.tsv`, if that file exists. The rows of the other models come from separate earlier runs with the same data splits and the same error measure (one run each). `best_epoch` is the epoch with the lowest validation loss. `mse_all_windows` is the MSE of CoDeF over all test windows, while `mse` leaves out the last incomplete batch, as the test loader does.

Three files in `data/` do not come from the export:

- `published_l96.csv`: values copied from the S-Mamba and TimePro papers.
- `selection_protocols.csv`: the validation-selected columns are copied from the experiment notes in `TS_MoE` (snapshot `84eb28c`). The errors of the single settings are not stored there.
- `untrained_parameters.csv`: written by `scripts/check_untrained_modules.py /path/to/TS_MoE`, which needs PyTorch.

## References

Each entry of `references.bib` was compared with its official record on 31 December 2026: Crossref for entries with a DOI, otherwise the proceedings of PMLR, NeurIPS and ICLR, JMLR, TMLR or arXiv. `reference_check.csv` lists the links and the fields that were compared (title, authors, year and, where the record has them, volume, number and pages). Six entries are preprints for which no published version was found.

## Open points before submission

Experiments:

1. The configurations behind the main table were chosen by test MSE. Repeat the selection by validation loss for all 48 settings, with one shared set of modules and several seeds (Sections 5.2 and 5.5).
2. The gradient shield (`base_grad_scale=0`) leaves the modules that compute the variate tokens and the summary vector untrained. Shield only the base forecast and rerun (Section 4.8).
3. The baseline errors have no logs and no stated source, and some differ strongly from published values (Appendix F). Rerun or document them. Add TimeMixer, TimesNet and forecasters based on diffusion or mixtures of experts. TimeMixer is only in the look-back study, where its MSE on Weather at L=96 (0.163) is below that of the tuned CoDeF (0.168).
4. The reference and the variants of the ablation differ in attention heads and numerical precision, and most variants have one seed (Section 5.6).
5. Three controls are missing: a homogeneous denoiser of the same size, a residual branch trained by regression without diffusion, and a branch without any path between variables. They decide whether the paper can claim a benefit of specialized experts, of diffusion and of relations between variables (Section 6.4). Run them on ECL, Solar and PEMS with several seeds.
6. The timed configuration of CoDeF is an intermediate one with a higher MSE than the main table, and TimeBridge beats it in time, memory and MSE on all four tasks (Section 5.9). Time the final configurations on the A100.
7. The look-back study (Section 5.8) covers ETTm1 and Weather, with the default configurations and one run per point. ECL needs a GPU: run `bash scripts/increasing_lookback/run-lookback.sh --gpu 0 ECL CoDeF` in `TS_MoE` and then the commands above; the figure draws a panel for every dataset with complete results. On ETTm1 CoDeF is last of five models from 96 steps on. On Weather it is second or third up to 336 steps and level with the last at 720. A search by validation loss for each length would show whether this comes from the default configuration. At L=96 the baselines of this study differ from the main comparison by up to 12.3% (S-Mamba on Weather). Both should come from the same runs.

Text:

1. Authors, affiliations, target journal, CRediT roles, funding, competing interests and the address of the code.
2. The meaning of the name CoDeF, and how the coefficients of the routing prior (Eq. 16) were chosen.
3. The declaration on generative AI and the captions of Figs. 1 and 2, which have to describe the final process.
4. References from before 2017 were removed. The statistical tests, the sampler of the search and a few standard techniques are therefore cited through later papers that describe or use them. Reviewers may ask for the original sources.

## Elsevier

- The guide of the target journal decides on the length of the abstract (now 249 words), the number of keywords (now six) and the required statements. It has not been checked yet, because no journal has been chosen.
- Highlights: three to five bullets of at most 85 characters each, uploaded as a separate file.
- Editorial Manager cannot process subfolders, nor two files that differ only in their extension. Before uploading, put all files in one folder, adapt the paths, and leave out the Visio files, which have the same names as the PDFs.
- The declaration of competing interests is also requested as a separate form.
- A graphical abstract is optional. Elsevier does not accept one made with general-purpose AI image tools.
