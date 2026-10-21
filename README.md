# PDE4D isoform model of cAMP signalling in SH-SY5Y cells

Code for: Skorupska, I., et al. *[title]*. [journal], [year]. DOI: [DOI placeholder]

An ordinary differential equation model of cAMP, PKA, ERK and CREB signalling in which the nine PDE4D isoforms and their inhibition by Gebr-32a are represented individually.

## Files

- `camp_model.py`: the model equations
- `model_parameters.xlsx`: literature parameters (Table S1) and initial conditions (Table S2)
- `fit_model.py`: fits the model to the 3 µM Gebr-32a data
- `sensitivity_analysis.py`: Sobol sensitivity analysis of the fitted model
- `make_figures.py`: makes the model figures of the paper
- `structural_identifiability.jl`: structural identifiability analysis (Table S3)
- `paper_results/`: the fitted parameters and sensitivity indices reported in the paper

## Installation

```
pip install -r requirements.txt
```

The identifiability analysis needs Julia with the StructuralIdentifiability package:

```
julia -e 'using Pkg; Pkg.add("StructuralIdentifiability")'
```

## Reproducing the figures of the paper

The fitted parameters and sensitivity indices from the paper are included in `paper_results/`, so the figures can be made without rerunning the fit or the sensitivity analysis. Put all files in one folder, open a terminal in that folder and run:

```
python make_figures.py
python sensitivity_analysis.py
```

This takes a few minutes. Both scripts have `use_paper_results = True` at the top, which makes them read from `paper_results/`.

## Running everything yourself

To refit the model and redo the analysis, set `use_paper_results = False` at the top of `make_figures.py` and `sensitivity_analysis.py`, then run:

```
python fit_model.py
python sensitivity_analysis.py
python make_figures.py
julia structural_identifiability.jl
```

The fit takes many hours. It saves the best parameters after every generation, so you can follow its progress, and the figures can already be made from this checkpoint while it runs. The sensitivity analysis runs the model 55,296 times; it can be stopped and restarted and continues where it left off.

On Windows, run the Python scripts from a terminal rather than inside an IDE, because they use several processor cores.

## Results

Everything is written to a `results` folder:

- `results/best_params.json`: the fitted parameters (only when you run the fit yourself)
- `results/figures/`: the model figures, named after their number in the paper (Figure_2.png, Figure_S12.png, ...)
- `results/sensitivity/`: Figure_6.png and Figure_S13.png, and the Sobol indices when you run the analysis yourself

## Contact

[name, email]
