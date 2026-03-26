# Code for "Lightweight Models for Edge-based Passive Acoustic Monitoring of Pollinators"

## Data

Data is stored in `.dat` files in a dictionary format and should be placed in the `data` directory. Use `gnezdilnice_utils.py` to inspect the contents.

## Scripts

The codebase is written in Python and was developed with `Python 3.8.16`. Package versions are listed in `requirements.txt`.

For reproducibility, we mainly use a Singularity/Apptainer environment built from `environment.def`. The definition file installs Python via `pyenv`, creates a virtual environment, and sets up the required packages including GPU-enabled PyTorch.

## Models and results

Because the trained models and experiment outputs contain many files, they are provided on Zenodo as a `.zip` archive.

Result directory names are generated automatically from the experiment settings. Each run is stored under a `seed_data_<n>` subdirectory.

Each `seed_data_<n>` directory contains trained models (`.pth`) and result files such as CSVs, plots, and `performance.pkl`. Files ending with `*_full.pth` store the full model, while the others store weights only.

## Reproduce the results

To reproduce the main experiments in the paper, run:

```bash
bash run_code_final.sh
```

## License

- Code is licensed under the [MIT License](LICENSE).  
- Data is licensed under the [Creative Commons Attribution 4.0 International License (CC BY 4.0)](data/LICENSE-CC-BY-4.0)

## Citing this work

Zenodo DOI: [DOI](https://doi.org/10.5281/zenodo.18778585)

If you use this data and/or code in your work, please cite the accompanying paper: -->