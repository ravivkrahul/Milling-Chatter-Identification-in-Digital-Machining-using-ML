# Milling Chatter Identification in Digital Machining using ML

This Repo consists of the code files required to run the 2 algorithms. Note: Complete dataset is not used for existing algorithms. EDA is done on complete dataset. To download EDA visit the Kaggle link provided.

## Files

Shared building blocks:

| File | What it does |
|---|---|
| `data_io.py` | Folder paths; loads the parameter spreadsheet, cut files, stability boundaries and the cut index |
| `features.py` | Chatter indicators from a signal: non-harmonic energy ratio, once-per-tooth spread; labels cuts from their signals |
| `physics.py` | Time-domain milling simulation (used for test cuts) and the zero-order stability boundary |

Scripts, one per part of the report:

| File | Report section | Makes |
|---|---|---|
| `eda.py` | 4. Exploratory data analysis | the six EDA figures |
| `model_partitioning.py` | 5.1 Model 1: sample partitioning | the partitioning model (can run alone) |
| `model_knn.py` | 5.2 Model 2: physics-informed KNN | the KNN model (can run alone) |
| `compare_models.py` | 5.3 Comparison | runs both models, the comparison table and figure |
| `run_all.py` | all | runs `eda.py` (if the complete database is present) and `compare_models.py` |

Also here:
- `requirements.txt`, `setup_venv.ps1` and `setup_venv.sh` (see "Requirements");
- `.gitignore`, which keeps `.venv`, caches and any downloaded datasets other than Dataset 25 out of the repository;
- `data/`, which holds only the dataset used by the models (see "Data" below);
- `figures/`, the seven plotted report figures as made by these scripts;
- `results/`, the comparison table and the test cuts of each model.

## Getting the code

```bash
git clone https://github.com/ravivkrahul/Milling-Chatter-Identification-in-Digital-Machining-using-ML.git
cd Milling-Chatter-Identification-in-Digital-Machining-using-ML
```

Or download it as a zip from the repository page (**Code → Download ZIP**). All commands below are run from this folder.

## Requirements

Python 3.10 or later, tested with 3.12. The libraries are numpy, scipy, pandas, openpyxl, matplotlib and scikit-learn, pinned in `requirements.txt` to the versions used for the report.

The easiest way is to make a virtual environment, `.venv`, in this folder with one command:

| System | Set up (once) | Then run |
|---|---|---|
| Windows (PowerShell) | `powershell -ExecutionPolicy Bypass -File setup_venv.ps1` | `.\.venv\Scripts\python.exe run_all.py` |
| macOS / Linux | `bash setup_venv.sh` | `.venv/bin/python run_all.py` |

The other commands below work the same way: use the `.venv` Python in place of `python`.

To do it by hand instead:

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows; on macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

The `.venv` folder is not included in the repository, because a virtual environment only works on the computer it was made on.

## How to run

With the included data you can run the models:

| Command | Makes | Time |
|---|---|---|
| `python compare_models.py` | `results/comparison_table.csv`, `tests_*.csv`, `figures/comparison_maps.png` | about 6 minutes |
| `python model_partitioning.py` | Model 1 alone: `results/tests_partition.csv` | about 4 minutes |
| `python model_knn.py` | Model 2 alone: `results/tests_knn.csv` | about 1 minute |
| `python run_all.py` | the same as `compare_models.py` (it skips the EDA when only Dataset 25 is present) | about 6 minutes |

### Regenerating the EDA figures (needs the complete database)

The six EDA figures in `figures/` were made by `eda.py` from the **complete database** (all 155 datasets, 41,941 cuts). The complete database is not included because it is very large: the full download is about 168 GB, of which the .mat files that `eda.py` reads are about 59 GB. **To run `eda.py` and regenerate these figures, you must first download the database yourself:**

1. Download the Digital Machining Database from Kaggle: <https://www.kaggle.com/datasets/tonylschmitz/digital-machining-database> (a free Kaggle account is needed).
2. Unzip it and copy all 155 dataset folders, `Dataset 1` to `Dataset 155`, into `data/mat/`, next to the included `Dataset 25`. Each folder must hold its cut files (`time<N>_<k>.mat`) and its `stability_boundary<N>.mat`. Only the .mat files are needed; the .h5 copies can be left out.
3. Check that the layout looks like this:
   ```
   data/mat/Dataset 1/time1_1.mat ... stability_boundary1.mat
   data/mat/Dataset 2/...
   ...
   data/mat/Dataset 155/...
   ```
4. Run one of the commands below.

If any dataset folder is missing, `eda.py` stops at once with a message saying how many are missing, and changes nothing.

| Command | Makes | Time |
|---|---|---|
| `python eda.py` | the six EDA figures | several minutes on the first run (builds `data/grid_index.csv` from all 41,941 cut files), then about 1 minute |
| `python run_all.py` | the EDA figures and the model comparison | about 7 minutes after the index exists |

## Figures and where they appear in the report

| File in `figures/` | Report section |
|---|---|
| `parameter_histograms.png` | 4. What changes and what stays fixed |
| `class_balance.png` | 4. Class balance |
| `lobes_with_grid.png` | 4. Class balance (lobe plots) |
| `stable_vs_chatter.png` | 4. What chatter looks like in the signals |
| `indicators.png` | 4. What chatter looks like in the signals |
| `noise_twins.png` | 4. Noise and sound |
| `comparison_maps.png` | 5.3 Comparison |

## Data

The data comes from the [Digital Machining Database](https://www.kaggle.com/datasets/tonylschmitz/digital-machining-database) by Tony Schmitz (Kaggle, CC BY-ND 4.0). Only the dataset used by the models is included, unmodified:

| Path | What it is | Used by |
|---|---|---|
| `data/mat/Dataset 25/` | all 226 cuts and the stability boundary of Dataset 25 | both models |
| `data/Dataset descriptions.xlsx` | the database's input spreadsheet (all 155 datasets; the models read Dataset 25's row) | both models |
| `data/partition_uniforms_seed1.csv` | 10,000 × 5 random numbers | `model_partitioning.py` (see the note below) |

`eda.py` needs the complete database, which is not included; see "Regenerating the EDA figures" for how to download it. Run with only the included data, it stops at once with a message and changes nothing.

**Random numbers.** The 10,000 random draws used for the report's partitioning run are saved in `partition_uniforms_seed1.csv`, so the report's results are reproduced exactly. Delete the file to draw fresh samples instead; the test sequence and scores will then change somewhat.

