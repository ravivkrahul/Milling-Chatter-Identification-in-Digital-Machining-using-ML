"""Make every code-generated figure and table in the report.

Same as running, in order:  python eda.py,  python compare_models.py
eda.py needs the complete database in data/mat/; if only Dataset 25 is there
(as shipped), the exploratory figures are skipped and only the models are run.
"""
import time

import compare_models
import eda
from data_io import MAT

if __name__ == "__main__":
    t0 = time.time()
    n_sets = sum(1 for p in MAT.glob("Dataset *") if p.is_dir())
    if n_sets > 1:
        print("Exploratory figures...")
        eda.main()
    else:
        print("Skipping the exploratory figures: they need the complete database in data/mat/.")
    print("Model comparison...")
    compare_models.main()
    print(f"Done in {time.time() - t0:.0f} s. Figures in figures/, tables in results/.")
