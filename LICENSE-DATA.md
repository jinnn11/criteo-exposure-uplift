# Data license notice

The dataset used here is the **Criteo Uplift Prediction Dataset v2.1** by Criteo AI Lab, distributed at <https://huggingface.co/datasets/criteo/criteo-uplift> under the **Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International** license (CC BY-NC-SA 4.0, <https://creativecommons.org/licenses/by-nc-sa/4.0/>). The Hugging Face card metadata and the "Criteo Data Terms of Use" on the dataset's landing page both give CC BY-NC-SA 4.0. The 2021 paper's datasheet says CC BY-SA 4.0; this repository follows the stricter terms.

- The raw file is **not** redistributed here. `data/` is git-ignored; `scripts/download_data.sh` fetches the file from Criteo's own Hugging Face copy and checks its SHA-256.
- Results derived from the dataset (`results/*.json`, `figures/`, `docs/data/*.json`) are adapted material and are shared under **CC BY-NC-SA 4.0**, for non-commercial use only, with attribution to Criteo AI Lab.
- The code in this repository is licensed separately under the MIT license (`LICENSE`).

Attribution:

- Diemert, E., Betlei, A., Renaudin, C., Amini, M.-R. (2018). *A Large Scale Benchmark for Uplift Modeling.* AdKDD & TargetAd Workshop, KDD.
- Diemert, E., Betlei, A., Renaudin, C., Amini, M.-R., Gregoir, T., Rahier, T. (2021). *A Large Scale Benchmark for Individual Treatment Effect Prediction and Uplift Modeling.* arXiv:2111.10106.

Results in this repository are relative comparisons on Criteo's released, subsampled data. Absolute rates in the released file are not Criteo's real-world rates.
