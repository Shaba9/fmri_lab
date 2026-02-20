
# Monetary Incentive Delay (MID) fMRI — Segmentation + First-Level GLM

This project analyzes a single subject/task fMRI run (e.g., `sub-06_task-MID_run-1_bold.nii.gz`) using **tissue segmentation of the T1w image** to build a gray-matter mask and a **first-level GLM** for task activation. It is designed to work with files from the OpenNeuro dataset `ds004488` (MID task), but it should also work with similarly formatted BIDS files if you provide the paths.

## Objectives
- **Platform:** Python with `nilearn`, `nibabel`, `numpy`, `scikit-learn`, and `pandas`.
- **Segmentation:** Unsupervised **KMeans (k=3)** segmentation of the **T1w** image into **GM/WM/CSF** (within a T1 brain mask), then resampled to functional space to form a **GM analysis mask**.
- **Preprocessing (lightweight):** EPI brain mask, spatial smoothing, and high-pass filtering handled by `nilearn`'s first-level model.
- **Modeling:** First-level GLM constructed from `events.tsv` and TR read from the `*_bold.json` metadata.
- **Contrasts & Outcomes:**
  - Creates a design matrix from all trial types.
  - Automatically builds **trial-type vs baseline** contrasts, and if labels suggest **reward/gain vs neutral**, it also builds a **gain>neutral** contrast.
  - Outputs **unthresholded Z-maps**, static figures, and CSV summaries. Optionally computes ROI means in **Nucleus Accumbens** if the Harvard–Oxford atlas is available.

> ⚠️ This is a minimal, reproducible pipeline for education and prototyping. For publication-quality results, consider full preprocessing (slice timing, motion correction, distortion correction, coregistration/normalization) using tools such as **fMRIPrep** or **SPM/FSL/AFNI**, then run the GLM on fully preprocessed images.

---

## File Expectations
Place the following files in the "data" folder (keep the .gz folders zipped):
Download from: `https://openneuro.org/datasets/ds004488/versions/2.0.0`

- Functional run: `sub-XX_..._bold.nii.gz`
- Events      : `sub-XX_..._events.tsv`
- BOLD JSON   : `sub-XX_..._bold.json` (must contain `RepetitionTime`)
- Anatomical  : `sub-XX_..._T1w.nii.gz`

## Quickstart

```bash
# 1) Create and activate a virtual environment (recommended)
python -m venv .venv
.venv\Scripts\activate

# 2) Install dependencies
pip install -r requirements.txt

# 3) Run the analysis (edit paths as needed)
python run.py --func data/sub-06_ses-action01_task-action_run-01_bold.nii.gz --events data/sub-06_ses-action01_task-action_run-01_events.tsv --bold-json data/sub-06_ses-action01_task-action_run-01_bold.json --t1 data/sub-06_ses-action01_run-01_T1w.nii.gz --outdir outputs/sub-06_run-1
```

Outputs will be written under the folder you set with `--outdir`.

## What You Get
- **Masks:** `epi_brain_mask.nii.gz`, `t1_brain_mask.nii.gz`, `t1_GM/WM/CSF_masks.nii.gz`, and `gm_in_func_space_mask.nii.gz`.
- **Design matrix plot:** `design_matrix.png`.
- **GLM stats:** unthresholded `Z` maps as `.nii.gz` and previews as `.png` for each contrast.
- **ROI CSV (optional):** `roi_summary.csv` with mean Z in bilateral NAcc when atlas is available.

## Notes & Tips
- If the code cannot infer a **gain vs neutral** contrast from your `events.tsv` labels, it will still produce **each trial type vs baseline**. You can supply custom patterns via `--gain-pattern` and `--neutral-pattern`.
- The pipeline uses header-based resampling for T1→EPI; for precise coregistration, preprocess externally (e.g., **fMRIPrep**), then point this script to the preprocessed outputs.

## License
MIT
