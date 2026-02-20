import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import nibabel as nib
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt

from nilearn import image, masking, plotting
from nilearn.glm.first_level import FirstLevelModel, make_first_level_design_matrix


def read_tr(bold_json_path: Path) -> float:
    with open(bold_json_path, 'r') as f:
        meta = json.load(f)
    if 'RepetitionTime' not in meta:
        raise ValueError("RepetitionTime not found in BOLD JSON")
    return float(meta['RepetitionTime'])


def compute_epi_brain_mask(func_img):
    # EPI mask from the mean EPI
    return masking.compute_epi_mask(func_img)


def compute_t1_brain_mask(t1_img):
    # T1 brain mask using nilearn's heuristic
    return masking.compute_brain_mask(t1_img)


def kmeans_t1_segmentation(t1_img, t1_brain_mask_img, n_classes=3):
    """Segment T1 within the brain mask using KMeans into n_classes.
    Returns GM, WM, CSF masks as Nifti1Image in T1 space.
    """
    t1 = t1_img.get_fdata()
    mask = t1_brain_mask_img.get_fdata().astype(bool)
    X = t1[mask].reshape(-1, 1)

    # KMeans clustering on intensities
    km = KMeans(n_clusters=n_classes, n_init=10, random_state=42)
    labels = km.fit_predict(X)
    centers = km.cluster_centers_.reshape(-1)

    # Sort clusters by mean intensity (CSF < GM < WM roughly)
    order = np.argsort(centers)
    label_map = {order[i]: i for i in range(n_classes)}
    ordered_labels = np.vectorize(label_map.get)(labels)

    seg = np.zeros_like(t1, dtype=np.uint8)
    seg[mask] = ordered_labels + 1  # 1..n_classes

    # Derive masks
    csf_mask = (seg == 1).astype(np.uint8)
    gm_mask = (seg == 2).astype(np.uint8)
    wm_mask = (seg == 3).astype(np.uint8)

    affine = t1_img.affine
    header = t1_img.header

    csf_img = nib.Nifti1Image(csf_mask, affine, header)
    gm_img  = nib.Nifti1Image(gm_mask,  affine, header)
    wm_img  = nib.Nifti1Image(wm_mask,  affine, header)
    seg_img = nib.Nifti1Image(seg,      affine, header)
    return gm_img, wm_img, csf_img, seg_img


def build_design_matrix(events_tsv, n_scans, tr, hrf_model='glover', drift=0.01):
    frame_times = np.arange(n_scans) * tr
    events = pd.read_csv(events_tsv, sep='\t')  # explicit tab

    # Standardize expected columns
    if not {'onset', 'duration', 'trial_type'}.issubset(set(events.columns)):
        raise ValueError("events.tsv must contain onset, duration, trial_type columns")

    # Ensure correct dtypes
    events['trial_type'] = events['trial_type'].astype(str).str.strip()
    events['onset'] = pd.to_numeric(events['onset'], errors='raise')
    events['duration'] = pd.to_numeric(events['duration'], errors='raise')

    design = make_first_level_design_matrix(
        frame_times=frame_times,
        events=events,
        hrf_model=hrf_model,
        drift_model='cosine',
        high_pass=drift
    )

    # Normalize design-matrix column names to strings (prevents .startswith crashes)
    design.columns = design.columns.map(str)

    return design, events


# Matches: trial_type.gain, trial_type[gain], Trial Type.gain, etc.
_TRIAL_COL_RE = re.compile(r'^trial[_ ]?type(?:[.\[])(.+?)(?:\])?$', re.IGNORECASE)

def infer_contrasts(design_columns, events_df, gain_pattern=None, neutral_pattern=None):
    """
    Build per-condition vs baseline contrasts, and an optional gain>neutral contrast.

    - Robust to non-string column names by coercing to str.
    - Detects condition columns named like 'trial_type.gain' or 'trial_type[gain]'.
    - gain_pattern and neutral_pattern are lists of tokens matched case-insensitively
      against the *condition name* (not the whole column label).
    """
    contrasts = {}

    # Coerce all design matrix column labels to strings
    str_cols = [str(c) for c in design_columns]

    # Detect condition (trial_type) columns and extract the condition name
    cond_cols = []
    cond_name_by_col = {}
    for c in str_cols:
        m = _TRIAL_COL_RE.match(c)
        if m:
            cond = m.group(1).strip()
            cond_cols.append(c)
            cond_name_by_col[c] = cond

    # 1) Per-condition vs baseline
    for c in cond_cols:
        contrasts[f"{c}_gt_baseline"] = {c: 1.0}

    # 2) Combined gain > neutral (auto or user-specified)
    if gain_pattern is None:
        gain_pattern = ['gain', 'reward', 'win']
    if neutral_pattern is None:
        neutral_pattern = ['neutral', 'no_reward', 'zero', 'baseline']

    def match_by_tokens(name: str, tokens):
        lname = name.lower()
        return any(tok.lower() in lname for tok in tokens)

    gain_cols = [c for c in cond_cols if match_by_tokens(cond_name_by_col[c], gain_pattern)]
    neutral_cols = [c for c in cond_cols if match_by_tokens(cond_name_by_col[c], neutral_pattern)]

    if len(gain_cols) > 0 and len(neutral_cols) > 0:
        vec = {c: 0.0 for c in str_cols}  # include only known DM columns
        w_gain = 1.0 / len(gain_cols)
        w_neut = 1.0 / len(neutral_cols)
        for g in gain_cols:
            vec[g] = vec.get(g, 0.0) + w_gain
        for n in neutral_cols:
            vec[n] = vec.get(n, 0.0) - w_neut
        contrasts['gain_gt_neutral_auto'] = vec

    return contrasts


def dict_to_contrast_vector(contrast_dict, design_matrix):
    # Convert a dict {col: weight} to an ordered vector matching design columns
    import numpy as _np
    cols = list(map(str, design_matrix.columns))  # ensure string labels
    vec = _np.zeros(design_matrix.shape[1])
    name_to_idx = {c: i for i, c in enumerate(cols)}
    for k, v in contrast_dict.items():
        kk = str(k)
        if kk in name_to_idx:
            vec[name_to_idx[kk]] = v
    return vec


def main():
    parser = argparse.ArgumentParser(description='MID fMRI: T1 segmentation + first-level GLM')
    parser.add_argument('--func', required=True, type=Path, help='Functional NIfTI (e.g., sub-06_task-MID_run-1_bold.nii.gz)')
    parser.add_argument('--events', required=True, type=Path, help='Events TSV (e.g., sub-06_task-MID_run-1_events.tsv)')
    parser.add_argument('--bold-json', required=True, type=Path, help='BOLD JSON metadata (must have RepetitionTime)')
    parser.add_argument('--t1', required=True, type=Path, help='T1w NIfTI (e.g., sub-06_T1w.nii.gz)')
    parser.add_argument('--outdir', required=True, type=Path, help='Output directory')
    parser.add_argument('--fwhm', type=float, default=6.0, help='Smoothing FWHM in mm (default: 6)')
    parser.add_argument('--gain-pattern', nargs='*', default=None, help='Tokens to identify gain conditions in column names')
    parser.add_argument('--neutral-pattern', nargs='*', default=None, help='Tokens to identify neutral conditions in column names')

    args = parser.parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)

    # Load images
    func_img = nib.load(str(args.func))
    t1_img = nib.load(str(args.t1))

    # Read TR and shape
    tr = read_tr(args.bold_json)
    n_scans = func_img.shape[-1]

    # Compute masks
    epi_mask = compute_epi_brain_mask(func_img)
    nib.save(epi_mask, str(args.outdir / 'epi_brain_mask.nii'))  # uncompressed

    t1_brain_mask = compute_t1_brain_mask(t1_img)
    nib.save(t1_brain_mask, str(args.outdir / 't1_brain_mask.nii'))  # uncompressed

    # T1 segmentation
    gm_img, wm_img, csf_img, seg_img = kmeans_t1_segmentation(t1_img, t1_brain_mask)
    nib.save(seg_img, str(args.outdir / 't1_segmentation_labels.nii'))  # uncompressed
    nib.save(gm_img,  str(args.outdir / 't1_gm_mask.nii'))             # uncompressed
    nib.save(wm_img,  str(args.outdir / 't1_wm_mask.nii'))             # uncompressed
    nib.save(csf_img, str(args.outdir / 't1_csf_mask.nii'))            # uncompressed

    # Resample GM to functional space and intersect with EPI mask
    gm_in_func = image.resample_to_img(gm_img, func_img, interpolation='nearest')
    gm_in_func_data = gm_in_func.get_fdata() > 0.5
    epi_mask_data = epi_mask.get_fdata() > 0.5
    intersect_mask = nib.Nifti1Image((gm_in_func_data & epi_mask_data).astype(np.uint8), func_img.affine, func_img.header)
    nib.save(intersect_mask, str(args.outdir / 'gm_in_func_space_mask.nii'))  # uncompressed

    # Smooth functional
    smoothed_func = image.smooth_img(func_img, fwhm=args.fwhm)

    # Build design matrix
    design_matrix, events_df = build_design_matrix(args.events, n_scans, tr)

    # (Optional) visualize and save the design matrix
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.imshow(design_matrix.values, aspect='auto', interpolation='nearest', cmap='viridis')
    ax.set_title('Design Matrix')
    ax.set_xlabel('Regressors')
    ax.set_ylabel('Time (scans)')
    ax.set_xticks(range(len(design_matrix.columns)))
    ax.set_xticklabels(design_matrix.columns, rotation=90, fontsize=8)
    fig.tight_layout()
    fig.savefig(args.outdir / 'design_matrix.png', dpi=150)
    plt.close(fig)

    # Fit first-level model
    fm = FirstLevelModel(
        t_r=tr,
        hrf_model='glover',
        drift_model='cosine',
        high_pass=0.01,
        mask_img=intersect_mask,
        smoothing_fwhm=None,  # already smoothed
        minimize_memory=False
    )
    fm = fm.fit(smoothed_func, events=events_df, confounds=None)

    # Build contrasts
    contrasts = infer_contrasts(list(design_matrix.columns), events_df, args.gain_pattern, args.neutral_pattern)

    # Save background image for plots
    mean_func = image.mean_img(func_img)
    nib.save(mean_func, str(args.outdir / 'mean_func.nii'))  # uncompressed

    # Try ROI analysis (Harvard-Oxford subcortical) if available
    roi_rows = []
    atlas_data = None
    try:
        from nilearn import datasets
        ho = datasets.fetch_atlas_harvard_oxford('sub-maxprob-thr25-2mm')
        atlas_img = nib.load(ho.maps)
        labels = [str(l).lower() for l in ho.labels]
        # Identify NAcc left/right by label name
        nacc_l = [i for i, name in enumerate(labels) if 'accumbens' in name and 'left' in name]
        nacc_r = [i for i, name in enumerate(labels) if 'accumbens' in name and 'right' in name]
        # Resample atlas to functional space
        atlas_in_func = image.resample_to_img(atlas_img, func_img, interpolation='nearest')
        atlas_data = atlas_in_func.get_fdata()
    except Exception as e:
        print(f"ROI atlas not available or failed to fetch ({e}). Skipping ROI summaries.")

    # Evaluate and save each contrast
    for name, cdict in contrasts.items():
        cvec = dict_to_contrast_vector(cdict, design_matrix)
        try:
            zmap = fm.compute_contrast(cvec, output_type='z_score')
            zmap_path = args.outdir / f"zmap_{name}.nii"  # uncompressed
            nib.save(zmap, str(zmap_path))
            # Plot quicklook
            try:
                display = plotting.plot_stat_map(zmap, bg_img=mean_func, threshold=3.1, title=name)
                display.savefig(args.outdir / f"zmap_{name}.png")
                display.close()
            except Exception as e:
                print(f"Plotting for {name} failed: {e}")

            # ROI means if atlas available
            if atlas_data is not None:
                # Build binary masks for NAcc L/R
                mask_l = np.isin(atlas_data, nacc_l) if 'nacc_l' in locals() and len(nacc_l) > 0 else None
                mask_r = np.isin(atlas_data, nacc_r) if 'nacc_r' in locals() and len(nacc_r) > 0 else None

                zdata = zmap.get_fdata()

                def mean_in(mask):
                    if mask is None:
                        return float('nan')
                    vals = zdata[mask]
                    vals = vals[np.isfinite(vals)]
                    return float(np.mean(vals)) if vals.size > 0 else float('nan')

                roi_rows.append({
                    'contrast': name,
                    'NAcc_left_meanZ': mean_in(mask_l),
                    'NAcc_right_meanZ': mean_in(mask_r)
                })
        except Exception as e:
            print(f"Contrast {name} failed: {e}")

    if roi_rows:
        pd.DataFrame(roi_rows).to_csv(args.outdir / 'roi_summary.csv', index=False)

    print("Analysis complete. Outputs written to:", args.outdir)


if __name__ == '__main__':
    main()