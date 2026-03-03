import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import nibabel as nib
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt

from nilearn import image, masking, plotting
from nilearn.glm.first_level import FirstLevelModel, make_first_level_design_matrix


# -------------------- I/O --------------------
# What: Extracts TR (seconds per volume) from BIDS metadata.
# Why: The GLM must align event times to the fMRI sampling grid; a wrong TR breaks timing and statistics.
def read_tr(bold_json_path: Path) -> float:
    with open(bold_json_path, 'r') as f:
        meta = json.load(f)
    if 'RepetitionTime' not in meta:
        raise ValueError("RepetitionTime not found in BOLD JSON")
    return float(meta['RepetitionTime'])


# -------------------- Masking & Segmentation --------------------
# What:
# EPI mask: Finds brain within the functional image.
# T1 brain mask: Finds brain within high‑res anatomy.
# KMeans segmentation: Splits T1 into CSF/GM/WM and returns binary masks + a labeled map.

# Why:
# Masks restrict analysis to brain tissue, improving Signal-to-Noise Ratio.
# GM mask focuses stats where neural activation is meaningful.
# Unsupervised segmentation (K=3) is lightweight and robust for lab settings.
def compute_epi_brain_mask(func_img):
    return masking.compute_epi_mask(func_img)

def compute_t1_brain_mask(t1_img):
    return masking.compute_brain_mask(t1_img)

def kmeans_t1_segmentation(t1_img, t1_brain_mask_img, n_classes=3):
    """
    KMeans (k=3) segmentation in T1 brain mask -> CSF/GM/WM (+ labels).
    Returns (gm_img, wm_img, csf_img, seg_img).
    """
    t1 = t1_img.get_fdata()
    mask = t1_brain_mask_img.get_fdata().astype(bool)
    X = t1[mask].reshape(-1, 1)

    km = KMeans(n_clusters=n_classes, n_init=10, random_state=42)
    labels = km.fit_predict(X)
    centers = km.cluster_centers_.reshape(-1)

    # CSF < GM < WM (approx.)
    order = np.argsort(centers)
    label_map = {order[i]: i for i in range(n_classes)}
    ordered_labels = np.vectorize(label_map.get)(labels)

    seg = np.zeros_like(t1, dtype=np.uint8)
    seg[mask] = ordered_labels + 1  # 1..n_classes

    csf_mask = (seg == 1).astype(np.uint8)
    gm_mask  = (seg == 2).astype(np.uint8)
    wm_mask  = (seg == 3).astype(np.uint8)

    affine, header = t1_img.affine, t1_img.header
    return (
        nib.Nifti1Image(gm_mask,  affine, header),
        nib.Nifti1Image(wm_mask,  affine, header),
        nib.Nifti1Image(csf_mask, affine, header),
        nib.Nifti1Image(seg,      affine, header),
    )


# -------------------- Design & Diagnostics --------------------
# What:
# Builds a design matrix from events.tsv using HRF convolution and high‑pass drift (cosine basis).
# Saves unique trial types and design column names for QC; plots a heatmap.

# Why:
# The design matrix is the statistical blueprint.
# QC artifacts (misnamed columns, missing conditions, timing errors) are easy to spot before modeling.
def build_design_matrix(events_tsv, n_scans, tr, outdir: Path, hrf_model='glover', drift=0.01):
    frame_times = np.arange(n_scans) * tr
    events = pd.read_csv(events_tsv, sep='\t')

    need = {'onset', 'duration', 'trial_type'}
    if not need.issubset(events.columns):
        raise ValueError(f"events.tsv must have columns: {need}")

    # Normalize fields
    events['trial_type'] = events['trial_type'].astype(str).str.strip().str.lower()
    events['onset'] = pd.to_numeric(events['onset'], errors='raise')
    events['duration'] = pd.to_numeric(events['duration'], errors='raise')

    # Save the unique trial types for easy debugging
    uniq = sorted(events['trial_type'].unique())
    (outdir / 'unique_trial_types.txt').write_text("\n".join(uniq))

    design = make_first_level_design_matrix(
        frame_times=frame_times,
        events=events,
        hrf_model=hrf_model,
        drift_model='cosine',
        high_pass=drift
    )
    design.columns = design.columns.map(str)

    # Save the external (constructed) design matrix columns for QC
    (outdir / 'design_matrix_columns.txt').write_text("\n".join(map(str, design.columns)))
    return design, events


# -------------------- Contrast logic (robust to names like "win big") --------------------
# What:
# Auto‑builds contrasts from the internal GLM design (prevents column order mismatch).
# Uses token matching to find gain/neutral columns (e.g., “win”, “neutral”, or fallback to “loss”).
# Adds pairwise magnitude contrasts when present (e.g., win big > win small).

# Why:
# Real datasets differ in naming; this stays resilient without manual recoding.
# Ensures core MID contrasts (gain > neutral) are captured even with varied labels.
def infer_contrasts_from_internal_dm(dm, gain_tokens=None, neutral_tokens=None):
    """
    Build:
      (1) per-condition vs baseline (unit weight on each non-drift/non-constant column)
      (2) grouped gain > neutral using user tokens (works even if no "neutral"; can use loss)
    Uses the **internal** design matrix to prevent column order mismatches.
    """
    dm_cols = list(map(str, dm.columns))

    # Any column that's not a drift or a constant/intercept is treated as a condition column
    cond_cols = [
        c for c in dm_cols
        if not c.lower().startswith('drift')
        and c.lower() not in ('constant', 'intercept')
    ]

    contrasts = {}

    # 1) Per-condition vs baseline
    for c in cond_cols:
        contrasts[f"{c}_gt_baseline"] = {c: 1.0}

    # 2) Grouped gain > neutral using tokens
    if gain_tokens is None:
        gain_tokens = ['gain', 'win']  # MID datasets often use "win" for gain
    if neutral_tokens is None:
        # Allow 'loss' to act as the comparator when a classical "neutral" cue is not present
        neutral_tokens = ['neutral', 'no_reward', 'zero', 'loss']

    def match(cols, toks):
        toks = [t.lower() for t in toks]
        hits = []
        for c in cols:
            cl = c.lower()
            if any(t in cl for t in toks):
                hits.append(c)
        return hits

    gain_cols    = match(cond_cols, gain_tokens)
    neutral_cols = match(cond_cols, neutral_tokens)

    if gain_cols and neutral_cols:
        vec = {c: 0.0 for c in dm_cols}
        w_gain = 1.0 / len(gain_cols)
        w_neut = 1.0 / len(neutral_cols)
        for g in gain_cols:    vec[g] += w_gain
        for n in neutral_cols: vec[n] -= w_neut
        contrasts['gain_gt_neutral_auto'] = vec

    return contrasts


def dict_to_contrast_vector(contrast_dict, design_matrix):
    cols = list(map(str, design_matrix.columns))
    vec = np.zeros(design_matrix.shape[1])
    idx = {c: i for i, c in enumerate(cols)}
    for k, v in contrast_dict.items():
        if k in idx:
            vec[idx[k]] = v
    return vec


# -------------------- Main --------------------
# What:
# Prepares data, constructs masks, applies smoothing, builds design, and fits first‑level GLM.
# Uses GM∩EPI as the analysis mask; uses pre-smoothed data to keep modeling explicit.
# Produces the primary statistical outputs (z‑maps) and images for quick interpretation.

# Why:
# Smoothing boosts SNR & meets standard fMRI practice.
# GM∩EPI assures valid voxels and avoids non‑neural tissues.
# External design and internal design check guard against regressors drift or mismatch.
# These are the deliverables: spatial maps of where the brain differentiates conditions (e.g., gain > neutral).
def main():
    parser = argparse.ArgumentParser(description='MID fMRI: T1 segmentation + first-level GLM (robust)')
    parser.add_argument('--func', required=True, type=Path)
    parser.add_argument('--events', required=True, type=Path)
    parser.add_argument('--bold-json', required=True, type=Path)
    parser.add_argument('--t1', required=True, type=Path)
    parser.add_argument('--outdir', required=True, type=Path)
    parser.add_argument('--fwhm', type=float, default=6.0)
    parser.add_argument('--gain-pattern', nargs='*', default=None,
                        help='Tokens for gain-like conditions (e.g., "win", "win big", "reward")')
    parser.add_argument('--neutral-pattern', nargs='*', default=None,
                        help='Tokens for neutral-like conditions; you can pass "loss" terms if no neutral is present')

    args = parser.parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)

    # Load images & TR
    func_img = nib.load(str(args.func))
    t1_img   = nib.load(str(args.t1))
    tr = read_tr(args.bold_json)
    n_scans = func_img.shape[-1]

    # Masks & segmentation
    epi_mask = compute_epi_brain_mask(func_img)
    nib.save(epi_mask, str(args.outdir / 'epi_brain_mask.nii.gz'))

    t1_brain_mask = compute_t1_brain_mask(t1_img)
    nib.save(t1_brain_mask, str(args.outdir / 't1_brain_mask.nii.gz'))

    gm_img, wm_img, csf_img, seg_img = kmeans_t1_segmentation(t1_img, t1_brain_mask)
    nib.save(seg_img, str(args.outdir / 't1_segmentation_labels.nii.gz'))
    nib.save(gm_img,  str(args.outdir / 't1_gm_mask.nii.gz'))
    nib.save(wm_img,  str(args.outdir / 't1_wm_mask.nii.gz'))
    nib.save(csf_img, str(args.outdir / 't1_csf_mask.nii.gz'))

    # GM->EPI + intersect with EPI mask
    gm_in_func = image.resample_to_img(gm_img, func_img, interpolation='nearest')
    intersect_mask = nib.Nifti1Image(
        ((gm_in_func.get_fdata() > 0.5) & (epi_mask.get_fdata() > 0.5)).astype(np.uint8),
        func_img.affine, func_img.header
    )
    nib.save(intersect_mask, str(args.outdir / 'gm_in_func_space_mask.nii.gz'))

    # Smooth EPI (analysis uses the smoothed data, masking with GM∩EPI)
    smoothed_func = image.smooth_img(func_img, fwhm=args.fwhm)

    # External design (for QC only)
    ext_design, events_df = build_design_matrix(args.events, n_scans, tr, args.outdir)

    # Plot design matrix for QC
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.imshow(ext_design.values, aspect='auto', interpolation='nearest', cmap='viridis')
    ax.set_title('Design Matrix (QC)')
    ax.set_xlabel('Regressors')
    ax.set_ylabel('Time (scans)')
    ax.set_xticks(range(len(ext_design.columns)))
    ax.set_xticklabels(ext_design.columns, rotation=90, fontsize=8)
    fig.tight_layout()
    fig.savefig(args.outdir / 'design_matrix.png', dpi=150)
    plt.close(fig)

    # Fit model
    fm = FirstLevelModel(
        t_r=tr,
        hrf_model='glover',
        drift_model='cosine',
        high_pass=0.01,
        mask_img=intersect_mask,
        smoothing_fwhm=None,  # already smoothed above
        minimize_memory=False
    ).fit(smoothed_func, events=events_df, confounds=None)

    # Use the **internal** design matrix for contrast construction
    internal_dm = fm.design_matrices_[0]
    (args.outdir / 'internal_design_matrix_columns.txt').write_text("\n".join(map(str, internal_dm.columns)))

    # Build contrasts
    contrasts = infer_contrasts_from_internal_dm(
        internal_dm,
        gain_tokens=args.gain_pattern,
        neutral_tokens=args.neutral_pattern
    )

    # (Optional) Add explicit pairwise magnitude contrasts if those columns exist
    dm_cols = list(map(str, internal_dm.columns))
    def add_pairwise(name, a, b):
        if a in dm_cols and b in dm_cols:
            contrasts[name] = {a: 1.0, b: -1.0}

    add_pairwise('win_big_gt_win_small',  'win big',  'win small')
    add_pairwise('loss_big_gt_loss_small','loss big', 'loss small')

    # Save which contrasts we found
    (args.outdir / 'contrasts_found.txt').write_text("\n".join(contrasts.keys()))
    print("Contrasts found:", list(contrasts.keys()))

    # Background image for plots
    mean_func = image.mean_img(func_img)
    nib.save(mean_func, str(args.outdir / 'mean_func.nii.gz'))

    # Optional ROI (Harvard–Oxford subcortical) for NAcc
    roi_rows, atlas_data, nacc_l, nacc_r = [], None, [], []
    try:
        from nilearn import datasets
        ho = datasets.fetch_atlas_harvard_oxford('sub-maxprob-thr25-2mm')
        atlas_img = nib.load(ho.maps)
        labels = [str(l).lower() for l in ho.labels]
        nacc_l = [i for i, name in enumerate(labels) if 'accumbens' in name and 'left' in name]
        nacc_r = [i for i, name in enumerate(labels) if 'accumbens' in name and 'right' in name]
        atlas_in_func = image.resample_to_img(atlas_img, func_img, interpolation='nearest')
        atlas_data = atlas_in_func.get_fdata()
    except Exception as e:
        print(f"ROI atlas not available or failed to fetch ({e}). Skipping ROI summaries.")

    # Compute & save Z-maps
    if not contrasts:
        print("No contrasts were detected. Check the text files in your output folder "
              "(unique_trial_types.txt, internal_design_matrix_columns.txt, contrasts_found.txt).")

    for name, cdict in contrasts.items():
        cvec = dict_to_contrast_vector(cdict, internal_dm)
        try:
            zmap = fm.compute_contrast(cvec, output_type='z_score')
            nib.save(zmap, str(args.outdir / f"zmap_{name}.nii.gz"))
            try:
                display = plotting.plot_stat_map(zmap, bg_img=mean_func, threshold=3.1, title=name)
                display.savefig(args.outdir / f"zmap_{name}.png")
                display.close()
            except Exception as e:
                print(f"Plotting for {name} failed: {e}")

            # ROI means if atlas available
            if atlas_data is not None:
                zdata = zmap.get_fdata()
                def mean_in(label_ids):
                    if not label_ids:
                        return float('nan')
                    m = np.isin(atlas_data, label_ids)
                    vals = zdata[m]
                    vals = vals[np.isfinite(vals)]
                    return float(np.mean(vals)) if vals.size > 0 else float('nan')
                roi_rows.append({
                    'contrast': name,
                    'NAcc_left_meanZ':  mean_in(nacc_l),
                    'NAcc_right_meanZ': mean_in(nacc_r)
                })
        except Exception as e:
            print(f"Contrast {name} failed: {e}")

    if roi_rows:
        pd.DataFrame(roi_rows).to_csv(args.outdir / 'roi_summary.csv', index=False)

    print("Analysis complete. Outputs written to:", args.outdir)


if __name__ == '__main__':
    main()