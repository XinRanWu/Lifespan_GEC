#!/usr/bin/env python3
"""
Step 2a: Neuromaps biological & PET-receptor spatial decoding for Figure 2F & Table S5.
Fetches canonical cortical & neurotransmitter maps, transforms to fsLR-32k, parcellates onto
Glasser-360 [R_1..180, L_1..180], and runs 5,000 spin-test permutations (Vasa / Alexander-Bloch)
for both Competitive |W-| and Cooperative W+ node enrichment maps (N = 36,521).
Also exports the official Sydnor 2021 S-A axis on Glasser-360 for Figure 3D.
"""
import os, warnings
warnings.filterwarnings('ignore')
import numpy as np
import pandas as pd
import scipy.io as sio
from scipy.stats import pearsonr, spearmanr
import nibabel as nib
from neuromaps import datasets, transforms, nulls, stats as nm_stats

OUT_DIR = '/path/to/Lifespan_GEC/full_cohort_data/fig2_outputs'
STEP1_DIR = '/path/to/Lifespan_GEC/full_cohort_data/step1_extracted'
os.makedirs(OUT_DIR, exist_ok=True)

# 1. Load Glasser-360 fsLR-32k vertex labels (L: 181..360, R: 1..180)
hcp = sio.loadmat('/path/to/UKBiobank/atlas/HCPMMP_atlas_info.mat', simplify_cells=True)
g_labels = hcp['glasser2016'].astype(int)
lbl_L = g_labels[:32492]
lbl_R = g_labels[32492:]
assert lbl_R.max() == 180 and lbl_L.max() == 360

# Save temporary gifti parcellation files for neuromaps.nulls.alexander_bloch / vasa
parc_L_fp = os.path.join(OUT_DIR, 'glasser360_fslr32k_L.label.gii')
parc_R_fp = os.path.join(OUT_DIR, 'glasser360_fslr32k_R.label.gii')
for arr, fp in [(lbl_L, parc_L_fp), (lbl_R, parc_R_fp)]:
    if not os.path.exists(fp):
        img = nib.gifti.GiftiImage(darrays=[nib.gifti.GiftiDataArray(arr.astype(np.int32))])
        nib.save(img, fp)

def _extract_gii_data(obj):
    if isinstance(obj, str):
        return nib.load(obj).darrays[0].data
    if hasattr(obj, 'darrays'):
        return obj.darrays[0].data
    return np.asarray(obj)

def fslr32k_to_glasser360(fslr_tuple):
    """Parcellate (L_32k, R_32k) gifti paths, GiftiImages, or arrays onto Glasser-360 [R_1..180, L_1..180]."""
    dL = _extract_gii_data(fslr_tuple[0])
    dR = _extract_gii_data(fslr_tuple[1])
    vals = np.full(360, np.nan, dtype=np.float64)
    # R: labels 1..180 -> indices 0..179
    for roi in range(1, 181):
        v = dR[lbl_R == roi]
        v = v[np.isfinite(v)]
        if len(v): vals[roi - 1] = np.mean(v)
    # L: labels 181..360 -> indices 180..359
    for roi in range(181, 361):
        v = dL[lbl_L == roi]
        v = v[np.isfinite(v)]
        if len(v): vals[roi - 1] = np.mean(v)
    return vals

def to_fslr32k(data, space, den):
    if space == 'fsLR' and den == '32k':
        return data
    elif space == 'fsLR':
        return transforms.fslr_to_fslr(data, target_density='32k')
    elif space == 'fsaverage':
        return transforms.fsaverage_to_fslr(data, target_density='32k')
    elif space == 'MNI152':
        return transforms.mni152_to_fslr(data, fslr_density='32k')
    else:
        raise ValueError(f'Unsupported space: {space}')

# 2. Load group-average Competitive |W-| & Cooperative W+ cortical node strength (N = 36,521)
gm = np.load(os.path.join(STEP1_DIR, 'ukb_gec_group_matrices.npz'), allow_pickle=True)
G_pos = gm['GEC_comp_pos'][:360, :360].astype(np.float64)
G_neg = gm['GEC_comp_neg'][:360, :360].astype(np.float64)
comp_node = 0.5 * (G_neg.sum(axis=0) + G_neg.sum(axis=1)) / 359.0
coop_node = 0.5 * (G_pos.sum(axis=0) + G_pos.sum(axis=1)) / 359.0

# 3. Curated biological & PET-receptor annotations (fsLR-32k native or MNI152 -> fsLR-32k, zero wb_command needed)
ANNOT_SPECS = [
    # Macroscale cortical organization & physiology
    ('S-A Axis',             'Macroscale',     ('sydnor2021',      'SAaxis',       'fsLR',   '32k')),
    ('FC Gradient 1',        'Macroscale',     ('margulies2016',   'fcgradient01', 'fsLR',   '32k')),
    ('Myelin (T1w/T2w)',     'Microstructure', ('hcps1200',        'myelinmap',    'fsLR',   '32k')),
    ('Cortical Thickness',   'Microstructure', ('hcps1200',        'thickness',    'fsLR',   '32k')),
    ('Evol. Expansion',      'Evolution',      ('xu2020',          'evoexp',       'fsLR',   '32k')),
    ('CMRGlc (Metabolism)',  'Metabolism',     ('castrillon2023',  'cmrglc',       'MNI152', '3mm')),
    ('CBF (Blood Flow)',     'Metabolism',     ('satterthwaite2014','meancbf',     'MNI152', '1mm')),
    ('SV2A (Synaptic Dens.)','Microstructure', ('finnema2016',     'ucbj',         'MNI152', '1mm')),
    ('Cognition PC1',        'Function',       ('neurosynth',      'cogpc1',       'MNI152', '2mm')),
    # PET Neurotransmitter Receptors / Transporters (all MNI152 -> fsLR-32k pure Python)
    ('GABA-A',               'Receptor',       ('norgaard2021',    'flumazenil',   'MNI152', '1mm')),
    ('NMDA',                 'Receptor',       ('galovic2021',     'ge179',        'MNI152', '1mm')),
    ('mGluR5',               'Receptor',       ('smart2019',       'abp688',       'MNI152', '1mm')),
    ('5-HT1A',               'Receptor',       ('beliveau2017',    'cumi101',      'MNI152', '1mm')),
    ('5-HT2A',               'Receptor',       ('beliveau2017',    'cimbi36',      'MNI152', '1mm')),
    ('5-HTT (SERT)',         'Receptor',       ('beliveau2017',    'dasb',         'MNI152', '1mm')),
    ('D1',                   'Receptor',       ('kaller2017',      'sch23390',     'MNI152', '3mm')),
    ('D2',                   'Receptor',       ('smith2017',       'flb457',       'MNI152', '1mm')),
    ('CB1',                  'Receptor',       ('normandin2015',   'omar',         'MNI152', '1mm')),
    ('VAChT (ACh)',          'Receptor',       ('aghourian2017',   'feobv',        'MNI152', '1mm')),
    ('a4b2 (nAChR)',         'Receptor',       ('hillmer2016',     'flubatine',    'MNI152', '1mm')),
    ('MOR (Opioid)',         'Receptor',       ('turtonen2020',    'carfentanil',  'MNI152', '1mm')),
    ('NET (Noradrenaline)',  'Receptor',       ('ding2010',        'mrb',          'MNI152', '1mm')),
]

parc_df = pd.DataFrame({'roi_idx': np.arange(360), 'comp_node': comp_node, 'coop_node': coop_node})
fetched = []
for label, domain, (src, desc, space, den) in ANNOT_SPECS:
    try:
        fp = datasets.fetch_annotation(source=src, desc=desc, space=space, den=den, verbose=0)
        fslr = to_fslr32k(fp, space, den)
        v360 = fslr32k_to_glasser360(fslr)
        if np.isfinite(v360).sum() >= 340:
            parc_df[label] = v360
            fetched.append((label, domain, f'{src}:{desc}'))
            print(f'  OK: {label:22s} ({src}:{desc}, {space}-{den}) | valid={np.isfinite(v360).sum()}/360')
        else:
            print(f'  SKIP (too many NaNs): {label}')
    except Exception as ex:
        print(f'  FAIL: {label} ({src}:{desc}): {ex}')

parc_df.to_csv(os.path.join(OUT_DIR, 'glasser360_neuromaps_parcellated.csv'), index=False)

# 4. Generate 5,000 spin permutations on Glasser-360 (alexander_bloch on fsLR-32k parcellation)
# Note: neuromaps parcellation order is L (181..360) then R (1..180) or sorted unique non-zero labels!
# Let's use alexander_bloch on (parc_L_fp, parc_R_fp) with explicit verification of ordering.
print('\nGenerating 5,000 spin-test permutations (Vasa / Alexander-Bloch on fsLR-32k)...')
# Parcellated spin nulls in neuromaps order labels in L (sorted unique >0: 181..360) then R (1..180)
comp_LR = np.concatenate([comp_node[180:], comp_node[:180]])
coop_LR = np.concatenate([coop_node[180:], coop_node[:180]])
rot_comp = nulls.alexander_bloch(comp_LR, atlas='fsLR', density='32k', n_perm=5000, seed=42,
                                 parcellation=(parc_L_fp, parc_R_fp))
rot_coop = nulls.alexander_bloch(coop_LR, atlas='fsLR', density='32k', n_perm=5000, seed=42,
                                 parcellation=(parc_L_fp, parc_R_fp))

def spin_corr(x_lr, y_lr, x_nulls):
    m = np.isfinite(x_lr) & np.isfinite(y_lr)
    r_p, _ = pearsonr(x_lr[m], y_lr[m])
    r_s, _ = spearmanr(x_lr[m], y_lr[m])
    # Vectorized Pearson across 5000 spins
    Y = y_lr[m]
    Ym = Y - Y.mean()
    Y_norm = np.sqrt(np.sum(Ym * Ym))
    X = x_nulls[m, :]  # n_valid x n_perm
    # Handle any NaNs in nulls safely
    Xm = X - np.nanmean(X, axis=0, keepdims=True)
    X_norm = np.sqrt(np.nansum(Xm * Xm, axis=0))
    r_null = np.nansum(Xm * Ym[:, None], axis=0) / (X_norm * Y_norm + 1e-12)
    p_spin = (np.sum(np.abs(r_null) >= abs(r_p)) + 1.0) / (len(r_null) + 1.0)
    return float(r_p), float(r_s), float(p_spin)

def bh_fdr(pvals):
    p = np.asarray(pvals, dtype=float)
    n = len(p)
    order = np.argsort(p)
    ranked = p[order] * n / np.arange(1, n + 1)
    q = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(n)
    out[order] = np.clip(q, 0.0, 1.0)
    return out

rows = []
for label, domain, src_id in fetched:
    v = parc_df[label].to_numpy(dtype=float)
    v_lr = np.concatenate([v[180:], v[:180]])
    rc, sc, pc = spin_corr(comp_LR, v_lr, rot_comp)
    rp, sp, pp = spin_corr(coop_LR, v_lr, rot_coop)
    rows.append({
        'map_label': label, 'domain': domain, 'source': src_id,
        'r_comp': rc, 'rho_comp': sc, 'p_spin_comp': pc,
        'r_coop': rp, 'rho_coop': sp, 'p_spin_coop': pp,
        'delta_r': rc - rp,
    })

res_df = pd.DataFrame(rows)
res_df['q_spin_comp'] = bh_fdr(res_df['p_spin_comp'])
res_df['q_spin_coop'] = bh_fdr(res_df['p_spin_coop'])
res_df = res_df.sort_values('r_comp', ascending=False).reset_index(drop=True)
res_df.to_csv(os.path.join(OUT_DIR, 'table_s5_neuromaps_decoding.csv'), index=False)

print('\n=== Neuromaps Spatial Decoding Summary (5,000 Spins, BH-FDR) ===')
for _, r in res_df.iterrows():
    sc_star = '***' if r['q_spin_comp'] < 0.001 else ('**' if r['q_spin_comp'] < 0.01 else ('*' if r['q_spin_comp'] < 0.05 else ''))
    sp_star = '***' if r['q_spin_coop'] < 0.001 else ('**' if r['q_spin_coop'] < 0.01 else ('*' if r['q_spin_coop'] < 0.05 else ''))
    print(f"  {r['map_label']:22s} [{r['domain']:13s}] | Comp r={r['r_comp']:+.3f} (p={r['p_spin_comp']:.4f}, q={r['q_spin_comp']:.4f}){sc_star:3s} | Coop r={r['r_coop']:+.3f} (p={r['p_spin_coop']:.4f}){sp_star}")
