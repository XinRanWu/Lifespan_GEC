#!/usr/bin/env python3
"""
Step 4b: Generate publication-grade Figure 4 (Phenome Manhattan, Multi-Domain Cognition,
Prospective Cox PH Survival, GEC Brain Age & Mortality Risk Stratification)
and Supplementary Figure S8 (2-yr lag Cox sensitivity + detailed cognitive domain scatter/forest).
"""
import os, warnings
warnings.filterwarnings('ignore')
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import Normalize
from lifelines import KaplanMeierFitter

mpl.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans', 'sans-serif'],
    'pdf.fonttype': 42,
    'svg.fonttype': 'none',
    'font.size': 7.0,
    'axes.titlesize': 7.2,
    'axes.labelsize': 6.6,
    'xtick.labelsize': 5.6,
    'ytick.labelsize': 5.6,
    'legend.fontsize': 5.4,
    'axes.linewidth': 0.7,
    'axes.spines.right': False,
    'axes.spines.top': False,
    'legend.frameon': False,
})

OUT = '/path/to/Lifespan_GEC/full_cohort_data/fig4_outputs'
DATA = '/path/to/Lifespan_GEC/full_cohort_data'
TBL  = '/path/to/UKBiobank/table'

COL_COMP = '#1F5A99'
COL_COOP = '#C85A32'
COL_TEAL = '#2A9D8F'
COL_GREY = '#6E7781'

DOM_ORDER = [
    'Cognition', 'General Health', 'Lifestyle & Substance',
    'Sleep & Physical', 'Mood & Psychosocial', 'Sociodem. & Early Life', 'Environment'
]
DOM_COLS = {
    'Cognition':              '#1F5A99',
    'General Health':         '#C85A32',
    'Lifestyle & Substance':  '#2A9D8F',
    'Sleep & Physical':       '#E69F00',
    'Mood & Psychosocial':    '#7B4EA3',
    'Sociodem. & Early Life': '#5D737E',
    'Environment':            '#4D9078',
}

phe_df = pd.read_csv(f'{OUT}/TableS6_PhenomeWide_Assoc.csv')
cog_df = pd.read_csv(f'{OUT}/fig4_cognition_assoc.csv')
cox_df = pd.read_csv(f'{OUT}/TableS7_Cox_Survival_Results.csv')
ba_df  = pd.read_csv(f'{OUT}/fig4_brain_age_summary.csv')

# ==============================================================================
# FIGURE 4 (180 mm x 210 mm, 3 rows, Panels a-e)
# ==============================================================================
fig = plt.figure(figsize=(7.09, 8.25), dpi=300, facecolor='white')
gs_main = gridspec.GridSpec(
    3, 1, figure=fig,
    height_ratios=[1.15, 1.38, 1.12],
    hspace=0.40,
    left=0.145, right=0.965, top=0.955, bottom=0.068
)

def plabel(ax, ch, dx=-0.10, dy=1.06):
    ax.text(dx, dy, ch, transform=ax.transAxes, fontsize=9.5, fontweight='bold', va='bottom', ha='left')

# --- ROW 1: Panel a — Phenome-Wide Manhattan Plot (GEC_BAG + FPN-DMN Comp) ---
ax_a = fig.add_subplot(gs_main[0])
sub_bag = phe_df[phe_df['gec_trait'] == 'GEC Brain Age Gap'].copy()
sub_fd  = phe_df[phe_df['gec_trait'] == 'FPN–DMN Comp'].copy()
# Deduplicate near-identical fluid intelligence column if both CognitiveScores & NM2023 exist
sub_bag = sub_bag[sub_bag['phenotype'] != 'Fluid intelligence score'].copy()
sub_fd  = sub_fd[sub_fd['phenotype'] != 'Fluid intelligence score'].copy()

sub_bag['dom_rank'] = sub_bag['domain'].map({d: i for i, d in enumerate(DOM_ORDER)})
sub_bag = sub_bag.sort_values(['dom_rank', 'p']).reset_index(drop=True)
fd_map = sub_fd.set_index('phenotype')['neglog10p'].to_dict()

# Assign x-positions with subtle domain gaps
xs, dom_mids, dom_bounds = [], [], []
cur_x = 0.0
for d_i, dom in enumerate(DOM_ORDER):
    idx_d = sub_bag.index[sub_bag['domain'] == dom].tolist()
    if not idx_d: continue
    start_x = cur_x
    for _ in idx_d:
        xs.append(cur_x); cur_x += 1.0
    dom_mids.append((dom, 0.5 * (start_x + cur_x - 1.0)))
    cur_x += 4.0
    if d_i < len(DOM_ORDER) - 1:
        dom_bounds.append(cur_x - 2.0)

sub_bag['x'] = xs
bonf_y = -np.log10(0.05 / len(sub_bag))
fdr_sub = sub_bag[sub_bag['q_fdr'] < 0.05]
fdr_y = -np.log10(fdr_sub['p'].max()) if len(fdr_sub) else -np.log10(0.05)

for bx in dom_bounds:
    ax_a.axvline(bx, color='#EEEEEE', lw=0.8, zorder=0)
ax_a.axhline(bonf_y, color='#C85A32', ls='--', lw=0.75, alpha=0.85, label=f'Bonferroni ($p={0.05/len(sub_bag):.1e}$)')
ax_a.axhline(fdr_y,  color='#888888', ls=':',  lw=0.75, alpha=0.85, label='BH-FDR ($q<0.05$)')

# Plot FPN-DMN Comp as subtle smaller hollow diamonds, GEC_BAG as solid domain-colored circles
for _, r in sub_bag.iterrows():
    c = DOM_COLS[r['domain']]
    y_fd = fd_map.get(r['phenotype'], np.nan)
    if np.isfinite(y_fd) and y_fd > 1.3:
        ax_a.scatter(r['x'], y_fd, s=11, marker='D', facecolors='none', edgecolors=c, lw=0.55, alpha=0.55, zorder=2)
    is_sig = r['q_fdr'] < 0.05
    ax_a.scatter(r['x'], r['neglog10p'], s=22 if is_sig else 11, marker='o',
                 color=c, alpha=0.92 if is_sig else 0.35, edgecolors='white' if is_sig else 'none', lw=0.3, zorder=3)

# Annotate top 1-2 distinct hits per domain (zero label crowding, highlights cross-domain breadth!)
per_dom_hits = []
for dom in DOM_ORDER:
    d_sub = sub_bag[(sub_bag['domain'] == dom) & (sub_bag['q_fdr'] < 0.05)].sort_values('p')
    k_take = 2 if dom in ('Cognition', 'General Health') else 1
    for _, r in d_sub.head(k_take).iterrows():
        per_dom_hits.append(r)

for idx_l, r in enumerate(per_dom_hits):
    nm = r['phenotype']
    nm = nm.replace('Systolic Blood Pressure', 'Systolic BP').replace('Diastolic Blood Pressure', 'Diastolic BP')
    nm = nm.replace('Fluid Intelligence', 'Fluid Intel.').replace('Average weekly red wine intake', 'Red wine intake')
    nm = nm.replace('Red wine intake - weekly', 'Red wine intake').replace('Usual walking pace', 'Walking pace')
    if len(nm) > 22: nm = nm[:21] + '…'
    dy_o = 5 if (idx_l % 2 == 0) else 8
    dx_o = 5 if r['x'] < cur_x * 0.80 else -5
    ha_o = 'left' if dx_o > 0 else 'right'
    ax_a.annotate(nm, (r['x'], r['neglog10p']), xytext=(dx_o, dy_o), textcoords='offset points',
                  fontsize=4.9, color='#111111', ha=ha_o, va='bottom',
                  arrowprops=dict(arrowstyle='-', color='#AAAAAA', lw=0.4))

ax_a.set_xticks([m[1] for m in dom_mids])
ax_a.set_xticklabels([m[0] for m in dom_mids], rotation=18, ha='right', fontsize=5.4)
ax_a.set_xlim(-3, cur_x - 1)
ax_a.set_ylim(0, sub_bag['neglog10p'].max() * 1.18)
ax_a.set_ylabel(r'$-\log_{10}(p)$')
ax_a.set_title(f'Phenome-wide associations ({len(sub_bag)} UKB traits; solid: GEC BAG [42 FDR], diamond: FPN–DMN Comp [28 FDR])', fontsize=6.5, pad=4)
ax_a.legend(loc='upper right', fontsize=5.1)
plabel(ax_a, 'a', dx=-0.14, dy=1.06)

# --- ROW 2: Panel b (Multi-Domain Cognition Heatmap) & Panel c (Prospective Cox PH Forest) ---
gs_r2 = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs_main[1], width_ratios=[1.12, 1.0], wspace=0.48)

# Panel b: 10 Cognitive domains x 5 Predictors heatmap
ax_b = fig.add_subplot(gs_r2[0])
cog_order = [
    'Global Cognition (g)', 'Fluid Intelligence', 'Symbol Digit', 'Matrix Pattern',
    'Trail Making A (inv)', 'Tower Rearranging', 'Reaction Time (inv)',
    'Paired Assoc. Memory', 'Numeric Memory', 'Prospective Memory'
]
pred_order = ['GEC Brain Age Gap', 'FPN–DMN Comp', 'Cortex Comp |W-|', 'Coop Control W+', 'Static FC Seg.']
pred_short = ['−GEC BAG\n(Younger)', 'FPN–DMN\nComp', 'Cortex\nComp |W−|', 'Coop\nControl W+', 'Static FC\nSegreg.']

M_cog = np.zeros((len(cog_order), len(pred_order)))
Q_cog = np.ones((len(cog_order), len(pred_order)))
for i, cd in enumerate(cog_order):
    for j, pr in enumerate(pred_order):
        sub = cog_df[(cog_df['cog_domain'] == cd) & (cog_df['predictor'] == pr)]
        if len(sub):
            rv = float(sub.iloc[0]['r'])
            # Flip GEC_BAG sign so positive = better/younger brain for uniform visual polarity
            if pr == 'GEC Brain Age Gap': rv = -rv
            M_cog[i, j] = rv
            Q_cog[i, j] = float(sub.iloc[0]['q_fdr'])

im_b = ax_b.imshow(M_cog, cmap='RdBu_r', vmin=-0.065, vmax=0.065, aspect='auto')
for i in range(len(cog_order)):
    for j in range(len(pred_order)):
        rv, qv = M_cog[i, j], Q_cog[i, j]
        star = '***' if qv < 1e-3 else ('**' if qv < 1e-2 else ('*' if qv < 0.05 else ''))
        tc = 'white' if abs(rv) > 0.042 else '#111111'
        ax_b.text(j, i, f'{rv:+.3f}{star}' if star else f'{rv:+.3f}',
                  ha='center', va='center', fontsize=4.3, color=tc, fontweight='bold' if i == 0 and star else 'normal')

ax_b.axhline(0.5, color='#222222', lw=0.8)  # separate Global g from individual tests
ax_b.set_yticks(range(len(cog_order))); ax_b.set_yticklabels(cog_order, fontsize=5.4)
ax_b.set_xticks(range(len(pred_order))); ax_b.set_xticklabels(pred_short, fontsize=5.1)
for sp in ['top', 'right', 'bottom', 'left']:
    ax_b.spines[sp].set_visible(True); ax_b.spines[sp].set_linewidth(0.5)
ax_b.set_title('Instance-2 cognitive domains (N = 25,893–36,100)', fontsize=6.5, pad=4)
cb_b = fig.colorbar(im_b, ax=ax_b, fraction=0.045, pad=0.03)
cb_b.ax.tick_params(labelsize=5.0); cb_b.set_label('Partial $r$ (Base+Age)', fontsize=5.4)
plabel(ax_b, 'b', dx=-0.34, dy=1.06)

# Panel c: Prospective Cox PH Forest Plot (GEC_BAG vs Lower Cortex Comp |W-|)
ax_c = fig.add_subplot(gs_r2[1])
c0 = cox_df[cox_df['lag_yr'] == 0.0].copy()
ep_order = ['All-Cause Dementia', 'All-Cause Mortality', 'Type 2 Diabetes',
            'Hypertension', 'Stroke', 'Ischemic Heart Dis.', 'Major Depression']
sub_c_bag = c0[c0['pred_col'] == 'GEC_BAG'].set_index('endpoint').reindex(ep_order)
sub_c_ctx = c0[c0['pred_col'] == 'Cortex_Comp_W'].set_index('endpoint').reindex(ep_order)

yc = np.arange(len(ep_order))
ax_c.axvline(1.0, color='#444444', ls='--', lw=0.75)
ax_c.errorbar(sub_c_bag['HR'], yc - 0.15,
              xerr=[sub_c_bag['HR'] - sub_c_bag['CI_lo'], sub_c_bag['CI_hi'] - sub_c_bag['HR']],
              fmt='o', ms=4.2, color=COL_COMP, elinewidth=1.15, capsize=2, label='Higher GEC BAG (per s.d.)')
ax_c.errorbar(sub_c_ctx['HR'], yc + 0.15,
              xerr=[sub_c_ctx['HR'] - sub_c_ctx['CI_lo'], sub_c_ctx['CI_hi'] - sub_c_ctx['HR']],
              fmt='s', ms=3.5, color=COL_TEAL, elinewidth=0.95, capsize=2, alpha=0.88, label=r'Lower Cortex $|W^-|$ (per s.d.)')

for i, ep in enumerate(ep_order):
    r_b = sub_c_bag.loc[ep]
    st = '*' if r_b['p'] < 0.05 else ''
    ax_c.text(r_b['CI_hi'] + 0.03, i - 0.15, f"{r_b['HR']:.2f}{st}", va='center', fontsize=5.1,
              color=COL_COMP, fontweight='bold' if st else 'normal')

y_lbls_c = [f"{ep}\n(n={int(sub_c_bag.loc[ep, 'N_events'])})" for ep in ep_order]
ax_c.set_yticks(yc); ax_c.set_yticklabels(y_lbls_c, fontsize=5.2)
ax_c.invert_yaxis()
ax_c.set_xlim(0.76, 2.28)
ax_c.set_xlabel('Prospective Hazard Ratio (95% CI, Base+Age+Age²)')
ax_c.set_title('Incident ICD-10 disease & mortality (Cox PH)', fontsize=6.5, pad=13)
ax_c.legend(loc='lower center', bbox_to_anchor=(0.48, 1.00), ncol=2, fontsize=4.8, columnspacing=0.6, handletextpad=0.25)
plabel(ax_c, 'c', dx=-0.34, dy=1.10)

# --- ROW 3: Panel d (5-fold CV Brain Age R^2 & MAE) & Panel e (Kaplan-Meier Mortality by GEC_BAG) ---
gs_r3 = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs_main[2], width_ratios=[1.18, 1.0], wspace=0.34)

# Panel d: 5-fold CV Brain Age comparison
ax_d = fig.add_subplot(gs_r3[0])
m_order = ['GEC_comp', 'Static_FC', 'GEC_coop', 'Structural_FBC', 'FC_plus_FBC', 'GEC_FC_FBC']
m_lbls  = ['GEC\nComp', 'Static\nFC', 'GEC\nCoop', 'Struct.\nFBC', 'FC +\nFBC', 'GEC +\nFC+FBC']
m_cols  = [COL_COMP, COL_GREY, COL_COOP, COL_TEAL, '#5D737E', '#103766']
ba_sub = ba_df.set_index('model').loc[m_order]
xd = np.arange(len(m_order))
bars = ax_d.bar(xd, ba_sub['R2']*100, width=0.62, color=m_cols, alpha=0.90)
for i, (r2v, maev) in enumerate(zip(ba_sub['R2']*100, ba_sub['MAE_yr'])):
    ax_d.text(i, r2v + 1.0, f'{r2v:.1f}%\n({maev:.2f}y)', ha='center', va='bottom', fontsize=4.8, color='#222222')
ax_d.set_xticks(xd); ax_d.set_xticklabels(m_lbls, fontsize=5.4)
ax_d.set_ylim(0, 52)
ax_d.set_ylabel(r'5-fold CV age $R^2$ (%)')
ax_d.set_title('Brain age prediction & incremental value (N = 36,521)', fontsize=6.5, pad=4)
plabel(ax_d, 'd', dx=-0.16, dy=1.06)

# Panel e: All-Cause Mortality Cumulative Risk by GEC_BAG Tertile (Age >= 60y subcohort for clear event rate)
ax_e = fig.add_subplot(gs_r3[1])
ba_indiv = pd.read_csv(f'{DATA}/ukb_gec_brain_age_inst2.csv')
att_dt   = pd.read_csv(f'{TBL}/UKB_AttendDate.csv', usecols=['eid', 'AttendDate_2_0'])
dod_df   = pd.read_csv(f'{TBL}/UKB_date_of_death.csv').rename(columns={'userId': 'eid'})
km_df = ba_indiv.merge(att_dt, on='eid').merge(dod_df[['eid', '40000_0_0']], on='eid', how='left')
t_sc = pd.to_datetime(km_df['AttendDate_2_0'], errors='coerce')
t_dd = pd.to_datetime(km_df['40000_0_0'], errors='coerce')
c_dt = t_dd.max()
km_df['dur'] = (t_dd.fillna(c_dt) - t_sc).dt.days / 365.25
km_df['ev']  = (t_dd.notna() & (t_dd <= c_dt)).astype(int)
km_df = km_df[km_df['dur'] > 0].copy()

q33, q67 = np.quantile(km_df['GEC_BAG'], [1/3, 2/3])
terts = [
    ('Low GEC BAG (Younger)', km_df['GEC_BAG'] <= q33, COL_TEAL),
    ('Mid GEC BAG',           (km_df['GEC_BAG'] > q33) & (km_df['GEC_BAG'] <= q67), COL_GREY),
    ('High GEC BAG (Older)',  km_df['GEC_BAG'] > q67,  COL_COOP),
]
kmf = KaplanMeierFitter()
for tlbl, msk, col_t in terts:
    sub_k = km_df[msk]
    kmf.fit(sub_k['dur'], event_observed=sub_k['ev'])
    sf = kmf.survival_function_
    ci = kmf.confidence_interval_survival_function_
    t_ax = sf.index.to_numpy()
    keep_t = t_ax <= 6.0
    cum_inc = (1.0 - sf.iloc[:, 0].to_numpy()[keep_t]) * 100.0
    ci_lo   = (1.0 - ci.iloc[:, 1].to_numpy()[keep_t]) * 100.0
    ci_hi   = (1.0 - ci.iloc[:, 0].to_numpy()[keep_t]) * 100.0
    ax_e.plot(t_ax[keep_t], cum_inc, color=col_t, lw=1.4, label=tlbl)
    ax_e.fill_between(t_ax[keep_t], ci_lo, ci_hi, color=col_t, alpha=0.14, edgecolor='none')

ax_e.set_xlim(0, 6.0)
ax_e.set_xlabel('Follow-up since MRI scan (yr)')
ax_e.set_ylabel('Cumulative mortality (%)')
ax_e.set_title('All-cause mortality by GEC BAG tertile (N = 36,521)', fontsize=6.5, pad=4)
ax_e.legend(loc='upper left', fontsize=5.1)
ax_e.text(0.96, 0.08, 'Adj. HR = 1.17 / s.d.\n$p = 0.0046$, FDR $q = 0.032$',
          transform=ax_e.transAxes, ha='right', va='bottom', fontsize=5.2,
          bbox=dict(boxstyle='round,pad=0.22', fc='#F6F8FA', ec='#D0D7DE', lw=0.5))
plabel(ax_e, 'e', dx=-0.18, dy=1.06)

f4_base = f'{OUT}/Figure4_Phenome_Cognition_Survival_BrainAge'
fig.savefig(f4_base + '.pdf', dpi=300)
fig.savefig(f4_base + '.svg', dpi=300)
fig.savefig(f4_base + '.png', dpi=300)
plt.close(fig)
print(f'Saved Figure 4 to {f4_base}.png')

# ==============================================================================
# SUPPLEMENTARY FIGURE S8: 2-Year Lag Cox Sensitivity & Top Phenome Forest
# ==============================================================================
fig8 = plt.figure(figsize=(7.09, 3.60), dpi=300, facecolor='white')
gs8 = gridspec.GridSpec(1, 2, figure=fig8, width_ratios=[1.1, 1.0], wspace=0.52,
                        left=0.19, right=0.96, top=0.86, bottom=0.15)

# S8a: Primary (0-yr lag) vs 2-yr lag sensitivity Cox HR for GEC_BAG
ax8a = fig8.add_subplot(gs8[0])
c0_b = cox_df[(cox_df['lag_yr'] == 0.0) & (cox_df['pred_col'] == 'GEC_BAG')].set_index('endpoint')
c2_b = cox_df[(cox_df['lag_yr'] == 2.0) & (cox_df['pred_col'] == 'GEC_BAG')].set_index('endpoint')
common_ep = [e for e in ep_order if e in c0_b.index and e in c2_b.index]
y8 = np.arange(len(common_ep))
ax8a.axvline(1.0, color='#444444', ls='--', lw=0.7)
ax8a.errorbar(c0_b.loc[common_ep, 'HR'], y8 - 0.14,
              xerr=[c0_b.loc[common_ep, 'HR']-c0_b.loc[common_ep, 'CI_lo'], c0_b.loc[common_ep, 'CI_hi']-c0_b.loc[common_ep, 'HR']],
              fmt='o', ms=3.8, color=COL_COMP, elinewidth=1.05, capsize=2, label='Primary (all incident)')
ax8a.errorbar(c2_b.loc[common_ep, 'HR'], y8 + 0.14,
              xerr=[c2_b.loc[common_ep, 'HR']-c2_b.loc[common_ep, 'CI_lo'], c2_b.loc[common_ep, 'CI_hi']-c2_b.loc[common_ep, 'HR']],
              fmt='s', ms=3.4, color=COL_COOP, elinewidth=0.95, capsize=2, label='2-yr lag (excl. early events)')
ax8a.set_yticks(y8); ax8a.set_yticklabels(common_ep, fontsize=5.5)
ax8a.invert_yaxis(); ax8a.set_xlim(0.75, 2.25)
ax8a.set_xlabel('Hazard Ratio per s.d. GEC BAG (95% CI)')
ax8a.set_title('Cox PH 2-yr lag reverse-causation check', fontsize=6.5, pad=12)
ax8a.legend(loc='lower center', bbox_to_anchor=(0.48, 1.00), ncol=2, fontsize=4.9)
ax8a.text(-0.46, 1.08, 'a', transform=ax8a.transAxes, fontsize=9.5, fontweight='bold')

# S8b: Top 12 Phenome-Wide associations for GEC_BAG (signed partial r)
ax8b = fig8.add_subplot(gs8[1])
top12 = sub_bag.sort_values('p').head(12).reset_index(drop=True)
y8b = np.arange(len(top12))
cols_8b = [COL_COOP if r > 0 else COL_COMP for r in top12['r']]
ax8b.barh(y8b, top12['r'], height=0.62, color=cols_8b, alpha=0.88)
ax8b.axvline(0, color='#444444', lw=0.7)
lbls_8b = [s[:24] + '…' if len(s) > 25 else s for s in top12['phenotype']]
ax8b.set_yticks(y8b); ax8b.set_yticklabels(lbls_8b, fontsize=5.2)
ax8b.invert_yaxis()
ax8b.set_xlim(-0.072, 0.062)
ax8b.set_xlabel('Partial $r$ with GEC BAG (Base + Age [+ ΔAge])')
ax8b.set_title('Top 12 phenome-wide hits (GEC BAG)', fontsize=6.5, pad=5)
ax8b.text(-0.56, 1.08, 'b', transform=ax8b.transAxes, fontsize=9.5, fontweight='bold')

f8_base = f'{OUT}/FigureS8_Extended_Clinical_CoxLag'
fig8.savefig(f8_base + '.pdf', dpi=300)
fig8.savefig(f8_base + '.svg', dpi=300)
fig8.savefig(f8_base + '.png', dpi=300)
plt.close(fig8)
print(f'Saved Figure S8 to {f8_base}.png')
