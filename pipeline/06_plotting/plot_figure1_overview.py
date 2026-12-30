#!/usr/bin/env python3
"""
Main Figure 1: Visual, Icon-Rich Study Overview Organized by Four Scientific Questions.
Tight, bold typography and enlarged graphics for maximum print legibility.
  - Panel a (Q1): How do we infer signed whole-brain effective connectivity? (Figs. 2, S1, S5, S12)
  - Panel b (Q2): Does aging selectively erode competitive coupling? (Figs. 3, S2-S4, S6-S7)
  - Panel c (Q3): What are its clinical, structural, genetic & lifestyle drivers? (Figs. 4-6, S8-S10, S14)
  - Panel d (Q4): Is competitive loss causally sufficient—and reversible? (Figs. 7-8, S11, S13)
"""
import os, warnings
warnings.filterwarnings('ignore')
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyBboxPatch, Circle, Ellipse, FancyArrowPatch

mpl.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans', 'sans-serif'],
    'pdf.fonttype': 42,
    'svg.fonttype': 'none',
    'font.size': 9.4,
    'axes.linewidth': 0.9,
})

OUT = '/path/to/Lifespan_GEC/full_cohort_data/fig1_outputs'
os.makedirs(OUT, exist_ok=True)

NAVY  = '#1F4E79'
TEAL  = '#2A9D8F'
CORAL = '#C84B31'
GRAY  = '#7F8C8D'
SLATE = '#2C3E50'
AMBER = '#D49A2A'
PURP  = '#6C5CE7'

fig = plt.figure(figsize=(11.4, 8.0), dpi=300, facecolor='white')
gs = gridspec.GridSpec(2, 2, figure=fig, left=0.018, right=0.982, top=0.935, bottom=0.022,
                       wspace=0.045, hspace=0.115)

def setup_card(ax, letter, qtitle, figref, accent_col):
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6.2)
    ax.axis('off')
    bg = FancyBboxPatch((0.04, 0.04), 9.92, 5.44, boxstyle='round,pad=0.04,rounding_size=0.16',
                        facecolor='#F9FAFB', edgecolor='#D4DCE4', linewidth=1.0, zorder=0)
    ax.add_patch(bg)
    bar = FancyBboxPatch((0.04, 5.30), 9.92, 0.18, boxstyle='round,pad=0.0,rounding_size=0.06',
                         facecolor=accent_col, edgecolor='none', alpha=0.18, zorder=1)
    ax.add_patch(bar)
    ax.text(0.06, 5.62, letter, fontsize=15.5, fontweight='bold', color='#111111', va='bottom', ha='left')
    ax.text(0.56, 5.65, qtitle, fontsize=11.0, fontweight='bold', color=accent_col, va='bottom', ha='left')
    ax.text(9.94, 5.66, figref, fontsize=8.2, color='#556270', style='italic', va='bottom', ha='right')

def draw_arrow(ax, x1, y1, x2, y2, col='#5D6D7E', lw=1.7, rad=0.0):
    arr = FancyArrowPatch((x1, y1), (x2, y2),
                          connectionstyle=f'arc3,rad={rad}',
                          arrowstyle='-|>,head_length=6.0,head_width=3.6',
                          color=col, lw=lw, zorder=6)
    ax.add_patch(arr)

def draw_mini_matrix(ax, x0, y0, w, h, data, cmap, vmin, vmax, border_col='#555555'):
    ax.imshow(data, extent=(x0, x0 + w, y0, y0 + h), cmap=cmap, vmin=vmin, vmax=vmax,
              origin='upper', interpolation='nearest', zorder=3)
    rect = FancyBboxPatch((x0, y0), w, h, boxstyle='square,pad=0.0',
                          facecolor='none', edgecolor=border_col, linewidth=0.95, zorder=4)
    ax.add_patch(rect)

def draw_person_icon(ax, cx, cy, scale=1.0, col=NAVY, alpha=0.90):
    head = Circle((cx, cy + 0.25*scale), 0.13*scale, facecolor=col, edgecolor='white', lw=0.45, alpha=alpha, zorder=4)
    body = FancyBboxPatch((cx - 0.17*scale, cy - 0.15*scale), 0.34*scale, 0.28*scale,
                          boxstyle='round,pad=0.0,rounding_size=0.10',
                          facecolor=col, edgecolor='white', lw=0.45, alpha=alpha, zorder=4)
    ax.add_patch(body)
    ax.add_patch(head)

def draw_brain_silhouette(ax, cx, cy, rx=0.75, ry=0.58, fc='#EDF3F8', ec=NAVY, lw=1.2):
    e1 = Ellipse((cx - 0.12*rx, cy + 0.08*ry), 1.48*rx, 1.38*ry, angle=8, facecolor=fc, edgecolor=ec, lw=lw, zorder=2)
    e2 = Ellipse((cx + 0.32*rx, cy - 0.10*ry), 0.94*rx, 0.98*ry, angle=-12, facecolor=fc, edgecolor=ec, lw=lw, zorder=2)
    e3 = Ellipse((cx + 0.34*rx, cy - 0.42*ry), 0.64*rx, 0.44*ry, angle=-10, facecolor=fc, edgecolor=ec, lw=lw*0.85, zorder=2)
    ax.add_patch(e3); ax.add_patch(e1); ax.add_patch(e2)
    e_in = Ellipse((cx + 0.02*rx, cy + 0.02*ry), 1.28*rx, 1.08*ry, facecolor=fc, edgecolor='none', zorder=2.5)
    ax.add_patch(e_in)

# ==============================================================================
# PANEL a (Q1): How do we infer signed whole-brain effective connectivity?
# ==============================================================================
ax_a = fig.add_subplot(gs[0, 0])
setup_card(ax_a, 'a', 'Q1 · Signed whole-brain GEC modeling', 'Figs. 2, S1, S5, S12', NAVY)

# 1. Cohort & Parcellation (top-left)
ax_a.add_patch(FancyBboxPatch((0.20, 2.95), 2.52, 2.18, boxstyle='round,pad=0.04,rounding_size=0.14',
                              facecolor='white', edgecolor='#C4D4E4', lw=1.0, zorder=2))
draw_person_icon(ax_a, 1.00, 4.46, 0.95, '#6C8EAD', 0.88)
draw_person_icon(ax_a, 1.46, 4.54, 1.12, NAVY, 0.96)
draw_person_icon(ax_a, 1.92, 4.46, 0.95, TEAL, 0.88)
ax_a.text(1.46, 3.96, 'UK Biobank', fontsize=9.4, fontweight='bold', color=SLATE, ha='center', zorder=4)
ax_a.text(1.46, 3.46, 'N = 36,521 baseline\nN = 2,494 repeat (2.3 yr)\n376 ROIs (Glasser+Tian)',
          fontsize=7.6, color='#334155', ha='center', va='center', linespacing=1.28, zorder=4)

# 2. Multimodal MRI Inputs (bottom-left)
ax_a.add_patch(FancyBboxPatch((0.20, 0.24), 2.52, 2.38, boxstyle='round,pad=0.04,rounding_size=0.14',
                              facecolor='white', edgecolor='#AEDCD6', lw=1.0, zorder=2))
ax_a.text(1.46, 2.38, 'Multimodal MRI Inputs', fontsize=8.6, fontweight='bold', color='#1B7A6E', ha='center', zorder=4)
rng = np.random.default_rng(7)
sc_mat = np.abs(rng.normal(0.35, 0.25, (6, 6)))
sc_mat = 0.5 * (sc_mat + sc_mat.T); np.fill_diagonal(sc_mat, 0.95)
draw_mini_matrix(ax_a, 0.34, 1.08, 0.98, 1.05, sc_mat, 'YlOrBr', 0, 1.0, '#A67C52')
ax_a.text(0.83, 0.92, 'dMRI SC\n(FBC)', fontsize=7.2, color='#333333', ha='center', va='top', linespacing=1.12)
t_w = np.linspace(0, 1.0, 60)
for yc_w, col_w, ph in [(1.92, NAVY, 0.0), (1.60, CORAL, 1.2), (1.28, TEAL, 2.5)]:
    ax_a.plot(1.48 + 1.08*t_w, yc_w + 0.10*np.sin(2*np.pi*2.2*t_w + ph), color=col_w, lw=1.35, zorder=4)
ax_a.text(2.02, 0.92, 'Rest BOLD\n(FC, lag-1)', fontsize=7.2, color='#333333', ha='center', va='top', linespacing=1.12)
draw_arrow(ax_a, 1.46, 2.94, 1.46, 2.66, SLATE, 1.4)

# 3. Hopf Oscillator Inversion (center)
ax_a.add_patch(FancyBboxPatch((3.10, 1.05), 2.68, 3.35, boxstyle='round,pad=0.04,rounding_size=0.16',
                              facecolor='#EFF5FB', edgecolor=NAVY, lw=1.25, zorder=2))
ax_a.text(4.44, 4.14, 'Hopf GEC Inversion', fontsize=9.2, fontweight='bold', color=NAVY, ha='center', zorder=4)
osc_pts = [(3.82, 3.24, NAVY), (5.06, 3.24, CORAL), (4.44, 2.22, TEAL)]
ax_a.annotate('', (4.82, 3.32), (4.06, 3.32), arrowprops=dict(arrowstyle='-|>', color=CORAL, lw=1.7, connectionstyle='arc3,rad=-0.22'), zorder=4)
ax_a.annotate('', (4.06, 3.16), (4.82, 3.16), arrowprops=dict(arrowstyle='-|>', color=NAVY, lw=1.8, ls='--', connectionstyle='arc3,rad=-0.22'), zorder=4)
ax_a.annotate('', (4.30, 2.46), (3.92, 3.00), arrowprops=dict(arrowstyle='-|>', color=TEAL, lw=1.7, ls='--'), zorder=4)
ax_a.annotate('', (4.96, 3.00), (4.58, 2.46), arrowprops=dict(arrowstyle='-|>', color=GRAY, lw=1.5), zorder=4)
for ox, oy, ocol in osc_pts:
    ax_a.add_patch(Circle((ox, oy), 0.30, facecolor='white', edgecolor=ocol, lw=1.5, zorder=5))
    tt = np.linspace(0, 1, 25)
    ax_a.plot(ox - 0.18 + 0.36*tt, oy + 0.10*np.sin(2*np.pi*1.5*tt), color=ocol, lw=1.25, zorder=6)
ax_a.text(4.44, 3.68, r'Comp. $W^- < 0$', fontsize=7.8, fontweight='bold', color=NAVY, ha='center', zorder=6)
ax_a.text(4.44, 1.66, r'Coop. $W^+ > 0$', fontsize=7.8, fontweight='bold', color='#555555', ha='center', zorder=6)
ax_a.text(4.44, 1.26, 'SC-constrained · L1 = 0.0002', fontsize=7.0, color='#444444', ha='center', zorder=5)

draw_arrow(ax_a, 2.74, 1.85, 3.08, 2.35, TEAL, 1.7)

# 4. Dual GEC Output Matrices (right)
ax_a.add_patch(FancyBboxPatch((6.16, 2.76), 3.64, 2.38, boxstyle='round,pad=0.04,rounding_size=0.14',
                              facecolor='white', edgecolor=NAVY, lw=1.3, zorder=2))
gec_m = rng.normal(0.0, 0.55, (7, 7))
gec_m = np.where(np.abs(gec_m) < 0.2, 0.0, gec_m)
draw_mini_matrix(ax_a, 6.30, 3.06, 1.38, 1.62, gec_m, 'RdBu_r', -1.0, 1.0, NAVY)
ax_a.text(7.80, 4.94, 'Comp + Coop GEC', fontsize=8.4, fontweight='bold', color=NAVY, ha='left', va='top')
ax_a.text(7.80, 4.44, 'Fit r = 0.637\n(93.2% win)\nFingerprint: 97.3%\n2.3-yr ID: 94.8%',
          fontsize=7.5, color='#1E293B', ha='left', va='top', linespacing=1.32)

ax_a.add_patch(FancyBboxPatch((6.16, 0.24), 3.64, 2.24, boxstyle='round,pad=0.04,rounding_size=0.14',
                              facecolor='#FCF8F6', edgecolor='#D5A896', lw=1.1, zorder=2))
coop_m = np.abs(rng.normal(0.40, 0.25, (7, 7)))
draw_mini_matrix(ax_a, 6.30, 0.50, 1.38, 1.54, coop_m, 'Reds', 0.0, 1.0, '#B85D3B')
ax_a.text(7.80, 2.28, 'Coop-only Model', fontsize=8.4, fontweight='bold', color='#A64B2A', ha='left', va='top')
ax_a.text(7.80, 1.80, 'W ≥ 0 constraint\nFit r = 0.503\nFingerprint: 36.2%\n' + r'False $|W^-|$ < 2%',
          fontsize=7.5, color='#444444', ha='left', va='top', linespacing=1.30)

draw_arrow(ax_a, 5.80, 3.20, 6.14, 3.80, NAVY, 1.7)
draw_arrow(ax_a, 5.80, 2.20, 6.14, 1.48, '#B85D3B', 1.5)

# ==============================================================================
# PANEL b (Q2): Does aging selectively erode competitive coupling?
# ==============================================================================
ax_b = fig.add_subplot(gs[0, 1])
setup_card(ax_b, 'b', 'Q2 · Selective erosion of competitive coupling', 'Figs. 3, S2–S4, S6–S7', TEAL)

# Left: Lifespan Diverging Curves
ax_b.add_patch(FancyBboxPatch((0.20, 0.24), 4.80, 4.90, boxstyle='round,pad=0.04,rounding_size=0.14',
                              facecolor='white', edgecolor='#D2DCE6', lw=1.0, zorder=2))
ax_b.text(2.60, 4.90, 'Cross-sectional & 2.3-yr longitudinal aging', fontsize=8.9, fontweight='bold', color=SLATE, ha='center')

x_age = np.linspace(0.84, 4.72, 80)
ax_b.plot([0.84, 4.78], [0.98, 0.98], color='#444444', lw=1.0, zorder=3)
ax_b.plot([0.84, 0.84], [0.98, 4.52], color='#444444', lw=1.0, zorder=3)
ax_b.text(2.80, 0.56, 'Age (46 → 81 yr)', fontsize=8.2, color='#222222', ha='center')
ax_b.text(0.48, 2.75, 'Coupling (z)', fontsize=8.2, color='#222222', ha='center', va='center', rotation=90)

y_coop = 3.96 - 0.08 * (x_age - 0.84) / 3.88
ax_b.fill_between(x_age, y_coop - 0.16, y_coop + 0.16, color=GRAY, alpha=0.16, zorder=3)
ax_b.plot(x_age, y_coop, color=GRAY, lw=2.4, ls='--', zorder=4)
ax_b.text(4.74, 4.12, r'Coop $W^+$ (stable)', fontsize=8.0, fontweight='bold', color=GRAY, ha='right')

t_norm = (x_age - 0.84) / 3.88
y_comp = 3.74 - 1.48 * (t_norm ** 1.15)
y_fpn  = 3.58 - 1.88 * (t_norm ** 1.25)
ax_b.fill_between(x_age, y_comp - 0.18, y_comp + 0.18, color=NAVY, alpha=0.15, zorder=3)
ax_b.plot(x_age, y_comp, color=NAVY, lw=2.6, zorder=5)
ax_b.plot(x_age, y_fpn, color=CORAL, lw=2.3, zorder=5)
ax_b.text(4.74, 2.74, r'Cortex $|W^-|$', fontsize=7.8, fontweight='bold', color=NAVY, ha='right')
ax_b.text(4.74, 1.24, r'FPN–DMN $|W^-|$', fontsize=7.8, fontweight='bold', color=CORAL, ha='right')

ax_b.add_patch(FancyBboxPatch((0.96, 1.12), 2.18, 1.08, boxstyle='round,pad=0.04,rounding_size=0.10',
                              facecolor='#EFF8F6', edgecolor=TEAL, lw=0.95, zorder=5))
ax_b.text(2.05, 1.94, r'Age×Sign: $p=1.2\times10^{-118}$', fontsize=6.8, fontweight='bold', color='#145E55', ha='center', zorder=6)
ax_b.text(2.05, 1.46, 'Longit. (2.3 yr): q = 0.010\nSchaefer-200 (N=500) rep.',
          fontsize=6.5, color='#1E293B', ha='center', va='center', linespacing=1.24, zorder=6)

# Right: Brain Network Schematic
ax_b.add_patch(FancyBboxPatch((5.20, 0.24), 4.60, 4.90, boxstyle='round,pad=0.04,rounding_size=0.14',
                              facecolor='white', edgecolor='#D2DCE6', lw=1.0, zorder=2))
ax_b.text(7.50, 4.90, 'Where does competitive loss concentrate?', fontsize=8.8, fontweight='bold', color=SLATE, ha='center')

draw_brain_silhouette(ax_b, 7.46, 3.16, rx=1.68, ry=1.26, fc='#F1F5FA', ec='#B0C2D4', lw=1.15)
hubs = {
    'FPN':  (6.50, 3.74, CORAL),
    'DMN':  (8.42, 3.66, NAVY),
    'DAN':  (7.56, 4.18, TEAL),
    'Sens': (7.30, 2.42, GRAY),
}
for u, v, col_e in [('FPN', 'DMN', CORAL), ('DAN', 'DMN', TEAL), ('FPN', 'DAN', NAVY)]:
    x1, y1, _ = hubs[u]; x2, y2, _ = hubs[v]
    ax_b.plot([x1, x2], [y1, y2], color=col_e, lw=2.8, ls=':', zorder=4)
ax_b.plot([6.50, 7.30], [3.74, 2.42], color='#A8B2BC', lw=1.5, zorder=3)
ax_b.plot([8.42, 7.30], [3.66, 2.42], color='#A8B2BC', lw=1.5, zorder=3)

for hname, (hx, hy, hcol) in hubs.items():
    ax_b.add_patch(Circle((hx, hy), 0.30, facecolor=hcol, edgecolor='white', lw=1.2, zorder=5))
    ax_b.text(hx, hy, hname, fontsize=7.2, fontweight='bold', color='white', ha='center', va='center', zorder=6)

ax_b.text(7.50, 1.50, 'Steepest decline in:\n• Inter-network (FPN–DMN, DAN–DMN)\n• Long-range & S–A hierarchy apex\n• 2.3-yr ICC(2,1) matches static FC',
          fontsize=7.4, color='#1E293B', ha='center', va='top', linespacing=1.32,
          bbox=dict(boxstyle='round,pad=0.24', fc='#F8FAFC', ec='#D4DCE4', lw=0.8), zorder=5)

# ==============================================================================
# PANEL c (Q3): What are its clinical, structural, genetic & lifestyle drivers?
# ==============================================================================
ax_c = fig.add_subplot(gs[1, 0])
setup_card(ax_c, 'c', 'Q3 · Clinical, structural, genetic & lifestyle drivers', 'Figs. 4–6, S8–S10, S14', AMBER)

cx_c, cy_c = 5.00, 2.70
ax_c.add_patch(Circle((cx_c, cy_c), 0.96, facecolor='#EFF5FA', edgecolor=NAVY, lw=2.0, zorder=5))
ax_c.text(cx_c, cy_c + 0.14, 'Competitive\nGEC', fontsize=9.4, fontweight='bold', color=NAVY, ha='center', va='center', zorder=6)
ax_c.text(cx_c, cy_c - 0.48, r'($|W^-|$, Inter/Intra)', fontsize=7.1, color='#334155', ha='center', va='center', zorder=6)

cards_c = [
    (0.20, 2.94, 3.88, 2.20, NAVY,  '#F4F8FC', 'Cognition & Survival (Fig 4)',
     '• General cognition g (+)\n• Heart failure & AF (−)\n  (Comp ≠ Coop p ≤ 0.002)', 'heart'),
    (5.92, 2.94, 3.88, 2.20, AMBER, '#FDF9F0', 'Microstructure & Omics (Fig 5)',
     '• DTI / NODDI / WMH\n  (59–66% age atten.)\n• Blood & 1,460 Olink', 'axon'),
    (0.20, 0.24, 3.88, 2.26, PURP,  '#F6F4FD', 'GWAS, PPI & PRS (Fig 6a–d)',
     '• 5 Comp. loci (h² = 16.8%)\n• 23 MAGMA PPI (P=0.028)\n• AD (APOE ε4), BIP, SCZ', 'dna'),
    (5.92, 0.24, 3.88, 2.26, TEAL,  '#EFF9F7', 'Modifiable Exposome (Fig 6e–f)',
     '• Walking (+) vs Smoking (−)\n• Sleep & deprivation (−)\n• Lifestyle ΔR² > 36 PRS', 'bars'),
]

for bx, by, bw, bh, col_b, fc_b, title_b, body_b, icon_t in cards_c:
    ax_c.add_patch(FancyBboxPatch((bx, by), bw, bh, boxstyle='round,pad=0.04,rounding_size=0.14',
                                  facecolor=fc_b, edgecolor=col_b, lw=1.1, zorder=2))
    ax_c.text(bx + 0.14, by + bh - 0.16, title_b, fontsize=8.4, fontweight='bold', color=col_b, ha='left', va='top', zorder=4)
    ax_c.text(bx + 1.18, by + 0.96, body_b, fontsize=7.4, color='#1E293B', ha='left', va='center', linespacing=1.32, zorder=4)

    ix, iy = bx + 0.58, by + 0.96
    ax_c.add_patch(Circle((ix, iy), 0.45, facecolor='white', edgecolor=col_b, lw=1.05, zorder=3))
    if icon_t == 'heart':
        ex = np.array([-0.32, -0.16, -0.08, 0.00, 0.09, 0.16, 0.32])
        ey = np.array([ 0.00,  0.00,  0.22, -0.24, 0.12, 0.00, 0.00])
        ax_c.plot(ix + ex, iy + ey, color=CORAL, lw=1.8, zorder=5)
    elif icon_t == 'axon':
        for dy_a in (-0.14, 0.0, 0.14):
            ax_c.plot([ix - 0.30, ix + 0.30], [iy + dy_a, iy + dy_a], color='#8D6E63', lw=1.2, zorder=4)
            for sx_a in (-0.18, 0.04):
                ax_c.add_patch(FancyBboxPatch((ix + sx_a, iy + dy_a - 0.04), 0.14, 0.08,
                                              boxstyle='round,pad=0.0,rounding_size=0.02',
                                              facecolor=AMBER, edgecolor='none', alpha=0.88, zorder=5))
    elif icon_t == 'dna':
        ty = np.linspace(-0.30, 0.30, 30)
        ax_c.plot(ix + 0.16*np.sin(ty*10), iy + ty, color=PURP, lw=1.6, zorder=5)
        ax_c.plot(ix - 0.16*np.sin(ty*10), iy + ty, color=NAVY, lw=1.6, zorder=5)
        for yr in np.linspace(-0.22, 0.22, 6):
            xr = 0.15*np.sin(yr*10)
            ax_c.plot([ix - xr, ix + xr], [iy + yr, iy + yr], color='#888888', lw=0.8, zorder=4)
    elif icon_t == 'bars':
        ax_c.bar([ix - 0.18, ix, ix + 0.18], [0.22, 0.48, 0.28], bottom=iy - 0.25,
                 width=0.13, color=[PURP, TEAL, CORAL], edgecolor='none', zorder=5)
        ax_c.plot([ix - 0.30, ix + 0.30], [iy - 0.25, iy - 0.25], color='#444444', lw=0.95, zorder=5)

draw_arrow(ax_c, 4.10, 3.60, 4.32, 3.34, NAVY, 1.6)
draw_arrow(ax_c, 5.90, 3.60, 5.68, 3.34, AMBER, 1.6)
draw_arrow(ax_c, 4.10, 1.80, 4.32, 2.08, PURP, 1.6)
draw_arrow(ax_c, 5.90, 1.80, 5.68, 2.08, TEAL, 1.8)

# ==============================================================================
# PANEL d (Q4): Is competitive loss causally sufficient—and reversible?
# ==============================================================================
ax_d = fig.add_subplot(gs[1, 1])
setup_card(ax_d, 'd', 'Q4 · In silico sufficiency & model reversibility', 'Figs. 7–8, S11, S13', CORAL)

# --- TOP ROW: Virtual Ablation (Younger Brains, N = 350, Fig 7) ---
ax_d.add_patch(FancyBboxPatch((0.20, 2.82), 9.60, 2.32, boxstyle='round,pad=0.04,rounding_size=0.14',
                              facecolor='white', edgecolor='#E6B0A2', lw=1.1, zorder=2))
ax_d.text(0.42, 4.96, '1. Virtual Ablation · Younger brains (N = 350, 46–56 yr; Fig 7)',
          fontsize=8.8, fontweight='bold', color=CORAL, ha='left', va='top')

draw_brain_silhouette(ax_d, 1.24, 3.74, rx=0.78, ry=0.58, fc='#EDF5FB', ec=NAVY, lw=1.15)
ax_d.plot([0.90, 1.56], [3.92, 3.84], color=CORAL, lw=2.2, zorder=4)
ax_d.plot([1.00, 1.52], [3.54, 3.84], color=TEAL, lw=2.2, zorder=4)
ax_d.text(1.24, 2.98, 'Intact GEC', fontsize=7.4, color=NAVY, ha='center', fontweight='bold')

draw_arrow(ax_d, 2.12, 3.76, 2.58, 3.76, CORAL, 1.7)
ax_d.add_patch(FancyBboxPatch((2.64, 3.08), 2.36, 1.36, boxstyle='round,pad=0.04,rounding_size=0.10',
                              facecolor='#FDF2EF', edgecolor=CORAL, lw=1.0, zorder=3))
ax_d.text(3.82, 4.22, 'Matched-$|W|$ Ablation', fontsize=8.0, fontweight='bold', color=CORAL, ha='center')
ax_d.text(3.82, 3.58, 'Comp $W^-$ vs Coop $W^+$\nAssoc vs Sens · Inter/Intra\nLong vs Short distance',
          fontsize=7.0, color='#222222', ha='center', va='center', linespacing=1.24)
draw_arrow(ax_d, 5.04, 3.76, 5.46, 3.76, CORAL, 1.7)

hallmarks = [
    (5.54, 3.86, 'Segregation ↓',      NAVY),
    (7.64, 3.86, 'Gradient G1 ↓',      TEAL),
    (5.54, 3.10, 'Metastability ↑',    CORAL),
    (7.64, 3.10, 'Brain Age +3.0 yr',  '#8E44AD'),
]
for hx, hy, htxt, hcol in hallmarks:
    ax_d.add_patch(FancyBboxPatch((hx, hy), 1.98, 0.58, boxstyle='round,pad=0.02,rounding_size=0.08',
                                  facecolor='#F7F9FB', edgecolor=hcol, lw=1.05, zorder=4))
    ax_d.text(hx + 0.99, hy + 0.29, htxt, fontsize=7.6, fontweight='bold', color=hcol, ha='center', va='center', zorder=5)

# --- BOTTOM ROW: Virtual Enhancement (Older Brains, N = 200, Fig 8) ---
ax_d.add_patch(FancyBboxPatch((0.20, 0.24), 9.60, 2.34, boxstyle='round,pad=0.04,rounding_size=0.14',
                              facecolor='white', edgecolor='#A6DAD3', lw=1.1, zorder=2))
ax_d.text(0.42, 2.40, '2. Virtual Enhancement · Older brains (N = 200, 70–81 yr; Fig 8)',
          fontsize=8.8, fontweight='bold', color='#1B7A6E', ha='left', va='top')

draw_brain_silhouette(ax_d, 1.24, 1.22, rx=0.78, ry=0.58, fc='#F6F6F6', ec='#95A5A6', lw=1.15)
ax_d.plot([0.90, 1.56], [1.40, 1.32], color='#B0B8C0', lw=1.5, ls=':', zorder=4)
ax_d.plot([1.00, 1.52], [1.02, 1.32], color='#B0B8C0', lw=1.5, ls=':', zorder=4)
ax_d.text(1.24, 0.44, 'Aged GEC', fontsize=7.4, color='#666666', ha='center', fontweight='bold')

draw_arrow(ax_d, 2.12, 1.22, 2.58, 1.22, TEAL, 1.7)
ax_d.add_patch(FancyBboxPatch((2.64, 0.56), 2.36, 1.36, boxstyle='round,pad=0.04,rounding_size=0.10',
                              facecolor='#EFF9F7', edgecolor=TEAL, lw=1.0, zorder=3))
ax_d.text(3.82, 1.70, r'Targeted $W^-$ Boost', fontsize=8.0, fontweight='bold', color='#1B7A6E', ha='center')
ax_d.text(3.82, 1.06, 'TMS AssocHub (3.8×)\nLifestyle 28-Blk (2.6×)\nvs Sensory / Shuffled PET',
          fontsize=7.0, color='#222222', ha='center', va='center', linespacing=1.24)
draw_arrow(ax_d, 5.04, 1.22, 5.46, 1.22, TEAL, 1.7)

dx0, dy0, dw, dh = 5.64, 0.64, 3.92, 1.42
ax_d.plot([dx0, dx0 + dw], [dy0, dy0], color='#444444', lw=0.95, zorder=3)
ax_d.plot([dx0, dx0], [dy0, dy0 + dh], color='#444444', lw=0.95, zorder=3)
ax_d.add_patch(FancyBboxPatch((dx0 + 0.62, dy0), 0.78, dh, boxstyle='square,pad=0.0',
                              facecolor=TEAL, edgecolor='none', alpha=0.18, zorder=2))
ax_d.add_patch(FancyBboxPatch((dx0 + 2.74, dy0), 1.18, dh, boxstyle='square,pad=0.0',
                              facecolor=CORAL, edgecolor='none', alpha=0.13, zorder=2))
xd = np.linspace(0, 1, 50)
y_seg = dy0 + 0.20 + 1.02 * (1 - np.exp(-2.8 * xd))
ax_d.plot(dx0 + dw*xd, y_seg, color=NAVY, lw=2.1, zorder=4)
y_fid = dy0 + 0.66 + 0.38 * np.exp(-((xd - 0.25) / 0.22)**2) - 0.56 * (xd**1.8)
ax_d.plot(dx0 + dw*xd, y_fid, color=TEAL, lw=1.9, ls='--', zorder=4)
ax_d.text(dx0 + 1.01, dy0 + dh - 0.04, '+7.5%\nsim. dose', fontsize=6.5, fontweight='bold', color='#145E55', ha='center', va='top', zorder=5)
ax_d.text(dx0 + 3.33, dy0 + 0.68, 'Phase-\nlocked', fontsize=6.4, fontweight='bold', color=CORAL, ha='center', va='center', linespacing=1.05, zorder=5)
ax_d.text(dx0 + 2.66, dy0 + 1.24, 'Seg ↑', fontsize=6.9, fontweight='bold', color=NAVY, ha='right')
ax_d.text(dx0 + 0.08, dy0 + 1.02, 'FC fit', fontsize=6.7, fontweight='bold', color=TEAL, ha='left')
ax_d.text(dx0 + dw/2, dy0 - 0.24, 'Competitive boost dose (0% → +30%)', fontsize=7.2, color='#222222', ha='center')

fig.suptitle('Study overview: Competitive generative effective connectivity across the aging human brain',
             fontsize=13.0, fontweight='bold', color='#111111', y=0.980)

base = f'{OUT}/Figure1_Pipeline_Variables_Overview'
fig.savefig(base + '.pdf', dpi=300)
fig.savefig(base + '.svg', dpi=300)
fig.savefig(base + '.png', dpi=300)
plt.close(fig)
print(f'Saved tightened & enlarged Figure 1: {base}.png')
