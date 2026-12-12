"""Figures for the paper. Usage: python paper_figs.py catalog.npz resultsdir figdir"""
import sys, os, json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
CAT, RD, FD = sys.argv[1], sys.argv[2], sys.argv[3]
os.makedirs(FD, exist_ok=True)
R = json.load(open(os.path.join(RD, 'results.json')))
INK, INK2, MUTED, GRID, AXIS, SURF = '#0b0b0b', '#52514e', '#898781', '#e1e0d9', '#c3c2b7', '#ffffff'
C3 = ['#2a78d6', '#eb6834', '#1baf7a']            # PSDR, PFA, V_E  (validated all-pairs, light surface)
C5 = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e87ba4']
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8.5, 'axes.edgecolor': AXIS, 'axes.labelcolor': INK2, 'xtick.color': INK2, 'ytick.color': INK2,
                     'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.6, 'grid.linestyle': '-',
                     'axes.axisbelow': True, 'legend.frameon': False, 'legend.fontsize': 8, 'figure.facecolor': SURF, 'axes.facecolor': SURF, 'savefig.facecolor': SURF,
                     'pdf.fonttype': 42, 'axes.titlesize': 9, 'axes.titlecolor': INK, 'text.color': INK})
DL = ['Peak story drift', 'Peak floor acceleration', 'Input-energy velocity']
def save(fig, name):
    fig.savefig(os.path.join(FD, name + '.pdf'), bbox_inches='tight'); fig.savefig(os.path.join(FD, name + '.png'), dpi=170, bbox_inches='tight'); plt.close(fig)

# ---------------- Fig: model behaviour and the demand cloud
h = np.load(os.path.join(RD, 'hyst.npz')); c = np.load(CAT); ok = c['ok'] == 0
fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.9))
d1 = 100 * h['d'][:, 0] / h['h']; f1 = -h['f'][:, 0] / h['W'] if np.corrcoef(h['d'][:, 0], h['f'][:, 0])[0, 1] < 0 else h['f'][:, 0] / h['W']
dy, e2, Sy, al = 100 * h['dy'][0] / h['h'], 100 * h['e2'][0] / h['h'], h['Sy'][0] / h['W'], float(h['alpha'])
xm = max(1.15 * np.abs(d1).max(), 1.2 * e2)
ax[0].plot([-xm, -e2, -dy, 0, dy, e2, xm], [-al * Sy, -al * Sy, -Sy, 0, Sy, al * Sy, al * Sy], color=MUTED, lw=1.2, label='Backbone')
ax[0].plot(d1, f1, color=C3[0], lw=0.9, label='Response, $M$ %.1f at %.0f km' % (float(h['mag']), float(h['rjb'])))
ax[0].set_xlabel('First-story drift ratio (%)'); ax[0].set_ylabel('Story shear / building weight'); ax[0].legend(loc='upper left'); ax[0].set_title('(a) Story hysteresis in OpenSees', loc='left')
rng = np.random.default_rng(1); idx = rng.choice(np.where(ok)[0], 4000, replace=False)
sa1 = c['sa'][idx, 10] / 981.0; ps = 100 * c['psdr'][idx]; el = c['mu'][idx] <= 1
ax[1].scatter(sa1[el], ps[el], s=4, color=MUTED, alpha=0.45, lw=0, label='Elastic', rasterized=True)
ax[1].scatter(sa1[~el], ps[~el], s=4, color=C3[0], alpha=0.45, lw=0, label='Beyond first yield', rasterized=True)
ax[1].set_xscale('log'); ax[1].set_yscale('log'); ax[1].set_xlabel('$S_a(T_1)$ (g)'); ax[1].set_ylabel('Peak story drift ratio (%)')
lg = ax[1].legend(loc='upper left', markerscale=3); ax[1].set_title('(b) Demand cloud, 4,000 of the records', loc='left')
fig.tight_layout(); save(fig, 'fig_model')

# ---------------- Fig: three criteria along the two-IM family
t = np.load(os.path.join(RD, 'theta_curves.npz')); deg, be = t['deg'], t['beta']; m = (deg >= -20) & (deg <= 90)
rmsc = np.sqrt(np.mean(be ** 2, axis=1)); TM = R['theta_marks']
fig, ax = plt.subplots(figsize=(6.2, 3.3))
for k in range(3):
    ax.plot(deg[m], be[m, k], color=C3[k], lw=2, label=DL[k], solid_capstyle='round')
    i = np.argmin(np.abs(deg - TM['sep'][k])); ax.plot(deg[i], be[i, k], 'o', ms=7.5, color=C3[k], mec=SURF, mew=1.6, zorder=5)
ax.plot(deg[m], rmsc[m], color=INK2, lw=2, label='RMS of the three (objective)')
i = np.argmin(np.abs(deg - TM['joint'])); ax.plot(deg[i], rmsc[i], 'D', ms=7.5, color=INK2, mec=SURF, mew=1.6, zorder=6)
ymax = min(0.62, be[m].max() * 1.02); ymin = 0.9 * be[m].min(); ax.set_ylim(ymin, ymax); ax.set_xlim(-20, 97)
ax.annotate('Joint optimum', (deg[i], rmsc[i]), xytext=(deg[i] + 4, rmsc[i] - 0.055 * (ymax - ymin) * 3), color=INK2, fontsize=8, arrowprops=dict(arrowstyle='-', color=AXIS, lw=0.8))
for xv, lb in [(0, '$S_a(T_1)$ alone'), (90, 'PGA alone')]:
    ax.axvline(xv, color=AXIS, lw=0.8, zorder=1); ax.text(xv + (1 if xv == 0 else -1), ymax, lb, color=INK2, fontsize=8, va='top', ha='left' if xv == 0 else 'right')
ax.set_xlabel(r'Angle $\theta$ (deg):  $z=\cos\theta\,\ln S_a(T_1)+\sin\theta\,\ln \mathrm{PGA}$'); ax.set_ylabel(r'Dispersion $\beta$')
ax.set_xticks([-15, 0, 15, 30, 45, 60, 75, 90]); ax.legend(loc='lower center', ncol=4, bbox_to_anchor=(0.5, 1.01), columnspacing=1.2, handlelength=1.6)
fig.tight_layout(); save(fig, 'fig_theta')

# ---------------- Fig: dispersions by IM (dot plot)
SG, CA, CB = R['singles'], R['case']['2'], R['case']['4']
opt4 = dict(beta=[CB['rows_sep'][k]['beta'][k] for k in range(3)])
rows = [('$S_a(T_1)$', SG['Sa(T1)']), ('PGA', SG['PGA']), ('PGV', SG['PGV']), ('CAV', SG['CAV']), ('$S_{a,\\mathrm{avg}}$', SG['Sa_avg']),
        ('Joint scalar, two IMs', CA['row_joint']), ('Joint scalar, four IMs', CB['row_joint']), ('Two-component vector', CB['row_vec2']), ('Per-criterion optimum', opt4)]
rows = sorted(rows, key=lambda r: -np.sqrt(np.mean(np.array(r[1]['beta']) ** 2)))
fig, ax = plt.subplots(figsize=(6.2, 3.3))
for i, (lb, r) in enumerate(rows):
    b = r['beta']; ax.plot([min(b), max(b)], [i, i], color=GRID, lw=2.2, zorder=1, solid_capstyle='round')
    for k in range(3): ax.plot(b[k], i, 'o', ms=7.5, color=C3[k], mec=SURF, mew=1.6, zorder=3 + k, label=DL[k] if i == 0 else None)
    ax.plot(np.sqrt(np.mean(np.array(b) ** 2)), i, '|', ms=11, color=INK, mew=1.6, zorder=7, label='RMS' if i == 0 else None)
ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows], color=INK); ax.set_xlabel(r'Dispersion $\beta$ of the cloud regression'); ax.grid(axis='y', visible=False)
ax.set_xlim(left=0); ax.legend(loc='lower center', ncol=4, bbox_to_anchor=(0.42, 1.0), columnspacing=1.2, handletextpad=0.3); ax.tick_params(axis='y', length=0)
fig.tight_layout(); save(fig, 'fig_dots')

# ---------------- Fig: out-of-sample dispersion vs cloud size
O = R['oos']; Ns = [30, 50, 100, 400]
ser = [('Sa(T1)', '$S_a(T_1)$'), ('Sa_avg', '$S_{a,\\mathrm{avg}}$'), ('joint4', 'Joint scalar'), ('vec2', 'Two-component vector'), ('opt4', 'Per-criterion optimum')]
fig, ax = plt.subplots(figsize=(6.2, 3.2)); ends = []
for j, (m_, lb) in enumerate(ser):
    y = [O[str(n)][m_]['rms'] for n in Ns]
    ax.plot(Ns, y, '-o', color=C5[j], lw=2, ms=7, mec=SURF, mew=1.5, label=lb, solid_capstyle='round'); ends.append([y[-1], lb])
ax.set_xscale('log'); ax.set_xticks(Ns); ax.set_xticklabels([str(n) for n in Ns]); ax.minorticks_off(); ax.set_xlim(26, 1500)
ends.sort(); gapmin = 0.011
for q in range(1, len(ends)):
    if ends[q][0] - ends[q - 1][0] < gapmin: ends[q][0] = ends[q - 1][0] + gapmin
for (yv, lb) in ends: ax.text(440, yv, lb, color=INK2, fontsize=8, va='center', ha='left', bbox=dict(facecolor=SURF, edgecolor='none', pad=1.2))
ax.set_xlabel('Records in the cloud used to fit exponents and demand models'); ax.set_ylabel('RMS dispersion on held-out records'); ax.set_ylim(0.171, 0.281)
ax.legend(loc='upper center', ncol=3, bbox_to_anchor=(0.45, 1.16)); fig.tight_layout(); save(fig, 'fig_oos')

# ---------------- Fig: risk benchmark
K = R['risk']['runs']['strong_100']
rr = [('Sa(T1)', '$S_a(T_1)$'), ('PGA', 'PGA'), ('PGV', 'PGV'), ('CAV', 'CAV'), ('Sa_avg', '$S_{a,\\mathrm{avg}}$'), ('joint2', 'Joint scalar, two IMs'), ('joint4', 'Joint scalar, four IMs'),
      ('vec2', 'Two-component vector'), ('opt4', 'Per-criterion optimum')]
rr = sorted(rr, key=lambda r: -K[r[0]]['rmse'])
fig, ax = plt.subplots(1, 2, figsize=(6.6, 3.4), sharey=True)
for j, rp in enumerate(['475-year', '2,475-year']):
    for i, (m_, lb) in enumerate(rr):
        for k in range(3):
            yv = i + (k - 1) * 0.22; v = K[m_]
            ax[j].plot([v['p16'][k][j], v['p84'][k][j]], [yv, yv], color=C3[k], lw=1.4, alpha=0.55, zorder=2, solid_capstyle='round')
            ax[j].plot(v['med'][k][j], yv, 'o', ms=6.5, color=C3[k], mec=SURF, mew=1.3, zorder=3, label=DL[k] if (i == 0 and j == 0) else None)
    ax[j].axvline(1.0, color=INK2, lw=1.0, zorder=1); ax[j].set_xscale('log'); ax[j].set_xlim(0.28, 6.0)
    ax[j].set_xticks([0.3, 0.5, 1, 2, 4]); ax[j].set_xticklabels(['0.3', '0.5', '1', '2', '4']); ax[j].minorticks_off(); ax[j].grid(axis='y', visible=False)
    ax[j].set_title('(%s) %s demand level' % ('ab'[j], rp), loc='left'); ax[j].set_xlabel('Estimated / true exceedance rate'); ax[j].tick_params(axis='y', length=0)
ax[0].set_yticks(range(len(rr))); ax[0].set_yticklabels([r[1] for r in rr], color=INK)
fig.legend(*ax[0].get_legend_handles_labels(), loc='upper center', ncol=3, bbox_to_anchor=(0.55, 1.03)); fig.tight_layout(rect=(0, 0, 1, 0.95)); save(fig, 'fig_risk')
print("figures written to", FD)
