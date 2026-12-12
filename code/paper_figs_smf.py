"""Figure for the second structure (4-story steel moment frame): pushover curve and collapse-intensity distributions.
Usage: python paper_figs_smf.py resultsdir figdir   (reads results_smf.json and smf4_collapse_frame/results/pushover_4b_4cg.json)"""
import sys, os, json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__))
RD, FD = sys.argv[1], sys.argv[2]
os.makedirs(FD, exist_ok=True)
R = json.load(open(os.path.join(RD, 'results_smf.json')))
PO = json.load(open(os.path.join(HERE, 'smf4_collapse_frame', 'results', 'pushover_4b_4cg.json')))['smf4b_model']
INK, INK2, MUTED, GRID, AXIS, SURF = '#0b0b0b', '#52514e', '#898781', '#e1e0d9', '#c3c2b7', '#ffffff'
C3 = ['#2a78d6', '#eb6834', '#1baf7a']            # same validated palette as paper_figs.py
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8.5, 'axes.edgecolor': AXIS, 'axes.labelcolor': INK2, 'xtick.color': INK2, 'ytick.color': INK2,
                     'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.6, 'grid.linestyle': '-',
                     'axes.axisbelow': True, 'legend.frameon': False, 'legend.fontsize': 8, 'figure.facecolor': SURF, 'axes.facecolor': SURF, 'savefig.facecolor': SURF,
                     'pdf.fonttype': 42, 'axes.titlesize': 9, 'axes.titlecolor': INK, 'text.color': INK})
def save(fig, name):
    fig.savefig(os.path.join(FD, name + '.pdf'), bbox_inches='tight'); fig.savefig(os.path.join(FD, name + '.png'), dpi=170, bbox_inches='tight'); plt.close(fig)

C = R['collapse']
fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.9))
# (a) pushover of the frame
x = np.array([100 * r[0] for r in PO['po']]); y = np.array([r[1] / PO['W'] for r in PO['po']])
cut = int(np.argmax((y < 0) & (np.arange(len(y)) > 5))) if np.any((y < 0) & (np.arange(len(y)) > 5)) else len(y)
ax[0].plot(x[:cut], y[:cut], color=C3[0], lw=1.6)
i = int(np.argmax(y)); ax[0].plot([x[i]], [y[i]], 'o', ms=5, color=C3[0], mec=SURF, mew=1.2, zorder=5)
ax[0].annotate('peak %.3f at %.1f%%' % (y[i], x[i]), (x[i], y[i]), xytext=(8, 4), textcoords='offset points', color=INK, fontsize=8)
ax[0].set_xlim(0, 9); ax[0].set_ylim(0, 0.18); ax[0].set_yticks([0, 0.05, 0.10, 0.15]); ax[0].set_xlabel('Roof drift ratio (%)'); ax[0].set_ylabel('Base shear / seismic weight')
ax[0].set_title('(a) Pushover, first-mode load pattern', loc='left')
# (b) collapse intensities of the far-field components, each IM normalised by its median
N = C['n']; pr = (np.arange(1, N + 1) - 0.5) / N
singles = {k: v for k, v in C['singles'].items() if k in C['cap_norm']}
series = [('Sa(T1)', '$S_a(T_1)$', C['cap_norm']['Sa(T1)'], C['singles']['Sa(T1)'])]
other = min((k for k in ('PGV', 'Sa_avg', 'Sa_avgE') if k in C['cap_norm']), key=lambda k: C['singles'][k])           # the most efficient of the IMs in use that are stored
series.append((other, {'PGV': 'PGV', 'Sa_avg': '$S_{a,\\mathrm{avg}}$', 'Sa_avgE': '$S_{a,\\mathrm{avg}}$, $0.2T_1$ to $3T_1$'}[other], C['cap_norm'][other], C['singles'][other]))
series.append(('opt4', 'Optimal, 4 IMs', C['cap_norm_opt4'], C['sets']['4']['beta']))
for (key, lab, v, b), col, mk in zip(series, C3, ['o', 's', '^']):
    ax[1].plot(v, pr, color=col, lw=1.0, marker=mk, ms=2.6, mew=0, label='%s: %.2f' % (lab, b))
ax[1].set_xscale('log'); ax[1].set_xticks([0.4, 0.6, 1.0, 1.5, 2.5, 4.0]); ax[1].set_xticklabels(['0.4', '0.6', '1', '1.5', '2.5', '4']); ax[1].minorticks_off()
ax[1].set_xlim(0.33, 6.5); ax[1].set_ylim(0, 1); ax[1].set_xlabel('Collapse intensity / geometric mean'); ax[1].set_ylabel('Fraction of components')
ax[1].legend(loc='lower right', handlelength=1.4, borderaxespad=0.3, title='Dispersion $\\beta_c$', title_fontsize=8); ax[1].set_title('(b) Collapse intensity of the %d components' % N, loc='left')
fig.tight_layout(); save(fig, 'fig_frame')
print('saved fig_frame')
