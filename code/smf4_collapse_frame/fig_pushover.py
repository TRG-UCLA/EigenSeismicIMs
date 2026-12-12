"""Pushover curves of the ported 4-story frames (as distributed files SMF4B and SMF4CG)."""
import os
HERE = os.path.dirname(os.path.abspath(__file__))
import json, sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
o = json.load(open(os.path.join(HERE, 'results', 'pushover_4b_4cg.json')))
SURF, INK, INK2, GRID = '#fcfcfb', '#0b0b0b', '#52514e', '#e4e3df'
ser = [('smf4b_model', 'Bare frame (file SMF4B)', '#2a78d6'), ('smf4cg_model', 'With slab and gravity framing (file SMF4CG)', '#eb6834')]
fig, ax = plt.subplots(figsize=(7.2, 4.3), dpi=200); fig.patch.set_facecolor(SURF); ax.set_facecolor(SURF)
for key, lab, col in ser:
    d = o[key]; W = d['W']; x = [100 * r[0] for r in d['po']]; y = [r[1] / W for r in d['po']]
    k = [i for i, v in enumerate(y) if v >= 0.0]; k = k[:k.index(max(k)) + 1] if k else k
    cut = next((i for i, v in enumerate(y) if i > 5 and v < 0.0), len(y))
    ax.plot(x[:cut + 1], [max(v, 0.0) if i == cut else v for i, v in enumerate(y[:cut + 1])], color=col, lw=2.0, label=lab, solid_capstyle='round')
    i = max(range(len(y)), key=lambda j: y[j])
    ax.plot([x[i]], [y[i]], 'o', ms=6, color=col, mec=SURF, mew=1.5, zorder=5)
    ax.annotate('peak %.3f W at %.1f%%' % (y[i], x[i]), (x[i], y[i]), xytext=(6, 8), textcoords='offset points', color=INK, fontsize=9)
ax.set_xlim(0, 10.2); ax.set_ylim(0, 0.28)
ax.set_xlabel('Roof drift ratio (%)', color=INK2, fontsize=10); ax.set_ylabel('Base shear / seismic weight', color=INK2, fontsize=10)
ax.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)
for s in ('top', 'right'): ax.spines[s].set_visible(False)
for s in ('left', 'bottom'): ax.spines[s].set_color('#b9b8b2')
ax.tick_params(colors=INK2, labelsize=9, length=3)
leg = ax.legend(loc='upper right', frameon=False, fontsize=9, handlelength=1.6); [t.set_color(INK) for t in leg.get_texts()]
ax.set_title('Pushover response of the ported 4-story frames (first-mode load pattern of the original files)', color=INK, fontsize=10.5, loc='left', pad=10)
fig.text(0.01, 0.01, 'OpenSeesPy port of the Elkady-Lignos archetype files; seismic weight 2,805 kip (model mass x g); P-Delta included.', color=INK2, fontsize=7.5)
fig.tight_layout(rect=(0, 0.03, 1, 1)); fig.savefig(sys.argv[1], facecolor=SURF)
print('saved', sys.argv[1])
