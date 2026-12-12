"""Collects the checks of the port in one file (results/port_checks.json): command counts, mass, gravity equilibrium, periods of
all model versions, the first-mode shape against the load vector stored in the original file, pushover peaks (from the json
files written by run_pushover.py) and the hinge properties. usage: python port_summary.py"""
import os
HERE = os.path.dirname(os.path.abspath(__file__))
import sys, json, math, re, ast, importlib
sys.path.insert(0, HERE)
import numpy as np
import openseespy.opensees as ops
import smf_procs as P, smf_run as R

# Table 1 of Elkady and Lignos (2015), STESSA conference paper, 4-story building: B, C, BG, CG
PUBLISHED = dict(source='Elkady and Lignos (2015), STESSA, Table 1', T1=dict(B=1.51, C=1.37, BG=1.38, CG=1.25), overstrength=dict(B=1.75, C=2.00, BG=2.21, CG=2.95))
out = dict(published=PUBLISHED, models={})
for name in ['smf4b_model', 'smf4cg_model', 'smf4b_I10_model', 'smf4cg_I10_model', 'smf4b_col2_model']:
    M = importlib.import_module(name); f = R.Frame(M).build(); T0 = f.eigen(4)
    fm = f.floor_mass.tolist(); phi = [abs(ops.nodeEigenvector(n, 1, 1)) for n in M.MF_FLOOR_NODES]; s = math.sqrt(sum(m * v * v for m, v in zip(fm, phi)))
    ok = f.gravity(); T1g = f.eigen(4)
    ys = [M.INPUT['Floor%d' % k] for k in range(2, M.INPUT['NStory'] + 2)]; fg = [0.0] * len(ys)
    for nd, fx, fy, mz in M.GRAVITY_LOADS: fg[min(range(len(ys)), key=lambda i: abs(ys[i] - ops.nodeCoord(nd)[1]))] -= fy      # vertical loads of the file by floor (kip), each at the nearest floor level
    out['models'][name] = dict(counts=M.COUNTS, n_nodes=len(ops.getNodeTags()), n_elements=len(ops.getEleTags()), mass=f.mass, floor_mass=fm, weight_mass=f.mass * M.INPUT['g'],
                               gravity_load=f.W, reactions_sum=float(sum(f.Rv)), horizontal_reaction=float(sum(f.Rh)), gravity_ok=int(ok), T=T0, T_after_gravity=T1g,
                               mode1=[v / s for v in phi], file_load_vector=[abs(p[1]) for p in reversed(M.PUSHOVER_LOADS)], heights=f.h, H=f.H,
                               n_gravity_loads=len(M.GRAVITY_LOADS), n_pushover_loads=len(M.PUSHOVER_LOADS), floor_gravity=fg, g=M.INPUT['g'])
    ops.wipe()
po = {}
for fn in ('pushover_4b_4cg.json', 'pushover_variants.json'):
    p = os.path.join(HERE, 'results', fn)
    if os.path.exists(p): po.update(json.load(open(p)))
h_ft = 648.0 / 12.0; Cs = 0.6 / (1.4 * 0.028 * h_ft ** 0.8 * 8.0)              # ASCE 7-10: SD1 = 0.6 g, R = 8, T = Cu Ta, Cu = 1.4, Ta = 0.028 h^0.8
out['design'] = dict(Cs=Cs, CuTa=1.4 * 0.028 * h_ft ** 0.8, note='assumed here: ASCE 7-10 equivalent lateral force, SDS = 1.0 g, SD1 = 0.6 g, R = 8')
for name, d in po.items():
    pts = d['po']; W = d['W']; vmax = max(pts, key=lambda r: r[1]); k = pts.index(vmax)
    d80 = next((r[0] for r in pts[k:] if r[1] < 0.8 * vmax[1]), None); d0 = next((r[0] for r in pts[k:] if r[1] <= 0.0), None)
    gl = out['models'][name]['gravity_load']
    out['models'][name]['pushover'] = dict(V_max=vmax[1], V_max_W=vmax[1] / W, roof_at_peak=vmax[0], roof_at_80=d80, roof_at_zero=d0, story_drifts_at_peak=vmax[2],
                                           overstrength_W_mass=vmax[1] / (Cs * W), overstrength_W_gravity=vmax[1] / (Cs * gl))
# hinge properties of the bare frame as distributed
class Rec:
    def uniaxialMaterial(self, *a): pass
    def element(self, *a): pass
F = ['SpringID', 'NodeI', 'NodeJ', 'E', 'Fy', 'Ix', 'd', 'htw', 'bftf', 'ry', 'L', 'Ls', 'Lb', 'My', 'PgPye', 'CompositeFlag', 'ConnectionType', 'Units']
for name in ('smf4b_model', 'smf4b_col2_model'):
    src = open(os.path.join(HERE, name + '.py')).read(); groups = {}
    for m in re.finditer(r'P\.Spring_IMK\(ops, (.*)\)', src):
        a = dict(zip(F, ast.literal_eval('(' + m.group(1) + ')'))); d = P.Spring_IMK(Rec(), *[a[k] for k in F]); s = str(a['SpringID']); fl, loc = int(s[2]), int(s[5])
        kind = 'column' if loc in (1, 3) else 'beam'; story = (fl if loc == 3 else fl - 1) if kind == 'column' else fl
        key = (kind, a['d'], a['My'], a['ConnectionType'])
        g = groups.setdefault(key, dict(kind=kind, d=a['d'], My_input=a['My'], type=a['ConnectionType'], n=0, where=set(), PgPye=[], My=[], McMy=[], theta_p=[], theta_pc=[], theta_u=[], res=[], Lambda=[]))
        g['n'] += 1; g['where'].add(story); g['PgPye'].append(a['PgPye'])
        for k, v in (('My', d['My_P']), ('McMy', d['McMyP']), ('theta_p', d['theta_p_P']), ('theta_pc', d['theta_pc_P']), ('theta_u', d['theta_u']), ('res', d['Res_P']), ('Lambda', d['Lmda'])): g[k].append(v)
    rows = []
    for g in groups.values():
        rows.append(dict(kind=g['kind'], d=g['d'], type=g['type'], n=g['n'], where=sorted(g['where']), **{k: [float(min(g[k])), float(max(g[k]))] for k in ('PgPye', 'My', 'McMy', 'theta_p', 'theta_pc', 'theta_u', 'res', 'Lambda')}))
    out['models'][name]['hinges'] = sorted(rows, key=lambda r: (r['kind'], -r['where'][0]))
json.dump(out, open(os.path.join(HERE, 'results', 'port_checks.json'), 'w'), indent=1)
m = out['models']['smf4b_model']
print('SMF4B: T %s; mode 1 %s; file vector %s; max difference %.1e' % (['%.3f' % t for t in m['T']], ['%.5f' % v for v in m['mode1']], m['file_load_vector'],
      max(abs(a - b) for a, b in zip(m['mode1'], m['file_load_vector']))))
for name, d in out['models'].items(): print('  %-18s T1 %.3f  %s' % (name, d['T'][0], 'pushover peak %.1f kip (%.3f W)' % (d['pushover']['V_max'], d['pushover']['V_max_W']) if 'pushover' in d else 'no pushover'))
for r in out['models']['smf4b_model']['hinges']: print('  ', r['kind'], r['d'], 'type', r['type'], 'n', r['n'], 'stories/floors', r['where'], 'My %.0f-%.0f' % tuple(r['My']), 'th_p %.4f-%.4f' % tuple(r['theta_p']), 'th_pc %.3f-%.3f' % tuple(r['theta_pc']), 'Lambda %.2f-%.2f' % tuple(r['Lambda']))
