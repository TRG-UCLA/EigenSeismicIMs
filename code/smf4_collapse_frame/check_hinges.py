"""Hinge properties that the port passes to IMKBilin, and a hand check of the pushover strength (global sway mechanism, bare frame)."""
import os
HERE = os.path.dirname(os.path.abspath(__file__))
import sys, re, ast, json
sys.path.insert(0, HERE)
import smf_procs as P
class Rec:                      # stand-in for the OpenSees module: records what the procedures would define
    def __init__(self): self.mat = {}; self.ele = {}
    def uniaxialMaterial(self, kind, tag, *a): self.mat[tag] = (kind, a)
    def element(self, kind, tag, *a): self.ele[tag] = (kind, a)
name = sys.argv[1]
src = open(os.path.join(HERE, '%s.py' % name)).read()
F = ['SpringID', 'NodeI', 'NodeJ', 'E', 'Fy', 'Ix', 'd', 'htw', 'bftf', 'ry', 'L', 'Ls', 'Lb', 'My', 'PgPye', 'CompositeFlag', 'ConnectionType', 'Units']
rows = []
for m in re.finditer(r'P\.Spring_IMK\(ops, (.*)\)', src):
    a = dict(zip(F, ast.literal_eval('(' + m.group(1) + ')')))
    d = P.Spring_IMK(Rec(), *[a[k] for k in F]); rows.append((a, d))
def where(tag):
    s = str(tag); fl, ax, loc = int(s[2]), int(s[3]), int(s[5])          # 90FA0x: floor, axis, position (1 below, 3 above, 2 left, 4 right)
    return ('column' if loc in (1, 3) else 'beam'), fl, ax, loc
groups = {}
for a, d in rows:
    kind, fl, ax, loc = where(a['SpringID'])
    key = (kind, a['d'], a['Ix'], a['My'], a['ConnectionType'], a['CompositeFlag'], round(d['theta_p_P'], 5), round(d['theta_pc_P'], 5))
    groups.setdefault(key, []).append((a, d, fl, ax, loc))
print('%s: %d IMK springs' % (name, len(rows)))
print('  kind   n  floors  d[in]   My[k-in] type comp  Pg/Pye(range)   Mc/My  th_p    th_pc   th_u  res   Lambda  K[k-in/rad]')
for key, g in sorted(groups.items(), key=lambda kv: (kv[0][0], -max(x[2] for x in kv[1]))):
    a, d = g[0][0], g[0][1]; pg = [x[0]['PgPye'] for x in g]
    print('  %-6s %2d  %-6s  %5.1f  %9.1f   %d    %d   %.4f-%.4f   %.3f  %.4f  %.4f  %.2f  %.2f  %6.2f  %.3g' % (
        key[0], len(g), ','.join(str(f) for f in sorted(set(x[2] for x in g))), a['d'], d['My_P'], a['ConnectionType'], a['CompositeFlag'], min(pg), max(pg),
        d['McMyP'], d['theta_p_P'], d['theta_pc_P'], d['theta_u'], d['Res_P'], d['Lmda'], d['K']))
# hand check: global beam-sway mechanism under the file's lateral load pattern, first order, hinges at My
by = {a['SpringID']: (a, d) for a, d in rows}
push = {405103: 0.52567, 404103: 0.42889, 403103: 0.28636, 402103: 0.13418}
hts = {2: 180.0, 3: 336.0, 4: 492.0, 5: 648.0}
tot = sum(push.values()); arm = sum(v / tot * hts[int(str(k)[2])] for k, v in push.items())
Wint = 0.0
for tag, (a, d) in by.items():
    kind, fl, ax, loc = where(tag)
    if kind == 'beam': Wint += d['My_P'] * 240.0 / a['L']            # hinge rotation = sway angle x bay width / distance between hinges
    elif fl == 1: Wint += d['My_P']                                  # column bases
print('  hand check (global sway mechanism at My, first order): V = %.0f kip; with all hinges at capping (x1.1): %.0f kip; lever arm %.1f in' % (Wint / arm, 1.1 * Wint / arm, arm))
