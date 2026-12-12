"""Reference output of the OpenSeesPy translation of SMF4B.tcl, written with the recorder commands of the original file.

    python make_reference.py <folder of the translation> <SMF4B.tcl> <NR94cnp.txt> <output folder> <PO|EQ> <as_distributed|gravity_once>

The translated model (smf4b_model.py) is taken through the sequence of SMF4B.tcl:
    recorders -> eigenvalue analysis (4 modes) -> one static step with LoadControl 1 (lines 436-440 of the file)
    -> gravity in 10 steps of 0.1 -> loadConst -time 0 -> pushover (PO) or response history with NR94cnp at scale 1.0 (EQ).
'as_distributed' keeps that sequence.  In it the static step leaves the pseudo-time at 1.0, so the Linear gravity pattern ends
at a load factor of 2.0 and the gravity loads are applied twice.  'gravity_once' adds 'loadConst -time 0.0' after the static
step, so that the gravity loads are applied once; this is the loading used for the paper.
The recorder commands are read from SMF4B.tcl as text, so the output files have the names and columns of the original.
Two exceptions: the element-force recorders are left out, and the four story-drift files are written from recorded floor
displacements, because the Drift recorder does not initialise in OpenSeesPy 3.8.0 (the files have the content the Drift
recorder writes: one drift ratio per analysis step)."""
import sys, os, re, math, json, shlex, time

PKG, TCL, GMFILE, OUT, MODE, SEQ = sys.argv[1:7]
assert MODE in ('PO', 'EQ') and SEQ in ('as_distributed', 'gravity_once')
sys.path.insert(0, PKG)
import numpy as np
import openseespy.opensees as ops
import smf4b_model as M
from smf_run import Frame, SUPPORTS

MAIN = 'Results_%s' % MODE; SUB = 'ResultsSubFolder'
os.makedirs(os.path.join(OUT, MAIN, SUB), exist_ok=True); os.makedirs(os.path.join(OUT, MAIN, 'EigenAnalysis'), exist_ok=True)
tcl = open(TCL, errors='replace').read().splitlines()
gm = np.array(open(GMFILE).read().split(), float)
os.chdir(OUT)

def num(tok):
    try: return int(tok)
    except ValueError:
        try: return float(tok)
        except ValueError: return tok

ops.wipe()
f = Frame(M).build()
nrec = 0; drift = []
for line in tcl:                                              # recorder commands of the original, in their order
    if not line.strip().startswith('recorder'): continue
    for cmd in line.split(';'):
        cmd = cmd.strip()
        if not cmd.startswith('recorder'): continue
        cmd = cmd.replace('$MainFolder', MAIN).replace('$SubFolder', SUB)
        tok = [num(t) for t in shlex.split(cmd)[1:]]
        if tok[0] == 'Element': continue                      # element forces are not part of the comparison
        if tok[0] == 'Drift':                                 # the Drift recorder does not initialise in OpenSeesPy 3.8.0: written below from displacements
            drift.append((tok[tok.index('-file') + 1], tok[tok.index('-iNode') + 1], tok[tok.index('-jNode') + 1])); continue
        ops.recorder(*tok); nrec += 1
dnodes = sorted({n for d in drift for n in d[1:]})
ops.recorder('Node', '-file', os.path.join(MAIN, SUB, '_disp_for_drift.out'), '-precision', 12, '-node', *dnodes, '-dof', 1, 'disp')
ycoord = {n: ops.nodeCoord(n)[1] for n in dnodes}

T = f.eigen(4)                                               # before gravity, as in the file
with open('EigenPeriod.out', 'w') as fh:
    for t in T: fh.write('%s\n' % (round(t * 1000.0) / 1000.0))
ops.constraints('Plain'); ops.algorithm('Newton'); ops.integrator('LoadControl', 1); ops.analysis('Static'); ok0 = ops.analyze(1)
if SEQ == 'gravity_once': ops.loadConst('-time', 0.0)
t_before = ops.getTime()
okg = f.gravity(); grav = sum(f.Rv)                         # f.Rv: vertical reactions at the six supports after gravity
info = dict(mode=MODE, sequence=SEQ, recorders=nrec, periods=T, time_before_gravity=t_before, gravity_ok=okg, sum_vertical_reactions_kip=grav,
            nominal_gravity_kip=f.W, openseespy=ops.version())
t0 = time.time()
if MODE == 'PO':
    out = f.pushover(drift_max=0.10, dincr=0.005, every=20)
    V = np.array([o[1] for o in out]); r = np.array([o[0] for o in out]); i = int(np.argmax(V))
    info.update(steps_with_fallback=f.po_fails, peak_base_shear_kip=float(V[i]), roof_drift_at_peak=float(r[i]), roof_drift_end=float(r[-1]))
else:
    res = f.dynamic(gm, 0.01, scale=1.0, zeta=0.02, sdr_collapse=0.15, t_free=10.0, dt_analysis=0.005, max_wall=1800.0)
    info.update(status=res['status'], t_end=res['t'], peak_story_drift=res['psdr'], peak_egf_drift=res['psdr_egf_max'], fallbacks=res['fallbacks'],
                rayleigh=f.ray, gm_points=int(len(gm)), gm_peak_g=float(np.abs(gm).max()))
info['wall_s'] = time.time() - t0
ops.wipe()                                                    # closes the recorder files
U = np.loadtxt(os.path.join(MAIN, SUB, '_disp_for_drift.out'), ndmin=2); col = {n: k for k, n in enumerate(dnodes)}
for fn, ni, nj in drift:                                      # same content as 'recorder Drift -iNode i -jNode j -dof 1 -perpDirn 2': one drift ratio per step
    np.savetxt(fn, (U[:, col[nj]] - U[:, col[ni]]) / (ycoord[nj] - ycoord[ni]), fmt='%.6g')
os.remove(os.path.join(MAIN, SUB, '_disp_for_drift.out'))
info['drift_files'] = [d[0] for d in drift]; info['steps_recorded'] = int(len(U))
json.dump(info, open('run_info_%s.json' % MODE, 'w'), indent=1)
print(json.dumps(info))
