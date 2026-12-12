"""Effect of the analysis sequence of SMF4B.tcl on the gravity loading (finding 7 of README.md).

After the eigenvalue analysis the original file runs one static step with 'integrator LoadControl 1' (it makes the recorders
write the mode shapes) and only then defines and applies the gravity loads, a Linear pattern, in 10 steps of 0.1.  The static
step leaves the pseudo-time at 1.0, so the load factor of the gravity pattern ends at 2.0.  This script takes the translated
model through both sequences,

    'once'  : eigenvalues -> gravity in 10 steps of 0.1                      (smf_run.prepare; every analysis of the paper)
    'twice' : eigenvalues -> one static step (LoadControl 1) -> the same gravity analysis  (the sequence of the file)

and stores for each the pseudo-time before the gravity analysis, the sum of the vertical reactions, the first period after
gravity, the pushover curve and the response to the record distributed with the model (NR94cnp.txt, scale 1.0, analysis step
0.005 s, 10 s of free vibration, as in the check package of tcl_check/).

usage: python gravity_sequence.py <NR94cnp.txt of the original repository>      ->  results/gravity_sequence.json
It was established with the translation in OpenSeesPy; whether a Tcl run of the original file does the same is what the
package in tcl_check/ is meant to confirm."""
import os, sys, json, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
import openseespy.opensees as ops
import smf4b_model as M
from smf_run import Frame

gm = np.array(open(sys.argv[1]).read().split(), float)           # ground acceleration in g at 0.01 s

def start(seq):
    ops.wipe()
    f = Frame(M).build(); T0 = f.eigen(4)
    if seq == 'twice':                                           # the static step of the file (its lines 436-440)
        ops.constraints('Plain'); ops.algorithm('Newton'); ops.integrator('LoadControl', 1); ops.analysis('Static')
        assert ops.analyze(1) == 0
    t_before = ops.getTime()
    assert f.gravity() == 0
    return f, T0, t_before

out = dict(openseespy=ops.version(), record=os.path.basename(sys.argv[1]), record_points=int(len(gm)), record_peak_g=float(np.abs(gm).max()), sequences={})
for seq in ('once', 'twice'):
    t0 = time.time()
    f, T0, t_before = start(seq)
    d = dict(T_before_gravity=T0, pseudo_time_before_gravity=t_before, nominal_gravity_kip=f.W, sum_vertical_reactions_kip=float(sum(f.Rv)),
             seismic_weight_kip=f.mass * M.INPUT['g'])
    d['T_after_gravity'] = f.eigen(4)
    # pushover with the lateral load vector of the file
    f, _, _ = start(seq)
    po = f.pushover(drift_max=0.10, dincr=0.005, every=20)
    vmax = max(po, key=lambda r: r[1]); k = po.index(vmax)
    d['pushover'] = dict(V_max_kip=vmax[1], V_max_W=vmax[1] / d['seismic_weight_kip'], roof_at_peak=vmax[0],
                         roof_at_80=next((r[0] for r in po[k:] if r[1] < 0.8 * vmax[1]), None), roof_at_zero=next((r[0] for r in po[k:] if r[1] <= 0.0), None),
                         step_repairs=f.po_fails, curve=[[r[0], r[1]] for r in po])
    # the record distributed with the model, unscaled
    f, _, _ = start(seq)
    r = f.dynamic(gm, 0.01, scale=1.0, zeta=0.02, sdr_collapse=0.15, t_free=10.0, dt_analysis=0.005, max_wall=1800.0)
    d['record'] = dict(status=r['status'], peak_story_drift=r['psdr'], residual_story_drift=r['resid'], peak_floor_acc_g=r['pfa'], fallbacks=r['fallbacks'])
    d['wall_s'] = time.time() - t0
    out['sequences'][seq] = d
    print('%-5s pseudo-time before gravity %.1f; reactions %.2f kip (loads %.2f); T1 after gravity %.3f s; pushover %.1f kip at %.2f%%, 80%% at %.2f%%, zero at %.2f%%; '
          'record: %s, peak story drifts %s %%, residual %s %%' % (seq, t_before, d['sum_vertical_reactions_kip'], f.W, d['T_after_gravity'][0], vmax[1], 100 * vmax[0],
          100 * d['pushover']['roof_at_80'], 100 * d['pushover']['roof_at_zero'], r['status'], ' '.join('%.2f' % (100 * v) for v in r['psdr']),
          ' '.join('%.2f' % (100 * v) for v in r['resid'])))
ops.wipe()
json.dump(out, open(os.path.join(HERE, 'results', 'gravity_sequence.json'), 'w'), indent=1)
