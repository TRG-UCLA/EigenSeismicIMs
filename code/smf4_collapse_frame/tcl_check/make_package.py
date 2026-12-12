"""Assembles the check package. Usage: python -I make_package.py <repo root> <package folder> <reference root> <work folder>"""
import sys, os, shutil, hashlib, json
REPO, PKG, REF, WORK = sys.argv[1:5]
SRC = os.path.join(REPO, 'Models and Tcl Files'); RUN = os.path.join(PKG, 'run_here')
sha = lambda p: hashlib.sha256(open(p, 'rb').read()).hexdigest()
# 1. unmodified copy of the original folder, with the licence
orig = {}
for fn in sorted(os.listdir(SRC)):
    shutil.copy2(os.path.join(SRC, fn), os.path.join(RUN, fn)); orig[fn] = sha(os.path.join(RUN, fn))
shutil.copy2(os.path.join(REPO, 'LICENSE'), os.path.join(RUN, 'LICENSE_GPL3_of_the_original_files.txt'))
shutil.copy2(os.path.join(REPO, 'README.md'), os.path.join(RUN, 'README_of_the_original_repository.md'))
# 2. the four check files: the original SMF4B.tcl with the run switches changed
raw = open(os.path.join(SRC, 'SMF4B.tcl'), 'rb').read(); nl = b'\r\n' if b'\r\n' in raw else b'\n'
txt = raw.decode('latin-1')
def rep(s, a, b):
    assert s.count(a) == 1, (a, s.count(a)); return s.replace(a, b)
NL = nl.decode()
log = {}
for mode in ('PO', 'EQ'):
    for seq in ('as_distributed', 'gravity_once'):
        s = txt; changes = []
        s = rep(s, 'set  ShowAnimation 1;', 'set  ShowAnimation 0;'); changes.append('ShowAnimation 1 -> 0')
        s = rep(s, 'set MainFolder "ResultsMainFolder";', 'set MainFolder "Results_%s_%s";' % (mode, seq)); changes.append('MainFolder "ResultsMainFolder" -> "Results_%s_%s"' % (mode, seq))
        if mode == 'PO':
            s = rep(s, 'set  EQ 1;', 'set  EQ 0;'); s = rep(s, 'set  PO 0;', 'set  PO 1;'); changes += ['EQ 1 -> 0', 'PO 0 -> 1']
            s = rep(s, 'source SolutionAlgorithm.tcl;', 'source SolutionAlgorithm_check.tcl;')
            changes.append('SolutionAlgorithm.tcl -> SolutionAlgorithm_check.tcl, a copy with one added line that ends the pushover loop once the target roof displacement is passed')
        if seq == 'gravity_once':
            a = 'integrator LoadControl 1;' + NL + 'analysis Static;' + NL + 'analyze 1;' + NL
            s = rep(s, a, a + 'loadConst -time 0.0;' + NL); changes.append('line "loadConst -time 0.0;" added after the static step that follows the eigenvalue analysis')
        head = ('# ' + '-' * 98 + NL +
                '# CHECK COPY of SMF4B.tcl (github.com/amaelkady/OpenSEES_Models_SMF, commit fa44621, GNU GPL v3).' + NL +
                '# Modified on 2026-11-23 for a comparison with an OpenSeesPy translation. Changes to the original file:' + NL +
                ''.join('#   - %s' % c + NL for c in changes) +
                '# Nothing else is changed. The original file is SMF4B.tcl in this folder.' + NL +
                '# ' + '-' * 98 + NL)
        fn = 'SMF4B_check_%s_%s.tcl' % (mode, seq)
        open(os.path.join(RUN, fn), 'wb').write((head + s).encode('latin-1'))
        log[fn] = changes
        os.makedirs(os.path.join(RUN, 'Results_%s_%s' % (mode, seq), 'EigenAnalysis'), exist_ok=True)
        open(os.path.join(RUN, 'Results_%s_%s' % (mode, seq), 'EigenAnalysis', 'eigenvector_files_are_written_here.txt'), 'w').write(
            'The model file writes the eigenvector files into this folder; OpenSees does not create the folder itself.\n')
# 2b. copy of the pushover loop that ends: the original loop never updates controlDisp, so it starts a new batch of steps for as long as steps converge
sa = open(os.path.join(SRC, 'SolutionAlgorithm.tcl'), 'rb').read().decode('latin-1'); nl2 = '\r\n' if '\r\n' in sa else '\n'
a_ = '    set currentTime [getTime]' + nl2 + ' }'
assert sa.count(a_) == 1 and sa.rstrip().endswith('}')
sa2 = sa.replace(a_, '    set controlDisp [nodeDisp $CtrlNode $CtrlDOF];' + nl2 + '    set currentTime [getTime]' + nl2 + ' }')
head2 = ('# ' + '-' * 98 + nl2 + '# CHECK COPY of SolutionAlgorithm.tcl (github.com/amaelkady/OpenSEES_Models_SMF, commit fa44621, GNU GPL v3).' + nl2 +
         '# Modified on 2026-11-23: one line added at the end of the loop, "set controlDisp [nodeDisp $CtrlNode $CtrlDOF];",' + nl2 +
         '# so that the loop ends once the roof displacement has passed Dmax. Nothing else is changed.' + nl2 + '# ' + '-' * 98 + nl2)
open(os.path.join(RUN, 'SolutionAlgorithm_check.tcl'), 'wb').write((head2 + sa2).encode('latin-1'))
log['SolutionAlgorithm_check.tcl'] = ['one line added at the end of the while loop: set controlDisp [nodeDisp $CtrlNode $CtrlDOF];']
# 3. reference outputs of the translation, in the layout the check files produce
RP = os.path.join(PKG, 'reference_port')
for seq in ('as_distributed', 'gravity_once'):
    for mode in ('PO', 'EQ'):
        src = os.path.join(REF, seq, 'Results_%s' % mode); dst = os.path.join(RP, 'Results_%s_%s' % (mode, seq))
        if os.path.isdir(dst): shutil.rmtree(dst)
        shutil.copytree(src, dst)
        shutil.copy2(os.path.join(REF, seq, 'run_info_%s.json' % mode), os.path.join(RP, 'run_info_%s_%s.json' % (mode, seq)))
shutil.copy2(os.path.join(REF, 'gravity_once', 'EigenPeriod.out'), os.path.join(RP, 'EigenPeriod.out'))
assert open(os.path.join(REF, 'gravity_once', 'EigenPeriod.out')).read() == open(os.path.join(REF, 'as_distributed', 'EigenPeriod.out')).read()
# 4. scripts
shutil.copy2(os.path.join(WORK, 'compare_with_port.py'), os.path.join(PKG, 'compare_with_port.py'))
shutil.copy2(os.path.join(WORK, 'make_reference.py'), os.path.join(RP, 'how_these_files_were_made.py'))
# the originals are untouched
for fn, h in orig.items(): assert sha(os.path.join(RUN, fn)) == sha(os.path.join(SRC, fn)) == h
json.dump(dict(original_sha256=orig, check_files=log, line_ending='CRLF' if nl == b'\r\n' else 'LF'), open(os.path.join(WORK, 'package_log.json'), 'w'), indent=1)
print('original files copied:', len(orig), '| line ending:', 'CRLF' if nl == b'\r\n' else 'LF'); print(json.dumps(log, indent=1))
