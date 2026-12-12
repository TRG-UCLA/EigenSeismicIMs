"""One-off translator: reads the model-definition part of an Elkady-Lignos archetype file (e.g. SMF4B.tcl) AS TEXT and
writes a flat OpenSeesPy module with every command spelled out with numerical arguments. No Tcl interpreter is used:
the file uses only `set`, numerical `[expr ...]` and the commands listed in EMIT below, and anything else stops the script.
Arithmetic follows Tcl's expr rules (integer/integer division floors).
usage: python -I port_smf.py <SMFxx.tcl> <out.py> <name>"""
import re, ast, sys, math, hashlib

def tclnum(s):
    return int(s) if re.fullmatch(r'[-+]?\d+', s) else float(s)

def tdiv(a, b):
    return a // b if isinstance(a, int) and isinstance(b, int) else a / b

FUNCS = {'pow': lambda a, b: math.pow(a, b), 'abs': abs, 'max': max, 'min': min, 'sqrt': math.sqrt, 'asin': math.asin, 'log': math.log, 'exp': math.exp}

def tcl_expr(text, V):
    py = re.sub(r'\$(\w+)', r'\1', text.strip())
    def ev(n):
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)): return n.value
        if isinstance(n, ast.Name): return V[n.id]
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, (ast.USub, ast.UAdd)):
            v = ev(n.operand); return -v if isinstance(n.op, ast.USub) else v
        if isinstance(n, ast.BinOp):
            a, b = ev(n.left), ev(n.right)
            if isinstance(n.op, ast.Add): return a + b
            if isinstance(n.op, ast.Sub): return a - b
            if isinstance(n.op, ast.Mult): return a * b
            if isinstance(n.op, ast.Div): return tdiv(a, b)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in FUNCS:
            return FUNCS[n.func.id](*[ev(a) for a in n.args])
        raise ValueError('unsupported expression: ' + text)
    return ev(ast.parse(py, mode='eval').body)

def tokens(cmd):
    """split a command into words, keeping [ ... ] together"""
    out, i, n = [], 0, len(cmd)
    while i < n:
        if cmd[i].isspace(): i += 1; continue
        if cmd[i] == '[':
            d, j = 0, i
            while j < n:
                if cmd[j] == '[': d += 1
                elif cmd[j] == ']':
                    d -= 1
                    if d == 0: break
                j += 1
            out.append(cmd[i:j + 1]); i = j + 1
        else:
            j = i
            while j < n and not cmd[j].isspace(): j += 1
            out.append(cmd[i:j]); i = j
    return out

def value(tok, V):
    if tok.startswith('[expr') and tok.endswith(']'): return tcl_expr(tok[5:-1], V)
    if tok.startswith('$'): return V[tok[1:]]
    return tclnum(tok)

def commands(lines):
    for ln in lines:
        s = ln.strip()
        if not s or s.startswith('#'): continue
        for c in s.split(';'):
            c = c.strip()
            if c and not c.startswith('#'): yield c

OVERRIDE = {}

def main(src, dst, name):
    raw = open(src, encoding='latin-1').read()
    L = raw.split('\n')
    V = {}
    out, cnt = [], {}
    def emit(s, key):
        out.append('    ' + s); cnt[key] = cnt.get(key, 0) + 1
    A = lambda vals: ', '.join(repr(v) for v in vals)
    # ---- limits of the parts, found from the file's own section headers
    idx = lambda pat, start=0: next(i for i in range(start, len(L)) if re.search(pat, L[i]))
    i_in = idx(r'^#\s*INPUT'); i_rec = idx(r'RECORDERS'); i_mass = idx(r'NODAL MASS'); i_eig = idx(r'EIGEN VALUE ANALYSIS|Eigen|EIGEN', i_mass)
    i_grav = idx(r'pattern Plain 100 Linear'); i_po = idx(r'pattern Plain 222 Linear'); i_eq = idx(r'^\s*if\s*\{\$EQ==1\}')
    head = [c for c in commands(L[:i_in]) if c.startswith('set ')]
    for c in head:
        t = tokens(c)
        if len(t) == 3 and re.fullmatch(r'[-+.\dEe]+', t[2] or ''): V[t[1]] = tclnum(t[2])
    body = list(commands(L[i_in:i_rec])) + list(commands(L[i_mass:i_eig]))
    skipped = []
    for c in body:
        t = tokens(c); w = t[0]
        if w == 'set':
            if len(t) == 3:
                if t[2].startswith('[list'): continue
                V[t[1]] = OVERRIDE[t[1]] if t[1] in OVERRIDE else value(t[2], V)
            elif len(t) == 2: pass
            else: raise ValueError(c)
        elif w in ('global', 'variable', 'puts', 'constraints'):
            if w == 'variable' and len(t) == 3: V[t[1]] = value(t[2], V)
        elif w == 'Generate_lognrmrand': V['xRandom'] = value(t[1], V)     # median kept (the original draws with sigma_ln = 1e-9)
        elif w == 'uniaxialMaterial':
            if t[1] == 'Elastic': emit("ops.uniaxialMaterial('Elastic', %s)" % A([value(x, V) for x in t[2:]]), 'uniaxialMaterial Elastic')
            else: skipped.append(c)
        elif w == 'geomTransf': emit("ops.geomTransf(%r, %s)" % (t[1], A([value(x, V) for x in t[2:]])), 'geomTransf')
        elif w == 'node': emit("ops.node(%s)" % A([value(x, V) for x in t[1:]]), 'node')
        elif w == 'element': emit("ops.element(%r, %s)" % (t[1], A([value(x, V) for x in t[2:]])), 'element ' + t[1])
        elif w in ('Spring_IMK', 'Spring_PZ', 'ConstructPanel_Rectangle', 'Spring_Rigid', 'Spring_Zero', 'Spring_Pinching'):
            vals = [value(x, V) for x in t[1:]]
            if w == 'Spring_IMK' and 'COLUMN_TYPE' in OVERRIDE and t[-3] == '0':     # variant: column springs (written with a literal 0 composite flag)
                vals[-2] = OVERRIDE['COLUMN_TYPE']
            emit("P.%s(ops, %s)" % (w, A(vals)), w)
        elif w in ('fix', 'equalDOF'): emit("ops.%s(%s)" % (w, A([value(x, V) for x in t[1:]])), w)
        elif w == 'mass': emit("ops.mass(%s)" % A([value(x, V) for x in t[1:]]), 'mass')
        else: raise ValueError('unhandled command: ' + c)
    V.pop('xRandom', None)
    if 'fy' not in V or isinstance(V['fy'], str): raise ValueError('fy')
    def loads(i0):
        r = []
        for c in commands(L[i0 + 1:]):
            if c.startswith('}'): break
            t = tokens(c)
            if t[0] != 'load': raise ValueError(c)
            r.append(tuple(value(x, V) for x in t[1:]))
        return r
    grav, push = loads(i_grav), loads(i_po)
    eq = list(commands(L[i_eq:]))
    reg = {}
    for c in eq:
        t = tokens(c)
        if t[0] == 'region':
            k = t.index('-rayleigh'); reg[int(t[1])] = (t[2], [int(x) for x in t[3:k]], t[k + 1:])
    dyn = next(c for c in eq if c.startswith('DynamicAnalysisCollapseSolverX'))
    lst = lambda nm: [int(x) for x in re.search(r'set %s \[list ([\d ]+)\]' % nm, raw).group(1).split()]
    ctrl = int(re.search(r'set CtrlNode (\d+)', raw).group(1))
    hdr = ['"""%s: OpenSeesPy port of %s from github.com/amaelkady/OpenSEES_Models_SMF (Elkady and Lignos, 2019; GPL-3.0).' % (name, src.split('/')[-1]),
           'Written by port_smf.py from the text of the original file (sha256 %s); every command of the model-definition' % hashlib.sha256(raw.encode('latin-1')).hexdigest()[:16],
           'part is spelled out below in the original order. Units: kip, inch, second. This file is a derivative of a GPL-3.0 work.' + (' VARIANT, not the original: %r.' % OVERRIDE if OVERRIDE else '') + '"""',
           '', 'def build(ops, P):', '    ops.wipe()', "    ops.model('basic', '-ndm', 2, '-ndf', 3)"]
    tail = ['', 'INPUT = %r' % {k: V[k] for k in sorted(V) if isinstance(V[k], (int, float))},
            'GRAVITY_LOADS = %r' % grav, 'PUSHOVER_LOADS = %r' % push, 'PUSHOVER_CTRL_NODE = %d' % ctrl,
            'MF_FLOOR_NODES = %r' % lst('MF_FloorNodes'), 'EGF_FLOOR_NODES = %r' % lst('EGF_FloorNodes'),
            'REGION_ELASTIC_ELEMENTS = %r' % reg[1][1], 'REGION_MASS_NODES = %r' % reg[2][1], 'REGION_SPRING_RANGE = %r' % reg[3][1],
            'REGIONS_AS_WRITTEN = %r' % {k: (v[0], v[2]) for k, v in reg.items()},
            'DYNAMIC_CALL = %r' % dyn, 'COUNTS = %r' % cnt, 'NOT_PORTED = %r' % skipped, '']
    open(dst, 'w').write('\n'.join(hdr + out + tail))
    for k in sorted(cnt): print('%5d  %s' % (cnt[k], k))
    print('gravity loads', len(grav), 'sum Fy', round(sum(g[2] for g in grav), 3), '| pushover loads', len(push), '| not ported:', skipped)
    print('regions:', {k: (v[0], len(v[1]), v[2]) for k, v in reg.items()})
    print('dynamic call:', dyn)

if __name__ == '__main__':
    for kv in sys.argv[4:]:                       # optional NAME=VALUE pairs that replace `set NAME ...` of the original (variants)
        k, v = kv.split('='); OVERRIDE[k] = tclnum(v)
    main(*sys.argv[1:4])
    if OVERRIDE: print('VARIANT with', OVERRIDE)
