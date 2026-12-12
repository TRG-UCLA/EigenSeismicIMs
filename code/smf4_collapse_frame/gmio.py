"""Reader for PEER NGA .AT2 acceleration files (2005 record set: header line 3 gives the units, line 4 NPTS and DT)."""
import re
import numpy as np
_NUM = re.compile(r'[-+]?(?:\d+\.?\d*|\.\d+)(?:[EeDd][-+]?\d+)?')

def read_at2(path):
    """Returns acceleration (g), dt (s), flag (0 ok, 1 = number of values differs from NPTS)."""
    with open(path, 'r', errors='replace') as f:
        h = [f.readline() for _ in range(4)]; body = f.read()
    mm = re.search(r'NPTS\s*=\s*(\d+)\s*,\s*DT\s*=\s*([0-9.Ee+-]+)', h[3], re.I)
    if mm: npts, dt = int(mm.group(1)), float(mm.group(2))
    else:
        tok = h[3].replace(',', ' ').split(); npts, dt = int(tok[0]), float(tok[1])
    if 'UNITS OF G' not in h[2].upper(): raise ValueError('unexpected units line: ' + h[2].strip())
    try: a = np.array(body.split(), float)
    except ValueError: a = np.array([x.replace('D', 'E').replace('d', 'e') for x in _NUM.findall(body)], float)
    if len(a) < 0.98 * npts: raise ValueError('only %d of %d values' % (len(a), npts))
    return a[:npts], dt, int(len(a) != npts)
