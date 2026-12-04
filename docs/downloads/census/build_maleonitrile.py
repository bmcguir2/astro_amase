"""Reproduce the unresolved ground-state catalog from Agúndez et al. (2024),
doi:10.1051/0004-6361/202451525, Table A.1, column "This work".
"""
import argparse
import gzip
import re
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

# Pickett IDs, coefficients and their published standard errors, all in MHz.
PARAMETERS = [
    (10000, 7389.5215, .0014), (20000, 2672.59327, .00085), (30000, 1959.52286, .00091),
    (200, -.0032566, .0000016), (1100, .0216019, .0000019), (2000, -.046324, .000022),
    (40100, -.00118701, .00000014), (41000, -.0037917, .0000028),
    (300, .0176e-6, .001e-6), (1200, -.0532e-6, .0039e-6), (2100, -.487e-6, .014e-6),
    (3000, 2.98e-6, .16e-6), (40200, .007386e-6, .00009e-6),
    (41100, .0346e-6, .0033e-6), (42000, .404e-6, .028e-6),
    (2200, .088e-9, .010e-9), (4000, -4.62e-9, .48e-9), (41200, .0312e-9, .0055e-9),
]
CHECK = [32834.020, 33839.817, 36961.959, 37542.932, 41003.566, 41330.441, 44991.836, 45172.060]


def calculate(work, jmax, qref, parameters=PARAMETERS):
    params = ['maleonitrile', f'{len(parameters)} 0 0 0 0 1 1 1', f'a 1 1 0 {jmax} 0 2 7 5 1 -1 0']
    params.extend(f'{code} {value} {error}' for code, value, error in parameters)
    (work / 'male.var').write_text('\n'.join(params) + '\n')
    (work / 'male.int').write_text(f'maleonitrile\n0 990301 {qref} 0 {jmax} -15 -15 116 300\n002 5.32\n')
    subprocess.run(['spcat', 'male'], cwd=work, check=True, stdout=subprocess.DEVNULL)
    output = (work / 'male.out').read_text().split('TEMPERATURE - Q(SPIN-ROT.)')[-1]
    return {float(t):float(q) for t,q in re.findall(r'^\s*([\d.]+)\s+([\d.]+)\s+[\d.]+\s*$', output, re.M)}


def build(destination):
    with TemporaryDirectory() as folder:
        work = Path(folder)
        # Converge Q separately from the smaller J,Ka range of the measured spectrum.
        q = calculate(work, 180, 1, PARAMETERS[:3])
        calculate(work, 69, q[300])
        selected = []
        for row in (work / 'male.cat').read_text().splitlines():
            f = float(row[:13])
            if not 5000 <= f <= 116000:
                continue
            j, ka, kc = (int(row[i:i+2]) for i in (55,57,59))
            if max(ka,int(row[69:71])) > 16:
                continue
            assert int(row[41:44]) == (2*j+1)*(7 if (ka+kc)%2 else 5)
            # The paper supplies marginal parameter uncertainties, but no covariance.
            # Use the diagonal propagation with the measured 41.1 kHz rms as a floor.
            selected.append(row[:13] + f'{max(.0411,float(row[13:21])):8.4f}' + row[21:])
        frequencies = [float(row[:13]) for row in selected]
        for ref in CHECK:
            if min(abs(f-ref) for f in frequencies) > .06:
                raise ValueError(f'Unreproduced published centroid {ref}')
        with destination.open('wb') as stream, gzip.GzipFile(filename='',mode='wb',fileobj=stream,mtime=0) as zipped:
            zipped.write(('\n'.join(selected)+'\n').encode('ascii'))
    return q, len(selected)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    print(build(parser.parse_args().output))
