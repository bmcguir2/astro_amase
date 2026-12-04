"""Reproduce the infrared CH3+ nu2/nu4 catalog from the Changala et al. 2023
PGOPHER fit, doi:10.5281/zenodo.8436408 (CC BY 4.0). No input spectrum needed.
Requires the PGOPHER 10.2.0 command line program (pgo).
"""
import argparse
import csv
import gzip
import hashlib
import io
import math
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from zipfile import ZipFile

MHZ_PER_CM = 29979.2458
K_PER_CM = 1.4387768775
ZIP_SHA = 'f38fd689640fd6114a45010913b4e6965a951892c2f9a681096beb583a4e5ae3'


def build(archive, output, pgo):
    if hashlib.sha256(archive.read_bytes()).hexdigest() != ZIP_SHA:
        raise ValueError('Unexpected source archive')
    with TemporaryDirectory() as directory, ZipFile(archive) as source:
        model = Path(directory)/'ch3.pgo'
        model.write_bytes(source.read('PGOPHERfiles/CH3+_simulation_esi.pgo'))
        def run(*args):
            return subprocess.check_output([pgo, *args, str(model)], text=True)
        lines = run('Mixture.Species.Jmax=25', 'Mixture.OThreshold=0', 'Mixture.PrintLevel=CSV',
                    'Mixture.ShowEstUnc=True', 'Mixture.IntensityUnits=EinsteinA')
        table = run('--qtable', 'Mixture.Species.Jmax=40')
    partition = {}
    for line in table.splitlines():
        fields = line.split()
        if len(fields) >= 3 and fields[0].replace('.','',1).isdigit() and float(fields[0]) <= 700:
            partition[float(fields[0])] = float(fields[1])
    rows = list(csv.DictReader(lines.splitlines()[1:]))
    rows = [r for r in rows if r['Molecule'] == 'CH3+_fitted' and float(r['A']) > 0]
    origin = min(float(row['Elower']) for row in rows)
    if not math.isclose(origin, 13.9760723616779) or not math.isclose(partition[300],384.173156):
        raise ValueError('Energy zero or partition sum disagrees with the fitted model.')
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator='\n')
    writer.writerow(['frequency_MHz','uncertainty_MHz','A_s-1','E_upper_K','g_upper','qn_upper','qn_lower'])
    for row in sorted(rows, key=lambda r: float(r['Position'])):
        pos = float(row['Position'])
        gu = (2*int(row["J'"])+1)*(4 if row["Sym'"].startswith('A') else 2)
        # An independent statistical-weight check from PGOPHER's polarized
        # strength and A coefficient for every included transition.
        inferred = 3.136189e-7 * pos**3 * 3 * float(row['Spol']) / float(row['A'])
        if not math.isclose(gu,inferred,rel_tol=.001):
            raise ValueError(f'Inconsistent upper degeneracy for {row["Label"]}')
        upper, lower = row['Label'].split(' - ',1)
        writer.writerow([f'{pos*MHZ_PER_CM:.6f}',f'{float(row["Est Unc"])*MHZ_PER_CM:.6f}',row['A'],
                         f'{(float(row["Eupper"])-origin)*K_PER_CM:.8f}',gu,upper.strip(),lower.strip()])
    with output.open('wb') as stream, gzip.GzipFile(filename='',fileobj=stream,mode='wb',mtime=0) as zipped:
        zipped.write(buf.getvalue().encode('ascii'))
    return partition, len(rows)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source_zip',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--pgo',default='pgo')
    args=parser.parse_args()
    print(build(args.source_zip,args.output,args.pgo))
