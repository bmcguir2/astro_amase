"""Generate ground-state SPCAT catalogs in the range of the published fits.

The A-reduced constants, their printed uncertainties, and dipoles come from
Cernicharo et al. A&A 655 L1 (2021), Table A.3 and section 3.1 (ECP), and
A&A 705 L7 (2026), Table 1 (CNACY). The ground-state partition sum includes
all rigid asymmetric-rotor levels with a converged high-J tail, including
the factor of three for 14N in the hyperfine-resolved CNACY catalogs.
"""
import argparse
import gzip
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
from scipy.linalg import eigvalsh_tridiagonal


# A, B, C, DJ, DJK, DK, delta_J, delta_K in MHz, followed by chi_aa, chi_bb.
MODELS = {
    '1-ecp': ([8374.116982,1879.206888,1549.117494,6.643e-5,2.4271e-3,0,1.6858e-5,13.04e-4],
              [.000777,.000286,.000236,.162e-5,.0154e-3,0,.0645e-5,1.06e-4], [.81,.32],14,3),
    '2-ecp': ([8262.3708,1876.252295,1543.194285,5.646e-5,2.5219e-3,0,1.0217e-5,6.98e-4],
              [.0015,.000342,.000305,.179e-5,.0288e-3,0,.0707e-5,1.13e-4], [1.11,.37],14,3),
    '3-cnacy': ([1474.40292,609.379261,431.251541,5.137e-6,27.0e-6,8.26e-6,1.632e-6,25.5e-6,-3.7703,1.7793],
                [.00036,.000010,.000045,.054e-6,1.4e-6,0,.027e-6,1.1e-6,.0054,.0059], [5.1,1.1],44,9),
    '4-cnacy': ([1450.7961,565.36786,406.89630,3.017e-6,28.7e-6,7.48e-6,.91e-6,22.36e-6,-4.1770,2.274],
                [.0035,.00017,.00011,.047e-6,2.9e-6,0,0,0,.0086,.011], [5.3,.1],43,6),
}
TEMPERATURES = np.array([2.725,5.,9.375,18.75,37.5,75.,150.,225.,300.])
MHZ_TO_K = 4.79924307336622e-5
FIT_RMS = {'1-ecp': .0083, '2-ecp': .0160, '3-cnacy': .0142, '4-cnacy': .0172}


def partition(abc, nitrogen):
    a,b,c = np.array(abc)*MHZ_TO_K
    result = np.zeros(len(TEMPERATURES))
    for j in range(1000):
        jj = j*(j+1)
        # Once this bound is negligible, contributions decrease exponentially.
        if j>0 and (2*j+1)**2*np.exp(-c*jj/300) < 1e-12:
            return result*(3 if nitrogen else 1)
        for parity in (0,1):
            k = np.arange(-j+parity,j+1,2)
            if not k.size:
                continue
            diag = (b+c)*.5*(jj-k*k) + a*k*k
            u = k[:-1]
            off = .25*(b-c)*np.sqrt((jj-u*(u+1))*(jj-(u+1)*(u+2)))
            levels = eigvalsh_tridiagonal(diag,off,lapack_driver='sterf') if off.size else diag
            result += (2*j+1)*np.exp(-levels[:,None]/TEMPERATURES).sum(axis=0)
    raise ArithmeticError('Ground-state partition sum did not converge.')


def build(name, output):
    values,errors,dipoles,jmax,kamax = MODELS[name]
    nitrogen = len(values)==10
    q = partition(values[:3],nitrogen)
    rows = []
    for index,code in enumerate([10000,20000,30000,200,1100,2000,40100,41000]):
        if values[index]:
            rows.append((code,values[index]*(1 if index<3 else -1),errors[index]))
    if nitrogen:
        # With a traceless quadrupole tensor, chi_bb - chi_cc = chi_aa + 2 chi_bb.
        rows.extend([(110010000,1.5*values[-2],1.5*errors[-2]),
                     (110040000,(values[-2]+2*values[-1])/4,np.hypot(errors[-2],2*errors[-1])/4)])
    with TemporaryDirectory() as tmp:
        work=Path(tmp)
        lines=[name,f'{len(rows)} 1000 0 0 0 1000000 1 1',f'a {3 if nitrogen else 1} 1 0 {jmax+2} 0 1 1 1 1 1 0']
        # SPCAT defaults to diagonal parameter errors when covariance is absent.
        lines += [f'{code:12} {v:.14g} {max(s,1e-20):.12g}' for code,v,s in rows]
        (work/'model.var').write_text('\n'.join(lines)+'\n')
        (work/'model.int').write_text(f'{name}\n0 91 {q[-1]:.8f} 0 {jmax+1} -20 -20 50 300\n'
                                       f'001 {dipoles[0]}\n002 {dipoles[1]}\n')
        subprocess.run(['spcat','model'],cwd=work,check=True,stdout=subprocess.DEVNULL)
        result=[]
        for line in (work/'model.cat').read_text().splitlines():
            if max(int(line[55:57]),int(line[67:69]))>jmax or max(int(line[57:59]),int(line[69:71]))>kamax:
                continue
            error = max(float(line[13:21]), FIT_RMS[name])
            result.append(line[:13]+f'{error:8.4f}'+line[21:])
    path=output/(name+'.cat.gz')
    with path.open('wb') as stream, gzip.GzipFile(filename='',fileobj=stream,mode='wb',mtime=0) as zipped:
        zipped.write(('\n'.join(result)+'\n').encode('ascii'))
    return dict(temperatures=TEMPERATURES.tolist(),q=q.tolist(),lines=len(result))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('output',type=Path)
    args=p.parse_args()
    for model in MODELS:
        print(model,json.dumps(build(model,args.output)),flush=True)
