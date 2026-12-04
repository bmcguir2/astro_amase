"""Rebuild the six published cis-NMF K_a ladder models.

The sky table re-zeros energy in each ladder (Zeng et al. 2025, Appendix B).
Each catalog therefore has its own ground-torsional partition sum and fitted
column. Kawashima et al. (2010), Table S5, provides resolved 14N components
below 31 GHz. Zeng et al., Table A1, supplies the unresolved frequencies,
reference intensities and ladder energies between 31 and 116 GHz.
"""
import argparse
from collections import defaultdict
import csv
from pathlib import Path

import numpy as np
from scipy.linalg import eigvalsh_tridiagonal
from sympy.physics.wigner import wigner_6j

HERE=Path(__file__).resolve().parent
T=np.array([2.725,5,9.375,18.75,37.5,75,150,225,300])
H_OVER_K=4.79924307336622e-5
DEBYE_TO_A=1.16395e-20
MUA=4.45
# Effective A, B, C (MHz) from the A-state Table A.1 centers, fit allowing
# quartic DJ and DJK. Use only the rigid part for partition/energy offsets.
ABC=(44473.15,4387.3965,4096.9316)


def energies(j):
    a,b,c=ABC
    jj=j*(j+1)
    parts=[]
    for parity in (0,1):
        k=np.arange(-j+parity,j+1,2)
        if not len(k):continue
        diagonal=.5*(b+c)*(jj-k*k)+a*k*k
        u=k[:-1]
        off=.25*(b-c)*np.sqrt((jj-u*(u+1))*(jj-(u+1)*(u+2)))
        parts.extend(eigvalsh_tridiagonal(diagonal,off,lapack_driver='sterf') if off.size else diagonal)
    return np.sort(parts)*H_OVER_K


def read(file):
    with (HERE/file).open() as stream:
        return list(csv.DictReader(stream))


def build(output):
    sky=read('cis_nmf_sky.csv')
    states=[energies(j) for j in range(250)]
    # The full rotational Q at 300 K is used only to invert the authors' log I.
    # Both torsional species have equal spin weights in this convention.
    full_q=2*sum((2*j+1)*np.exp(-es/300).sum() for j,es in enumerate(states))
    offsets=defaultdict(list)
    lines=defaultdict(list)
    for row in sky:
        j,k,kc=int(row['J']),int(row['Ka']),int(row['Kc'])
        f=float(row['GHz'])*1000
        symmetry=row['symmetry']
        upper=states[j][j+k-kc]
        quoted=max(float(row['Eu']),f*H_OVER_K)  # table energies are rounded to 0.1 K
        offsets[k,symmetry].append(upper-quoted)
        lower=upper-f*H_OVER_K
        g=2*j+1
        einstein=24025.1*DEBYE_TO_A*f*f*10**float(row['logI'])*full_q*np.exp(lower/300)/(g*-np.expm1(-f*H_OVER_K/300))
        independent=DEBYE_TO_A*f**3*MUA**2*(j*j-k*k)/(j*g)
        if abs(np.log10(einstein/independent))>.012:
            raise ValueError('Converted line differs from the measured-dipole intensity scale.')
        # Table A.1 prints 3,2,3 for the lower level of the 33.934793-GHz
        # line. Its measured Table S-5 assignment is 3,2,2.
        kl=2 if row['GHz']=='33.934793' else int(row['Kclow'])
        qu=f"{j},{k},{kc} {symmetry}"
        ql=f"{j-1},{k},{kl} {symmetry}"
        lines[k].append((f,.018,einstein,quoted,3*g,qu,ql))
    centers={key:min(np.median(vals), states[key[0]][max(0,2*key[0]-1)])
             for key,vals in offsets.items()}
    # A ladder may only have one quoted torsional symmetry (K_a=5).
    for k in lines:
        for s in 'AE':
            centers.setdefault((k,s),centers.get((k,{'A':'E','E':'A'}[s])))
    for row in read('cis_nmf_lab.csv'):
        j,fu,fl=int(row['J']),int(row['F']),int(row['Flow'])
        k=abs(int(row['Ka']))
        if j<=k:
            raise ValueError('Invalid R branch in laboratory data')
        s=row['symmetry']
        f=float(row['MHz'])
        if row['Kc']:
            kc=int(row['Kc'])
        else:
            # The E table uses signed K. Compare the frequency against both
            # asymmetric-rotor components to select its upper energy.
            choices=(j-k,j-k+1) if k else (j,)
            kc=min(choices,key=lambda c:abs((states[j][j+k-c]-states[j-1][j+k-c])/H_OVER_K-f))
        strength=(j*j-k*k)/j
        angular=(2*fl+1)*float(wigner_6j(j,fu,1,fl,j-1,1))**2
        einstein=DEBYE_TO_A*f**3*MUA**2*strength*angular
        upper=max(states[j][j+k-kc]-centers[k,s],f*H_OVER_K)
        lab_up=f"J={j},K={row['Ka']},F={fu} {s}"
        lab_low=f"J={j-1},K={row['Kalow']},F={fl} {s}"
        lines[k].append((f,.020,einstein,upper,2*fu+1,lab_up,lab_low))
    partitions={}
    for k,transitions in sorted(lines.items()):
        sums=np.zeros(len(T))
        for j in range(k,len(states)):
            for index in ([0] if k==0 else [2*k-1,2*k]):
                for s in 'AE':
                    en=max(0.,states[j][index]-centers[k,s])
                    # 14N has spin 1. Resolved rows above use g=2F+1.
                    sums+=3*(2*j+1)*np.exp(-en/T)
        partitions[k]=sums.tolist()
        with (output/f'cis-nmf-ka{k}.csv').open('w') as stream:
            writer=csv.writer(stream,lineterminator='\n')
            writer.writerow(['frequency_MHz','uncertainty_MHz','A_s-1','E_upper_K','g_upper','qn_upper','qn_lower'])
            for f,err,a,eu,g,qu,ql in sorted(transitions):
                writer.writerow([f'{f:.5f}',f'{err:.3f}',f'{a:.12g}',f'{eu:.7f}',g,qu,ql])
    return partitions


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('output',type=Path)
    for k,q in build(p.parse_args().output).items():
        print(k,q)
