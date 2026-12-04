"""Ground spin-ladder FeCN model from Flory (2007) and Zack et al. (2011).

Table 1, Appendix J in https://hdl.handle.net/10150/195805 gives the laboratory
frequencies in MHz. Zack et al., doi:10.1088/2041-8205/733/2/L36, Table 1,
independently checks the 3-mm lines and gives the estimated 4.6 D dipole.
"""
import argparse
import csv
import numpy as np

MEASURED = [
    (17.5,140377.362),(18.5,148396.971),(19.5,156416.251),(20.5,164435.128),
    (21.5,172453.702),(31.5,252614.297),(32.5,260627.370),(34.5,276651.681),
    (36.5,292673.330),(38.5,308692.055),(46.5,372734.235),(47.5,380735.393),
    (48.5,388735.542),(49.5,396734.682),(50.5,404732.738),(51.5,412729.729),
    (55.5,444706.166),(56.5,452697.275),(57.5,460687.080),(61.5,492633.230),
    (62.5,500616.299),
]
ASTROPHYSICAL = [(9.5,76210.9),(10.5,84232.4),(11.5,92253.8),(12.5,100275.0),
                 (13.5,108296.0),(16.5,132357.5)]
OMEGA = 3.5
DIPOLE = 4.6
MHZ_TO_K = 4.79924307336622e-5


def basis(j):
    x = j*(j+1)/1000
    return np.stack([x**power for power in range(1,5)],axis=-1)


def coefficients():
    j, f = np.array(MEASURED).T
    design = basis(j)-basis(j-1)
    coeff = np.linalg.lstsq(design, f, rcond=None)[0]
    if np.sqrt(np.mean((design@coeff-f)**2)) > .013:
        raise ValueError('The case-(c) fit diverges from the laboratory lines.')
    j_ref, f_ref = np.array(ASTROPHYSICAL).T
    if np.max(np.abs((basis(j_ref)-basis(j_ref-1))@coeff-f_ref))>.06:
        raise ValueError('The model diverges from the independent low-J lines.')
    return coeff


def energy(j, coeff):
    return (basis(j)-basis(OMEGA))@coeff*MHZ_TO_K


def partition(temperature, coeff):
    # The identical parity and nuclear-spin weights cancel in g/Q for these
    # unresolved transitions. Column density refers to the ground Omega ladder.
    j=np.arange(OMEGA,250,1)
    return np.sum((2*j+1)*np.exp(-energy(j,coeff)/temperature))


def build(output):
    coeff=coefficients()
    known=dict(ASTROPHYSICAL+MEASURED)
    with open(output,'w') as stream:
        writer=csv.writer(stream,lineterminator='\n')
        writer.writerow(['frequency_MHz','uncertainty_MHz','A_s-1','E_upper_K','g_upper','qn_upper','qn_lower'])
        # Cover the blended mm-wave lines and omit low-J resolved hyperfine.
        for j in np.arange(8.5,63,1):
            frequency=known.get(j,(basis(j)-basis(j-1))@coeff)
            gu=int(2*j+1)
            strength=(j*j-OMEGA**2)/j
            einstein=1.16395e-20*frequency**3*DIPOLE**2*strength/gu
            writer.writerow([f'{frequency:.5f}','0.10000',f'{einstein:.12g}',f'{energy(j,coeff):.9f}',gu,
                             f'J={j} Omega=7/2',f'J={j-1} Omega=7/2'])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('output')
    build(p.parse_args().output)
