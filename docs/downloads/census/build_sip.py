"""Compile the SiP ground spin-orbit ladder measured by Koelemay et al. (2022)."""
import csv
import math
from pathlib import Path

from sympy import Rational
from sympy.physics.wigner import wigner_6j


# Constants are in MHz from Table 2, dipole in debye from section 4.
B = 7967.0589
D = 0.00595192
MU = 0.9
OMEGA = 1.5
MHZ_TO_K = 4.799243073e-5


def energy(j):
    x = j * (j + 1) - OMEGA**2
    x0 = OMEGA
    return (B * (x - x0) - D * (x*x - x0*x0)) * MHZ_TO_K


def partition(t):
    # Thermal column for the lower spin-orbit ladder. Sum over both parities,
    # both nuclear spin components and rotational magnetic substates.
    return sum(4 * (2*j+1) * math.exp(-energy(j)/t) for j in (n+1.5 for n in range(180)))


def build(output):
    with Path(__file__).with_name("sip_measured.csv").open() as f:
        rows = list(csv.DictReader(f))
    with output.open("w") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(["frequency_MHz","uncertainty_MHz","A_s-1","E_upper_K","g_upper","qn_upper","qn_lower"])
        for row in rows:
            j = Rational(row["J_upper"])
            fu, fl = int(row["F_upper"]), int(row["F_lower"])
            fmhz = float(row["frequency_MHz"])
            spin_factor = float(wigner_6j(j, fu, Rational(1,2), fl, j-1, 1))**2
            line_strength = (2*fu+1)*(2*fl+1)*spin_factor*(float(j)**2 - OMEGA**2)/float(j)
            aij = 1.16395e-20 * fmhz**3 * MU**2 * line_strength/(2*fu+1)
            parity = row["parity"]
            uncertainty = 0.055 if row["predicted"] == "True" else 0.050
            out.writerow([row["frequency_MHz"], uncertainty, f"{aij:.12g}", f"{energy(float(j)):.9f}", 2*fu+1,
                          f"J={float(j)} F={fu} {parity}", f"J={float(j-1)} F={fl} {parity}"])


if __name__ == "__main__":
    import sys
    build(Path(sys.argv[1]))
