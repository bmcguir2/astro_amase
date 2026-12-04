"""Reconstruct line parameters from the cited laboratory data and dipole moments."""

from pathlib import Path
import argparse
import hashlib
import json
from urllib.request import urlopen
import csv
import math
import subprocess


import numpy as np
from scipy.linalg import eigh_tridiagonal

TEMPS = [2.725, 5, 9.375, 18.75, 37.5, 75, 150, 225, 300]

MHZ_K = 4.79924307336622e-5
CM_K = 1.4387768775039338
ABSORPTION = 2.40251e4 * 1.16395e-20
A_PER_MHZ3_D2 = 1.16395e-20
HEADERS = "frequency_MHz,uncertainty_MHz,A_s-1,E_upper_K,g_upper,qn_upper,qn_lower".split(",")


def derived(identity, tag, label, rows, q, doi, smiles, elements, state):
    path = OUTPUT / f"{tag}-lines.csv"
    with path.open("w", newline="") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(HEADERS)
        writer.writerows(sorted(rows))
    return dict(
        identity=identity,
        tag=tag,
        label=label,
        doi=doi,
        state=state,
        smiles=smiles,
        elements=elements,
        rows=len(rows),
        partition=q,
        filename=path.name,
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
    )


def rigid_q(abc):
    a, b, c = abc
    t = np.array(TEMPS)
    q = np.zeros_like(t, dtype=float)
    for j in range(180):
        jj = j * (j + 1)
        for parity in range(2):
            k = np.arange(-j + parity, j + 1, 2)
            if not len(k):
                continue
            diag = (b + c) / 2 * (jj - k * k) + a * k * k
            upper = (
                (b - c)
                / 4
                * np.sqrt((jj - k[:-1] * (k[:-1] + 1)) * (jj - (k[:-1] + 1) * (k[:-1] + 2)))
            )
            energy = eigh_tridiagonal(diag, upper, eigvals_only=True) * MHZ_K
            q += (2 * j + 1) * np.exp(-energy[:, None] / t).sum(axis=0)
    return dict(zip(TEMPS, q.tolist()))


def rotor_strengths(stem, abc, dipoles):
    # Only rovibrational line strengths are taken from this Hamiltonian.
    # The emitted frequencies below come from the authors' experimental tables.
    stem_path = OUTPUT / stem
    lines = [f"{key} {val:.12g} 0" for key, val in zip((10000, 20000, 30000), abc)]
    stem_path.with_suffix(".var").write_text(
        "laboratory rotor\n3 0 10 0 0 1 1 1\na 1 1 0\n" + "\n".join(lines) + "\n"
    )
    stem_path.with_suffix(".int").write_text(
        f"rotor strengths\n0 1 1.0 0 60 -18 -18 1000 300\n001 {dipoles[0]}\n002 {dipoles[1]}\n"
    )
    subprocess.run(["spcat", stem], cwd=OUTPUT, check=True, stdout=subprocess.DEVNULL)
    out = {}
    for r in stem_path.with_suffix(".cat").read_text().splitlines():
        f = float(r[:13])
        g = int(r[41:44])
        el = float(r[31:41]) * CM_K
        if f <= 0:
            continue
        lg = float(r[21:29])
        a = ABSORPTION * f * f * 10**lg * np.exp(el / 300) / (g * -np.expm1(-f * MHZ_K / 300))
        upper = tuple(int(r[i : i + 2]) for i in (55, 57, 59))
        lower = tuple(int(r[i : i + 2]) for i in (67, 69, 71))
        out[upper + lower] = (a / f**3, el + f * MHZ_K)
    return out


def ethanimine():
    from sympy.physics.wigner import wigner_6j

    result = []
    for isomer, abc, dipoles, tag, smiles in [
        ("E", (53120.565, 9782.7713, 8697.0236), (0.834, 1.882), 179003, "C/C=N/[H]"),
        ("Z", (49964.54, 9832.4698, 8646.0286), (2.446, 0.44), 179004, "C/C=N\\[H]"),
    ]:
        strengths = rotor_strengths("ethanimine-" + isomer, abc, dipoles)
        rows = []
        for line in (OUTPUT / "melli-table").read_text().splitlines():
            if not line.startswith(f"({isomer})"):
                continue
            values = line.split()
            # The machine-readable file places lower J,Ka,Kc BEFORE F',F'',
            # as confirmed against the paper table and Loomis' Table 1.
            upper = tuple(map(int, values[2:5]))
            lower = tuple(map(int, values[5:8]))
            resolved = len(values) == 14
            fu, fl = map(int, values[8:10]) if resolved else (None, None)
            f = float(values[-4])
            err = float(values[-3])
            a_per_f3, eu = strengths[upper + lower]
            a = a_per_f3 * f**3
            if resolved:
                a *= (
                    (2 * upper[0] + 1)
                    * (2 * fl + 1)
                    * float(wigner_6j(upper[0], fu, 1, fl, lower[0], 1)) ** 2
                )
                gu = 2 * fu + 1
            else:
                gu = 3 * (2 * upper[0] + 1)
            up = " ".join(map(str, upper)) + f" {values[1]}" + (f" F={fu}" if resolved else "")
            low = " ".join(map(str, lower)) + f" {values[1]}" + (f" F={fl}" if resolved else "")
            rows.append((f, err, a, eu, gu, up, low))
        q = {t: 6 * val for t, val in rigid_q(abc).items()}
        result.append(
            derived(
                "mol:CH3CHNH",
                tag,
                f"{isomer}-ethanimine, laboratory transitions",
                rows,
                q,
                "10.3847/1538-4357/aaa899",
                smiles,
                ["C", "N", "H"],
                "Melli et al. Table 1 measured lines in both A/E torsional species. Rotational eigenstates and intensities from Table 3 constants and dipoles with 14N hyperfine strengths. Each conformer uses its own ground-vibrational partition.",
            )
        )
    return result


def methylsilane():
    # Wong et al. Table II measurements in vt=0. Combine the two J=1 torsional
    # components by their 16:8 weights when fitting a centroid Hamiltonian.
    measurements = [(1, 0, (21937.885 * 2 + 21937.913) / 3, 0.010), (2, 1, 43875.280, 0.17)]
    for j, ks, fs, errors in [
        (4, [1, 2, 3], [87748.681, 87747.601, 87745.744], [0.05] * 3),
        (5, [1, 2, 3, 4], [109683.947, 109682.621, 109680.280, 109677.091], [0.05] * 4),
        (
            13,
            range(13),
            [
                285099.430,
                285098.370,
                285094.900,
                285088.910,
                285080.540,
                285069.870,
                285056.820,
                285041.310,
                285023.450,
                285003.170,
                284980.680,
                284955.810,
                284928.570,
            ],
            [0.15, 0.15, 0.05, 0.10, 0.10] + [0.05] * 8,
        ),
    ]:
        measurements.extend(zip([j] * len(fs), ks, fs, errors))

    def basis(j, k):
        return np.array([2 * j, -4 * j**3, -2 * j * k * k])

    matrix = np.array([basis(j, k) for j, k, _, _ in measurements])
    values = np.array([v for _, _, v, _ in measurements])
    errors = np.array([s for _, _, _, s in measurements])
    fit = np.linalg.lstsq(matrix / errors[:, None], values / errors, rcond=None)[0]
    residuals = matrix @ fit - values
    assert np.max(abs(residuals)) < 0.4, residuals
    # Check J=6,K=0 against the 2017 paper's independent quoted frequency.
    assert abs(basis(6, 0) @ fit - 131618.485) < 0.3
    cov = np.linalg.inv((matrix / errors[:, None]).T @ (matrix / errors[:, None]))
    scale = np.sqrt(max(1, sum((residuals / errors) ** 2) / (len(errors) - len(fit))))
    lookup = {(j, k): (f, e) for j, k, f, e in measurements}
    a_eff = 56179.0

    def energy(j, k):
        return MHZ_K * (fit[0] * j * (j + 1) + (a_eff - fit[0]) * k**2)

    def weight(j, k):
        # Two 3-proton tops: cyclic-permutation traces 64,4,4 give 24 for
        # K=0 mod 3 and 20 otherwise. |K|>0 covers both signed K ladders.
        return (2 * j + 1) * (24 if k % 3 == 0 else 20) * (2 if k else 1)

    q = {
        t: sum(weight(j, k) * math.exp(-energy(j, k) / t) for j in range(160) for k in range(j + 1))
        for t in TEMPS
    }
    rows = []
    for j in range(1, 14):
        for k in range(j):
            b = basis(j, k)
            freq, err = lookup.get(
                (j, k), (b @ fit, max(0.07, scale * float(np.sqrt(b @ cov @ b))))
            )
            gu = weight(j, k)
            coef = A_PER_MHZ3_D2 * 0.7346**2 * (j * j - k * k) / (j * (2 * j + 1))
            if (j, k) == (1, 0):
                for freq, spin, sigma in [(21937.885, 16, "0"), (21937.913, 8, "+/-1")]:
                    rows.append(
                        (
                            freq,
                            0.010,
                            coef * freq**3,
                            energy(j, k),
                            3 * spin,
                            "1 0 " + sigma,
                            "0 0 " + sigma,
                        )
                    )
            else:
                rows.append(
                    (freq, err, coef * freq**3, energy(j, k), gu, f"{j} {k}", f"{j - 1} {k}")
                )
    return derived(
        "mol:CH3SiH3",
        179005,
        "Methylsilane, vt=0",
        rows,
        q,
        "10.1016/0022-2852(83)90230-8",
        "C[SiH3]",
        ["C", "H", "Si"],
        "Ground-torsional rotational spectrum through J=13, |K|<=12 from Wong et al. Table II. Weighted fit to unresolved centroids, with laboratory values retained. Ozier and Meerts dipole 0.7346 D.",
    )


def ethenediol():
    # Reproduce the tabulated log integrated absorption with the spin-inclusive
    # partition. The paper's quoted log A omits the matching nuclear-spin factors.
    # Rest frequency in GHz, J/K labels, logI(300 K), gu, Eu(K), catalog uncertainty (MHz).
    block = """35.4628492 3 1,2,0 2 1,1,1 -6.0616 42 4.1 0.0035
35.4635659 3 1,2,1 2 1,1,0 -5.8397 70 4.1 0.0035
41.0160144 4 1,4,0 3 1,3,1 -5.7895 54 5.6 0.0034
41.0167312 4 1,4,1 3 1,3,0 -5.5676 90 5.6 0.0034
43.1064014 4 0,4,0 3 0,3,1 -5.4996 90 5.3 0.0034
43.1071218 4 0,4,1 3 0,3,0 -5.7214 54 5.3 0.0034
44.2240556 4 2,2,1 3 2,1,0 -5.8240 54 8.0 0.0033
44.2247658 4 2,3,1 3 2,2,0 -5.6021 90 8.0 0.0033
47.1196699 4 1,3,0 3 1,2,1 -5.4482 90 6.4 0.0035
47.1203898 4 1,3,1 3 1,2,0 -5.6701 54 6.4 0.0035
72.2429524 7 0,7,0 6 0,6,1 -5.0451 90 14.3 0.0035
72.2436790 7 0,7,1 6 0,6,0 -4.8233 150 14.3 0.0035
81.6367065 8 0,8,0 7 0,7,1 -4.6642 170 18.2 0.0035
81.6374347 8 0,8,1 7 0,7,0 -4.8861 102 18.2 0.0035
87.1257785 8 2,7,0 7 2,6,1 -4.8570 102 21.7 0.0031
87.1265029 8 2,7,1 7 2,6,0 -4.6351 170 21.7 0.0031
94.0314593 8 2,6,0 7 2,5,1 -4.5668 170 22.6 0.0035
94.0321932 8 2,6,1 7 2,5,0 -4.7886 102 22.6 0.0035"""
    q = {
        9.375: 3221.1248,
        18.75: 9074.3097,
        37.5: 25618.1399,
        75: 72410.3161,
        150: 204844.9089,
        225: 376521.0086,
        300: 580042.7274,
    }
    rows = []
    for line in block.splitlines():
        v = line.split()
        f = float(v[0]) * 1000
        upper_qn = " ".join(v[1:3])
        lower_qn = " ".join(v[3:5])
        lg, gu, eu, err = float(v[5]), int(v[6]), float(v[7]), float(v[8])
        a = (
            ABSORPTION
            * f
            * f
            * 10**lg
            * q[300]
            * np.exp((eu - f * MHZ_K) / 300)
            / (gu * -np.expm1(-f * MHZ_K / 300))
        )
        rows.append((f, err, a, eu, gu, upper_qn, lower_qn))
    assert len(rows) == 18
    return derived(
        "mol:HOCHCHOH",
        179006,
        "(Z)-1,2-ethenediol, Rivilla Table 1",
        rows,
        q,
        "10.3847/2041-8213/ac6186",
        "O/C=C\\O",
        ["C", "H", "O"],
        "Eighteen rest frequencies from published Table 1. Einstein A from the paper's spin-inclusive log integrated intensity at 300 K, with the Melosso catalog's partition and frequency uncertainties.",
    )


def methacrylonitrile():
    # López et al. Table I (unsplit) and Table II (measured A and A−E, MHz).
    # Symmetric equivalent methyl spin weights for A and E cancel from the
    # population when the measured unresolved doublet is stored as one row.
    lines = """4 0 4 3 0 3 26617.65
4 2 2 3 2 1 29952.43
4 2 3 3 2 2 28207.67
5 2 4 4 2 3 35012.35
6 2 5 6 0 6 31599.81
14 3 11 13 5 8 35280.38
17 3 14 16 3 13 120343.70
17 4 14 16 4 13 119043.28
17 8 9 16 8 8 123806.49
17 8 10 16 8 9 123760.68
17 10 8 16 10 7 122742.07
17 11 6 16 11 5 122430.19
17 12 5 16 12 4 122192.12
17 13 4 16 13 3 122004.24
17 14 3 16 14 2 121851.63
17 15 2 16 15 1 121724.92
17 16 2 16 16 1 121617.28
18 2 16 17 2 15 119495.28
18 3 16 17 3 15 119431.03
19 1 18 18 1 17 119585.36
19 2 18 18 2 17 119584.15
20 0 20 19 0 19 119791.90
24 5 19 23 5 18 173462.87
24 13 11 23 13 10 173648.21
24 14 10 23 14 9 173227.30
24 15 9 23 15 8 172886.46
24 16 8 23 16 7 172604.24
24 17 8 23 17 7 172365.73
24 18 7 23 18 6 172160.83
26 5 21 25 5 20 184212.34
26 6 21 25 6 20 183548.46
27 4 23 26 4 22 183540.31
27 5 23 26 5 22 183506.54
28 1 27 27 1 26 172198.00
28 3 25 27 3 24 183539.24
28 4 25 27 4 24 183538.25
29 1 29 28 1 28 172418.56
29 2 27 28 2 26 183687.41
29 5 24 29 5 25 122461.90
29 6 24 29 4 25 122594.67
30 1 29 29 1 28 183889.77
5 3 3 4 3 2 35953.50 .10
8 1 7 8 1 8 37835.88 .51
10 2 8 10 2 9 36790.29 .67
12 3 9 12 3 10 32793.19 .84
15 4 11 15 4 12 35192.50 1.06
16 4 12 15 4 11 122060.74 .35
16 5 11 15 5 10 123086.59 .61
17 5 12 17 5 13 27380.50 1.08
18 5 13 18 5 14 36638.22 1.27
20 6 14 20 6 15 27508.55 1.24
21 6 15 21 6 16 37245.38 1.50
23 6 17 22 6 16 176382.16 .33
23 8 15 22 8 14 172809.86 .79
23 7 16 23 7 17 27041.41 1.44
24 7 17 23 7 16 185916.31 .75
24 7 18 23 7 17 175836.92 .36
24 10 14 23 10 13 175909.06 .77
24 7 17 24 7 18 37120.80 1.69
25 8 18 24 8 17 184779.73 .56
25 9 17 24 9 16 184687.71 .61
25 10 15 24 10 14 183804.84 .70
25 10 16 24 10 15 183597.33 .51
27 8 19 27 8 20 36369.22 1.91
30 9 21 30 9 22 35095.10 2.08
33 10 23 33 10 24 33402.73 2.23
36 11 25 36 11 26 31394.23 2.21
39 12 27 39 12 28 29167.62 2.23
42 13 29 42 13 30 26813.29 2.15
43 13 30 43 13 31 38368.27 2.69
46 14 32 46 14 33 35508.47 2.63
49 15 34 49 15 35 32554.79 2.55"""
    abc = (9291.3161, 4166.43626, 2924.65852)
    strengths = rotor_strengths("lopez-methacry", abc, (3.940, 0.26))
    rows = []
    for line in lines.splitlines():
        v = line.split()
        key = tuple(map(int, v[:6]))
        a_per_f3, eu = strengths[key]
        jf = 2 * key[0] + 1
        fa = float(v[6])
        components = (
            [(fa, "A+E", 2 * jf)] if len(v) == 7 else [(fa, "A", jf), (fa - float(v[7]), "E", jf)]
        )
        for f, s, gu in components:
            rows.append(
                (
                    f,
                    0.05,
                    a_per_f3 * f**3,
                    eu,
                    gu,
                    " ".join(v[:3]) + " " + s,
                    " ".join(v[3:6]) + " " + s,
                )
            )
    return derived(
        "mol:CH2CCH3CN",
        179007,
        "Methacrylonitrile, measured vt=0",
        rows,
        {t: 2 * v for t, v in rigid_q(abc).items()},
        "10.1016/0022-2852(90)90168-P",
        "C=C(C)C#N",
        ["C", "H", "N"],
        "Unsplit and separately resolved A/E laboratory lines in López et al. (1990), Tables I and II. "
        "Intensity model uses the measured 3.940/0.26 D dipole and Table III rotational constants.",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "output", type=Path, help="Directory for reconstructed line lists and partitions"
    )
    OUTPUT = parser.parse_args().output.resolve()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    table = OUTPUT / "melli-table"
    source = (
        "https://content.cld.iop.org/journals/0004-637X/855/2/123/revision1/apjaaa899t1_mrt.txt"
    )
    if not table.exists():
        with urlopen(source, timeout=60) as response:
            data = response.read()
        if (
            hashlib.sha256(data).hexdigest()
            != "b0960968d4f8cb4c7886f434e90b51d1fc8975d064d89cc95ac28bc35b154d27"
        ):
            raise ValueError("The Melli et al. table differs from the published selection")
        table.write_bytes(data)
    if (
        hashlib.sha256(table.read_bytes()).hexdigest()
        != "b0960968d4f8cb4c7886f434e90b51d1fc8975d064d89cc95ac28bc35b154d27"
    ):
        raise ValueError("The cached Melli et al. table differs from the published selection")
    results = ethanimine() + [methylsilane(), ethenediol(), methacrylonitrile()]
    (OUTPUT / "partitions_and_sources.json").write_text(json.dumps(results, indent=2) + "\n")
