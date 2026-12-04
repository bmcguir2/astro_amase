"""Rebuild the 2,5-cyclohexadien-1-thione prediction with SPCAT and SPFIT.

Inputs are from Araki et al. (2026), doi:10.1038/s41550-025-02749-7.
The fit uses the 94 measured components (92 line frequencies) in Supplementary
Data 1 and the S-reduced Hamiltonian in Table 1. The a-axis dipole (4.73 D)
and ground-state partition sum are from Extended Data Tables 1 and 3.
"""
import argparse
import gzip
from hashlib import sha256
import math
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory
from urllib.request import urlopen


SOURCE = ("https://static-content.springer.com/esm/art%3A10.1038%2Fs41550-025-02749-7/"
          "MediaObjects/41550_2025_2749_MOESM1_ESM.txt")
SOURCE_SHA = "7e30f5bc433f692ef4cf9a21a1d85012298384b31f3760eb6cf95502ca6410a1"
CONSTANTS = [(10000, 5285.4602), (20000, 1608.45219), (30000, 1242.73075),
             (200, -0.00005122), (1100, -0.0002562), (2000, -0.000977377),
             (40100, -0.00001438), (50000, -0.00000281)]


def make(source, output):
    if sha256(source).hexdigest() != SOURCE_SHA:
        raise ValueError("The measured line table differs from the published input.")
    measured = []
    for row in source.decode("ascii").split("PARAMETERS IN FIT", 1)[0].splitlines():
        fields = row.split()
        if not fields or not re.fullmatch(r"[0-9]+:", fields[0]):
            continue
        qn = "".join(f"{int(q):3}" for q in fields[1:7])
        weight = 1.0 if len(fields) == 10 else float(fields[11])
        measured.append(f"{qn:<36}{float(fields[7]):14.6f}{float(fields[9]):10.6f}{weight:5.2f}")
    if len(measured) != 94:
        raise ValueError("Incomplete measured line list.")
    parameters = ["2,5-CT", "8 1000 30 0 0.0 1e8 1 1", "s 1 1 0 159 0 1 1 1 1 -1 0"]
    for code, value in CONSTANTS:
        uncertainty = 1e-20 if code == 2000 else 1e6   # D_K fixed in the published fit
        parameters.append(f"{code:12} {value:18.12g} {uncertainty:14.4g}")
    with TemporaryDirectory() as scratch:
        work = Path(scratch)
        (work / "ct.lin").write_text("\n".join(measured) + "\n")
        (work / "ct.par").write_text("\n".join(parameters) + "\n")
        (work / "ct.int").write_text("2,5-CT\n0 91 8630336.0532 0 159 -15 -15 400 300\n001 4.73\n")
        for tool in ("spfit", "spcat"):
            subprocess.run([tool, "ct"], cwd=work, check=True, stdout=subprocess.DEVNULL)
        if "0.002842 MHz" not in (work / "ct.fit").read_text():
            raise ValueError("The fit failed to reproduce the published laboratory RMS.")
        raw = (work / "ct.cat").read_text().splitlines()
    lines = []
    for row in raw:
        ka = row[57:59].strip()
        ka = int(ka) if ka.isdigit() else (ord(ka[0]) - ord("A") + 10) * 10 + int(ka[1])
        spin = 36 if ka % 2 else 28
        # Divide the physical upper-state statistical weight and the model
        # partition function by four to keep degeneracies in the SPCAT field.
        # The observed per-molecule intensity is unchanged by that convention.
        degeneracy = int(row[41:44]) * (spin // 4)
        gu = str(degeneracy).rjust(3) if degeneracy < 1000 else chr(65 + degeneracy // 100 - 10) + f"{degeneracy % 100:02d}"
        lines.append(row[:21] + f"{float(row[21:29]) + math.log10(spin):8.4f}" + row[29:41] + gu + row[44:])
    with output.open("wb") as stream, gzip.GzipFile(filename="", fileobj=stream, mode="wb", mtime=0) as zipped:
        zipped.write(("\n".join(lines) + "\n").encode("ascii"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--published-input", type=Path)
    args = parser.parse_args()
    make(args.published_input.read_bytes() if args.published_input else urlopen(SOURCE, timeout=60).read(), args.output)
