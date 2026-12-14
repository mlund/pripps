#!/usr/bin/env python3
"""SANS validation of the neutron residue beads against SASBDB consensus data.

The consensus SANS curves of Trewhella et al. (2022) for five proteins
(https://doi.org/10.1107/S2059798322009184), measured on four instruments
and merged, with the depositors' atomic models. Each model becomes residue
beads at the heavy-atom centre of mass (the convention of
`tests/lysozyme/4lzt.xyz`) and is fitted with

    pripps --radiation neutron --d2o x --background \
        debye --excluded per-kind --hydration sasa

The table lists χ²/N next to the χ² the depositors report for CRYSON and
Pepsi-SANS on the same curve. A background is fitted because the paper
found an additive constant was needed to correct solvent subtraction.
The curves are merges, so there is no single resolution to smear with.

SASBDB data are free of copyright restrictions; credit the depositors
(Trewhella et al. 2022) and SASBDB (Kikhney et al. 2020,
https://doi.org/10.1002/pro.3731). Downloads are cached, not committed,
under `sasbdb_bench/cache/<SASD_ID>/`.

Usage:
    python scripts/sasbdb_sans.py                  # all six curves
    python scripts/sasbdb_sans.py --only SASDPV4   # subset
    python scripts/sasbdb_sans.py --no-background  # without b

Requires `cargo build --release` (or pripps on $PATH); stdlib only.
"""

import argparse
import re
import subprocess
import sys

from sasbdb_bench import (
    CACHE,
    REPO,
    chi2_from_fit_csv,
    fetch,
    fetch_meta,
    pripps_binary,
)

# (SASBDB id, protein, D2O fraction of the buffer)
ENTRIES = [
    ("SASDPU4", "RNase A", 1.0),
    ("SASDPV4", "lysozyme", 1.0),
    ("SASDPW4", "xylanase", 1.0),
    ("SASDPX4", "urate oxidase", 1.0),
    ("SASDPY4", "xylose isomerase", 1.0),
    ("SASDPZ4", "lysozyme", 0.0),
]

ATOMFILE = REPO / "assets" / "poly_amino_acid_neutron.yaml"

MASS = {"C": 12.011, "N": 14.007, "O": 15.999, "S": 32.06, "SE": 78.97}
# Modified residues mapped to their nearest bead (PCA: pyroglutamate).
RENAME = {
    "PCA": "GLN",
    "MSE": "MET",
    "HIE": "HIS",
    "HID": "HIS",
    "HIP": "HIS",
    "CYX": "CYS",
}
AMINO_ACIDS = {
    "ALA",
    "ARG",
    "ASN",
    "ASP",
    "CYS",
    "GLN",
    "GLU",
    "GLY",
    "HIS",
    "ILE",
    "LEU",
    "LYS",
    "MET",
    "PHE",
    "PRO",
    "SER",
    "THR",
    "TRP",
    "TYR",
    "VAL",
}


def pdb_to_beads(pdb, xyz):
    """Residue beads at the heavy-atom centre of mass. Waters, ions and
    ligands are dropped: the neutron table has amino acids and heme only.
    Returns the number of beads."""
    residues = {}
    for line in pdb.read_text().splitlines():
        if not line.startswith(("ATOM", "HETATM")) or line[16] not in " A":
            continue
        name = RENAME.get(line[17:20].strip(), line[17:20].strip())
        element = (line[76:78].strip() or line[12:16].strip()[0]).upper()
        if name not in AMINO_ACIDS or element in ("H", "D"):
            continue
        key = (line[21], int(line[22:26]), line[26], name)
        pos = [float(line[i : i + 8]) for i in (30, 38, 46)]
        residues.setdefault(key, []).append((MASS[element], pos))
    lines = [str(len(residues)), f"; residue beads from {pdb.name}"]
    for key, atoms in residues.items():
        total = sum(m for m, _ in atoms)
        centre = [sum(m * p[k] for m, p in atoms) / total for k in range(3)]
        lines.append(" ".join([key[3], *(f"{c:.4f}" for c in centre)]))
    xyz.write_text("\n".join(lines) + "\n")
    return len(residues)


def clean_data(src, dst):
    """Keep rows of three numbers (q, I, σ) with σ > 0."""
    rows = []
    for line in src.read_text().splitlines():
        parts = line.split()
        try:
            q, i, s = (float(x) for x in parts)
        except ValueError:
            continue
        if s > 0.0:
            rows.append(f"{q} {i} {s}")
    dst.write_text("\n".join(rows) + "\n")


def deposited_chi2(meta):
    """χ² the depositors report per program, e.g. {"CRYSON": 1.79}."""
    return {f["software"]: f["chi_square_value"] for f in meta.get("fits") or []}


def prepare(sid, refetch):
    """Fetch the curve and the Pepsi-SANS model; write beads and clean data."""
    meta = fetch_meta(sid, refetch)
    fits = deposited_chi2(meta)
    model_fit = next(f for f in meta["fits"] if f["software"] == "Pepsi-SANS")
    folder = CACHE / sid
    fetch(meta["intensities_data"], folder / "raw.dat", refetch)
    fetch(model_fit["models"][0]["model_data"], folder / "model.pdb", refetch)
    clean_data(folder / "raw.dat", folder / "exp.dat")
    beads = pdb_to_beads(folder / "model.pdb", folder / "beads.xyz")
    return folder, beads, fits


def run_pripps(pripps, folder, d2o, background):
    """Fit and return (χ²/N, fitted parameters line)."""
    out = folder / "fit_sans.csv"
    cmd = [pripps, "-a", str(ATOMFILE), "--radiation", "neutron", "--d2o", str(d2o)]
    cmd += [
        "-i",
        str(folder / "beads.xyz"),
        "-f",
        str(folder / "exp.dat"),
        "-o",
        str(out),
    ]
    cmd += ["--background"] if background else []
    cmd += ["debye", "--excluded", "per-kind", "--hydration", "sasa"]
    r = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if r.returncode != 0:
        sys.exit(f"pripps failed on {folder.name}:\n{r.stderr}")
    fitted = re.search(
        r"volume_scale=(\S+), contrast_density=(\S+), background=(\S+)", r.stderr
    )
    chi2, _ = chi2_from_fit_csv(out)
    return chi2, fitted.groups() if fitted else ("?", "?", "?")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--only", nargs="*", help="subset of SASBDB IDs")
    ap.add_argument("--refetch", action="store_true", help="download again")
    ap.add_argument(
        "--no-background", action="store_true", help="do not fit a flat background"
    )
    args = ap.parse_args()

    pripps = pripps_binary()
    print(
        "| Entry | Protein | D2O | Beads | pripps χ²/N | c₁ | c₂ | b | CRYSON | Pepsi-SANS |"
    )
    print("|---|---|---|---|---|---|---|---|---|---|")
    for sid, protein, d2o in ENTRIES:
        if args.only and sid not in args.only:
            continue
        folder, beads, fits = prepare(sid, args.refetch)
        chi2, (c1, c2, b) = run_pripps(pripps, folder, d2o, not args.no_background)
        print(
            f"| {sid} | {protein} | {d2o:.0%} | {beads} | {chi2:.2f} | {c1} | {c2} | {b} "
            f"| {fits.get('CRYSON', float('nan')):.2f} | {fits.get('Pepsi-SANS', float('nan')):.2f} |"
        )


if __name__ == "__main__":
    main()
