"""Generate the Matminer input workbook for the revised candidate screen."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import xlsxwriter
from matminer.featurizers.composition import (
    BandCenter,
    ElementProperty,
    Stoichiometry,
    TMetalFraction,
    ValenceOrbital,
    WenAlloys,
)
from pymatgen.core import Composition, Element

HERE = Path(__file__).resolve().parent
SHEET_RANGES = (
    ("M3xMox_Bi", 0, 2040),
    ("Ni3xMoxMy_Bi_1", 2040, 51432),
    ("Ni3xMoxMy_Bi_2", 51432, 100824),
)
PROCESS_VALUES = {
    "Temperature (deg C)": 800,
    "CH4 Flow rate (mL/min)": 4.0,
    "Pressure (MPa)": 0.206,
    "CH4 Concentration (%)": 100,
    "Reaction Time (h)": 0.00217,
    "Catalyst Height (cm)": 1,
    "Reactor Inner Diameter (cm)": 0.8,
    "Catalyst Bed Volume (mL)": 0.5027,
    "GHSV (h^-1)": 477.48,
    "Melting Point (deg C)": None,
    "Stability (h)": 120,
}

BASE_COLUMNS = [
    "Candidate ID", "Design family", "M element", "M atomic number", "x (mol%)", "y (mol%)",
    "Catalyst Name", "Catalyst-molar-percent", "Catalyst-mass-percent",
    *PROCESS_VALUES,
    "n_Ni (mol%)", "n_Mo (mol%)", "n_M (mol%)", "n_Bi (mol%)",
    "wt_Ni (%)", "wt_Mo (%)", "wt_M (%)", "wt_Bi (%)", "Atomic element count",
]
FEATURES = None


def make_featurizers():
    return [
        ("Stoich", Stoichiometry()),
        ("Magpie", ElementProperty.from_preset("magpie")),
        ("Valence", ValenceOrbital()),
        ("TMetal", TMetalFraction()),
        ("BandCenter", BandCenter()),
        ("Wen", WenAlloys()),
    ]


def feature_schema(featurizers):
    labels, configured = [], []
    for prefix, featurizer in featurizers:
        raw_labels = list(featurizer.feature_labels())
        keep = list(range(len(raw_labels)))
        if prefix == "Wen":
            keep = [i for i, label in enumerate(raw_labels) if label not in {"Weight Fraction", "Atomic Fraction"}]
        labels.extend(f"MM_{prefix}_{raw_labels[i]}" for i in keep)
        configured.append((prefix, featurizer, keep))
    if len(labels) != len(set(labels)):
        raise ValueError("Duplicate Matminer feature labels")
    return labels, configured


METALS = [Element.from_Z(z).symbol for z in range(1, 119) if Element.from_Z(z).is_metal]
if len(METALS) != 87:
    raise ValueError(f"Expected 87 pymatgen metals, found {len(METALS)}")


def build_specs():
    specs = []
    for metal in [m for m in METALS if m not in {"Mo", "Bi"}]:
        for x in range(1, 25):
            specs.append(("MMo-Bi", "MMB", metal, x, None, {metal: 3.0*x, "Mo": float(x), "Bi": 100.0-4.0*x}))
    for metal in [m for m in METALS if m not in {"Ni", "Mo", "Bi"}]:
        for x in range(1, 25):
            for y in range(1, 100-4*x):
                specs.append(("NiMoM-Bi", "NMMB", metal, x, y, {"Ni": 3.0*x, "Mo": float(x), metal: float(y), "Bi": 100.0-4.0*x-float(y)}))
    return specs


def mass_fractions(molar):
    masses = {symbol: amount*float(Element(symbol).atomic_mass) for symbol, amount in molar.items()}
    total = sum(masses.values())
    return {symbol: mass/total*100.0 for symbol, mass in masses.items()}


def composition_text(values):
    return "-".join(f"{symbol}_{value:.2f}" for symbol, value in values.items())


def candidate_base_row(spec, temperature):
    family, prefix, metal, x, y, molar = spec
    weight = mass_fractions(molar)
    identifier = f"{prefix}-{metal}-x{x:02d}" if y is None else f"{prefix}-{metal}-x{x:02d}-y{y:02d}"
    catalyst_name = "".join(f"{symbol}{amount:.2f}" for symbol, amount in molar.items())
    values = {
        "Candidate ID": identifier,
        "Design family": family,
        "M element": metal,
        "M atomic number": Element(metal).Z,
        "x (mol%)": x,
        "y (mol%)": y,
        "Catalyst Name": catalyst_name,
        "Catalyst-molar-percent": composition_text(molar),
        "Catalyst-mass-percent": composition_text(weight),
        **PROCESS_VALUES,
        "Temperature (deg C)": temperature,
        "n_Ni (mol%)": molar.get("Ni", 0.0),
        "n_Mo (mol%)": molar.get("Mo", 0.0),
        "n_M (mol%)": molar[metal],
        "n_Bi (mol%)": molar.get("Bi", 0.0),
        "wt_Ni (%)": weight.get("Ni", 0.0),
        "wt_Mo (%)": weight.get("Mo", 0.0),
        "wt_M (%)": weight[metal],
        "wt_Bi (%)": weight.get("Bi", 0.0),
        "Atomic element count": len(molar),
    }
    return [values[column] for column in BASE_COLUMNS]


def init_worker():
    global FEATURES
    _, FEATURES = feature_schema(make_featurizers())


def candidate_features(spec):
    composition = Composition(spec[-1])
    values = []
    for _, featurizer, keep in FEATURES:
        calculated = featurizer.featurize(composition)
        values.extend(float(calculated[index]) for index in keep)
    return values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--temperature", type=int, choices=(800, 1200), default=800)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output-workbook", type=Path)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")

    output = args.output_workbook or HERE / "outputs" / f"candidate-features-{args.temperature}C.xlsx"
    output.parent.mkdir(parents=True, exist_ok=True)
    specs = build_specs()
    labels, _ = feature_schema(make_featurizers())
    if len(specs) != 100824 or len(labels) != 171:
        raise ValueError("Candidate grid or Matminer feature schema differs from the paper")

    with ProcessPoolExecutor(max_workers=args.workers, initializer=init_worker) as workers:
        with xlsxwriter.Workbook(output, {"constant_memory": True, "strings_to_formulas": False}) as workbook:
            for name, start, stop in SHEET_RANGES:
                sheet = workbook.add_worksheet(name)
                sheet.write_row(0, 0, BASE_COLUMNS + labels)
                for block_start in range(start, stop, 1000):
                    block = specs[block_start:min(block_start + 1000, stop)]
                    for offset, (spec, features) in enumerate(zip(block, workers.map(candidate_features, block, chunksize=16))):
                        row = candidate_base_row(spec, args.temperature)
                        sheet.write_row(block_start - start + offset + 1, 0, row + features)
                sheet.freeze_panes(1, 0)
    print(output)


if __name__ == "__main__":
    main()
