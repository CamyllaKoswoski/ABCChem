"""Molecular featurization: RDKit descriptors, Morgan fingerprints, and molecular graphs."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple


DESCRIPTOR_NAMES: List[str] = [
    "mw",
    "logp",
    "tpsa",
    "hbd",
    "hba",
    "rotatable_bonds",
    "ring_count",
    "aromatic_rings",
    "heavy_atoms",
    "fraction_csp3",
]


def compute_rdkit_descriptors(smiles: str) -> Optional[Dict[str, float]]:
    """Compute physicochemical descriptors from SMILES using RDKit."""
    from rdkit import Chem
    from rdkit.Chem import Descriptors, Lipinski, rdMolDescriptors

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return {
        "mw": float(Descriptors.MolWt(mol)),
        "logp": float(Descriptors.MolLogP(mol)),
        "tpsa": float(Descriptors.TPSA(mol)),
        "hbd": float(Lipinski.NumHDonors(mol)),
        "hba": float(Lipinski.NumHAcceptors(mol)),
        "rotatable_bonds": float(Lipinski.NumRotatableBonds(mol)),
        "ring_count": float(rdMolDescriptors.CalcNumRings(mol)),
        "aromatic_rings": float(rdMolDescriptors.CalcNumAromaticRings(mol)),
        "heavy_atoms": float(mol.GetNumHeavyAtoms()),
        "fraction_csp3": float(rdMolDescriptors.CalcFractionCSP3(mol)),
    }


def smiles_to_feature_vector(
    smiles: str,
    fp_radius: int = 2,
    fp_bits: int = 512,
) -> Optional[List[float]]:
    """Return concatenated `[RDKit descriptors, Morgan binary fingerprint]` vector."""
    from rdkit import Chem

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    desc = compute_rdkit_descriptors(smiles)
    if desc is None:
        return None
    try:
        from rdkit.Chem import rdFingerprintGenerator

        gen = rdFingerprintGenerator.GetMorganGenerator(radius=fp_radius, fpSize=fp_bits)
        fp = gen.GetFingerprint(mol)
    except ImportError:
        from rdkit.Chem import AllChem

        fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius=fp_radius, nBits=fp_bits)
    return [desc[k] for k in DESCRIPTOR_NAMES] + [float(b) for b in fp]


_ATOM_SYMBOLS = (6, 7, 8, 9, 15, 16, 17, 35, 53)


def smiles_to_pyg_graph(smiles: str, target: Optional[float] = None):
    """Convert SMILES to a PyTorch Geometric `Data` graph with rich atomic, bond, and global features."""
    import torch
    from rdkit import Chem
    from torch_geometric.data import Data

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    desc = compute_rdkit_descriptors(smiles)
    if desc is None:
        return None

    atom_feats: List[List[float]] = []
    for atom in mol.GetAtoms():
        anum = atom.GetAtomicNum()
        sym_oh = [1.0 if anum == z else 0.0 for z in _ATOM_SYMBOLS]
        sym_oh.append(1.0 if anum not in _ATOM_SYMBOLS else 0.0)
        hyb = atom.GetHybridization()
        atom_feats.append(
            sym_oh
            + [
                float(atom.GetTotalDegree()) / 6.0,
                float(atom.GetFormalCharge()),
                float(atom.GetTotalNumHs()) / 4.0,
                1.0 if hyb == Chem.rdchem.HybridizationType.SP else 0.0,
                1.0 if hyb == Chem.rdchem.HybridizationType.SP2 else 0.0,
                1.0 if hyb == Chem.rdchem.HybridizationType.SP3 else 0.0,
                float(atom.GetIsAromatic()),
                float(atom.IsInRing()),
                float(atom.GetMass()) / 100.0,
            ]
        )

    edge_indices: List[Tuple[int, int]] = []
    edge_attrs: List[List[float]] = []
    for bond in mol.GetBonds():
        u, v = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        bt = bond.GetBondTypeAsDouble()
        is_arom = float(bond.GetIsAromatic())
        bfeat = [
            1.0 if (bt == 1.0 and not is_arom) else 0.0,
            1.0 if (bt == 2.0 and not is_arom) else 0.0,
            1.0 if bt == 3.0 else 0.0,
            is_arom,
            float(bond.GetIsConjugated()),
            float(bond.IsInRing()),
        ]
        edge_indices.extend([(u, v), (v, u)])
        edge_attrs.extend([bfeat, bfeat])

    x = torch.tensor(atom_feats, dtype=torch.float32)
    if edge_indices:
        edge_index = torch.tensor(edge_indices, dtype=torch.long).t().contiguous()
        edge_attr = torch.tensor(edge_attrs, dtype=torch.float32)
    else:
        edge_index = torch.zeros((2, 0), dtype=torch.long)
        edge_attr = torch.zeros((0, 6), dtype=torch.float32)

    global_vec = [
        desc["mw"] / 500.0,
        desc["logp"] / 10.0,
        desc["tpsa"] / 200.0,
        desc["hbd"] / 10.0,
        desc["hba"] / 15.0,
        desc["rotatable_bonds"] / 15.0,
        desc["ring_count"] / 8.0,
        desc["aromatic_rings"] / 6.0,
        desc["heavy_atoms"] / 50.0,
        desc["fraction_csp3"],
    ]
    u_tensor = torch.tensor([global_vec], dtype=torch.float32)
    data = Data(x=x, edge_index=edge_index, edge_attr=edge_attr, u=u_tensor)
    if target is not None:
        data.y = torch.tensor([float(target)], dtype=torch.float32)
    return data
