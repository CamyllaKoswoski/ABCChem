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


def smiles_to_pyg_graph(smiles: str, target: Optional[float] = None):
    """Convert SMILES to a PyTorch Geometric `Data` graph with atomic & bond features."""
    import torch
    from rdkit import Chem
    from torch_geometric.data import Data

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None

    atom_feats: List[List[float]] = []
    for atom in mol.GetAtoms():
        atom_feats.append(
            [
                float(atom.GetAtomicNum()),
                float(atom.GetTotalDegree()),
                float(atom.GetFormalCharge()),
                float(atom.GetTotalNumHs()),
                float(atom.GetIsAromatic()),
                float(atom.IsInRing()),
                float(atom.GetMass()) / 100.0,
            ]
        )

    edge_indices: List[Tuple[int, int]] = []
    edge_attrs: List[List[float]] = []
    for bond in mol.GetBonds():
        u, v = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        bfeat = [
            float(bond.GetBondTypeAsDouble()),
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
        edge_attr = torch.zeros((0, 3), dtype=torch.float32)

    data = Data(x=x, edge_index=edge_index, edge_attr=edge_attr)
    if target is not None:
        data.y = torch.tensor([float(target)], dtype=torch.float32)
    return data
