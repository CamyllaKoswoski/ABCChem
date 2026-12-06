"""Deterministic SMARTS/SMIRKS environmental degradation cascade generator (RDKit)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from ..models.bayesian.pathway_uncertainty import BayesianPathwayModel
from .rule_schema import ReactionRule


@dataclass(frozen=True)
class CascadeConfig:
    """Configuration for deterministic environmental degradation cascades."""

    environmental_matrix: str = "surface_water"
    max_generations: int = 2
    deduplicate_by_inchikey: bool = True
    max_nodes_per_generation: int = 25
    max_total_nodes: int = 60
    min_pathway_probability: float = 0.05
    min_molecular_weight: float = 30.0


@dataclass
class CascadeNode:
    """Single molecule node generated during cascade expansion."""

    node_id: str
    label: str
    smiles: str
    inchikey: str
    generation: int
    mw: Optional[float] = None
    logp: Optional[float] = None
    tpsa: Optional[float] = None
    pathway_prob: float = 1.0
    pathway_prob_ci_low: float = 1.0
    pathway_prob_ci_high: float = 1.0
    rule_history: List[str] = field(default_factory=list)


@dataclass
class CascadeEdge:
    """Directed transformation edge linking parent -> transformation product."""

    source_id: str
    target_id: str
    rule_id: str
    rule_name: str
    pathway_type: str
    step_prob_mean: float
    step_prob_ci_low: float
    step_prob_ci_high: float
    generation: int


def _require_rdkit():
    try:
        from rdkit import Chem
        from rdkit.Chem import Descriptors, rdChemReactions, rdinchi

        return Chem, Descriptors, rdChemReactions, rdinchi
    except ImportError as exc:
        raise ImportError(
            "RDKit is required to execute SMARTS/SMIRKS transformation cascades. "
            "Install it via `conda env create -f environment.yml` or `pip install rdkit`."
        ) from exc


def _mol_properties(mol, Chem, Descriptors, rdinchi) -> Optional[Tuple[str, str, float, float, float]]:
    canon_smiles = Chem.MolToSmiles(mol, canonical=True)
    if not canon_smiles or "~" in canon_smiles or "*" in canon_smiles:
        return None
    reparsed = Chem.MolFromSmiles(canon_smiles)
    if reparsed is None:
        return None
    try:
        inchikey = (rdinchi.MolToInchiKey(reparsed) or "").strip()
    except Exception:
        inchikey = ""
    if not inchikey:
        return None
    mw = float(Descriptors.MolWt(reparsed))
    logp = float(Descriptors.MolLogP(reparsed))
    tpsa = float(Descriptors.TPSA(reparsed))
    return canon_smiles, inchikey, mw, logp, tpsa


def _rule_matches_molecule(mol, rule: ReactionRule, Chem) -> bool:
    if rule.reactant_smarts:
        matched_any = False
        for sm in rule.reactant_smarts:
            pat = Chem.MolFromSmarts(sm)
            if pat is not None and mol.HasSubstructMatch(pat):
                matched_any = True
                break
        if not matched_any:
            return False
    for ex_sm in rule.excluded_reactant_smarts:
        ex_pat = Chem.MolFromSmarts(ex_sm)
        if ex_pat is not None and mol.HasSubstructMatch(ex_pat):
            return False
    return True


def run_deterministic_cascade(
    parent_smiles: str,
    parent_label: str,
    rules: List[ReactionRule],
    config: CascadeConfig,
    bayesian_pathway_model: Optional[BayesianPathwayModel] = None,
) -> Tuple[List[CascadeNode], List[CascadeEdge], Dict[str, object]]:
    """Expand a deterministic multi-generation transformation cascade using SMARTS/SMIRKS.

    Guarantees deterministic ordering by sorting rules and canonical products, deduplicates
    by InChIKey, and attaches Bayesian pathway probabilities and 95% credible intervals.
    """
    Chem, Descriptors, rdChemReactions, rdinchi = _require_rdkit()
    parent_mol = Chem.MolFromSmiles(parent_smiles)
    if parent_mol is None:
        raise ValueError(f"Invalid parent SMILES: {parent_smiles}")

    bmodel = bayesian_pathway_model or BayesianPathwayModel()
    compiled_rules: List[Tuple[ReactionRule, object]] = []
    skipped_rules: List[str] = []

    for rule in sorted(rules, key=lambda r: (r.pathway_type, r.rule_id)):
        bmodel.register_rule(rule.rule_id, rule.prior_probability)
        try:
            rxn = rdChemReactions.ReactionFromSmarts(rule.smirks)
            if rxn is None:
                skipped_rules.append(rule.rule_id)
                continue
            compiled_rules.append((rule, rxn))
        except Exception:
            skipped_rules.append(rule.rule_id)

    parent_props = _mol_properties(parent_mol, Chem, Descriptors, rdinchi)
    if parent_props is None:
        raise ValueError(f"Parent SMILES failed canonicalization/InChIKey validation: {parent_smiles}")
    p_smiles, p_ik, p_mw, p_logp, p_tpsa = parent_props
    root = CascadeNode(
        node_id="N000",
        label=parent_label or p_smiles,
        smiles=p_smiles,
        inchikey=p_ik,
        generation=0,
        mw=p_mw,
        logp=p_logp,
        tpsa=p_tpsa,
        pathway_prob=1.0,
        pathway_prob_ci_low=1.0,
        pathway_prob_ci_high=1.0,
        rule_history=[],
    )

    nodes_by_key: Dict[str, CascadeNode] = {p_ik if config.deduplicate_by_inchikey else p_smiles: root}
    edges: List[CascadeEdge] = []
    seen_edges = set()
    frontier: List[CascadeNode] = [root]
    pruned_by_prob = 0
    pruned_by_mw = 0
    pruned_by_limit = 0
    rejected_invalid_products = 0

    for gen in range(1, config.max_generations + 1):
        next_candidates: List[Tuple[float, CascadeNode, CascadeEdge]] = []
        for parent in frontier:
            mol = Chem.MolFromSmiles(parent.smiles)
            if mol is None:
                continue
            for rule, rxn in compiled_rules:
                if not _rule_matches_molecule(mol, rule, Chem):
                    continue
                try:
                    product_sets = rxn.RunReactants((mol,))
                except Exception:
                    continue
                if not product_sets:
                    continue

                step_est = bmodel.estimate_path([rule.rule_id])
                path_rules = parent.rule_history + [rule.rule_id]
                cum_est = bmodel.estimate_path(path_rules)
                if cum_est.mean < config.min_pathway_probability:
                    pruned_by_prob += 1
                    continue

                prod_entries: Dict[str, Tuple[str, str, float, float, float]] = {}
                for pset in product_sets:
                    for pmol in pset:
                        try:
                            Chem.SanitizeMol(pmol)
                            props = _mol_properties(pmol, Chem, Descriptors, rdinchi)
                        except Exception:
                            rejected_invalid_products += 1
                            continue
                        if props is None:
                            rejected_invalid_products += 1
                            continue
                        c_smi, c_ik, c_mw, c_logp, c_tpsa = props
                        if c_mw < config.min_molecular_weight:
                            pruned_by_mw += 1
                            continue
                        key = c_ik if config.deduplicate_by_inchikey else c_smi
                        if key not in prod_entries:
                            prod_entries[key] = (c_smi, c_ik, c_mw, c_logp, c_tpsa)

                for key in sorted(prod_entries.keys()):
                    c_smi, c_ik, c_mw, c_logp, c_tpsa = prod_entries[key]
                    if key == (parent.inchikey if config.deduplicate_by_inchikey else parent.smiles):
                        continue
                    candidate_node = CascadeNode(
                        node_id="",
                        label=f"TP_G{gen}_{c_ik[:8]}",
                        smiles=c_smi,
                        inchikey=c_ik,
                        generation=gen,
                        mw=c_mw,
                        logp=c_logp,
                        tpsa=c_tpsa,
                        pathway_prob=cum_est.mean,
                        pathway_prob_ci_low=cum_est.ci_low,
                        pathway_prob_ci_high=cum_est.ci_high,
                        rule_history=path_rules,
                    )
                    candidate_edge = CascadeEdge(
                        source_id=parent.node_id,
                        target_id=key,
                        rule_id=rule.rule_id,
                        rule_name=rule.name,
                        pathway_type=rule.pathway_type,
                        step_prob_mean=step_est.mean,
                        step_prob_ci_low=step_est.ci_low,
                        step_prob_ci_high=step_est.ci_high,
                        generation=gen,
                    )
                    next_candidates.append((cum_est.mean, candidate_node, candidate_edge))

        next_candidates.sort(key=lambda item: (-item[0], item[1].inchikey, item[2].rule_id))
        new_frontier: List[CascadeNode] = []
        added_this_gen = 0

        for _, cand_node, cand_edge in next_candidates:
            key = cand_node.inchikey if config.deduplicate_by_inchikey else cand_node.smiles
            if key in nodes_by_key:
                target_node = nodes_by_key[key]
                if cand_node.pathway_prob > target_node.pathway_prob:
                    target_node.pathway_prob = cand_node.pathway_prob
                    target_node.pathway_prob_ci_low = cand_node.pathway_prob_ci_low
                    target_node.pathway_prob_ci_high = cand_node.pathway_prob_ci_high
            else:
                if (
                    added_this_gen >= config.max_nodes_per_generation
                    or len(nodes_by_key) >= config.max_total_nodes
                ):
                    pruned_by_limit += 1
                    continue
                cand_node.node_id = f"N{len(nodes_by_key):03d}"
                nodes_by_key[key] = cand_node
                target_node = cand_node
                new_frontier.append(cand_node)
                added_this_gen += 1

            edge_sig = (cand_edge.source_id, target_node.node_id, cand_edge.rule_id)
            if edge_sig not in seen_edges:
                seen_edges.add(edge_sig)
                cand_edge.target_id = target_node.node_id
                edges.append(cand_edge)

        frontier = new_frontier
        if not frontier:
            break

    nodes = sorted(nodes_by_key.values(), key=lambda n: n.node_id)
    summary = {
        "matrix": config.environmental_matrix,
        "max_generations": config.max_generations,
        "compiled_rules": len(compiled_rules),
        "skipped_uncompilable_rules": len(skipped_rules),
        "total_nodes": len(nodes),
        "total_edges": len(edges),
        "pruned_by_probability": pruned_by_prob,
        "pruned_by_mw": pruned_by_mw,
        "pruned_by_node_limit": pruned_by_limit,
        "rejected_invalid_products": rejected_invalid_products,
    }
    return nodes, edges, summary
