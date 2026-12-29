ELEAZAR_NODE_ID = "ELEAZAR"
ELEAZAR_NODE_TYPE = "disease"
ELEAZAR_NAME = "Eleazar"

ELEAZAR_GENES: tuple[str, ...] = (
    "ALDH3A2",
    "PHYH",
    "PEX7",
    "TGM1",
    "ABCA12",
    "ALOX12B",
    "FBN1",
    "TGFB1",
    "TGFBR1",
    "TGFBR2",
    "SMAD3",
    "CCN2",
    "COL1A1",
    "PMP22",
    "MPZ",
    "MFN2",
)

ELEAZAR_PHENOTYPES: tuple[str, ...] = (
    "Ichthyosis",
    "Hyperkeratosis",
    "Hyperpigmentation of the skin",
    "Dry skin",
    "Thickened skin",
    "Scleroderma",
    "Flexion contracture",
    "Limitation of joint mobility",
    "Peripheral neuropathy",
    "Demyelinating peripheral neuropathy",
    "Hypoesthesia",
    "Distal muscle weakness",
    "Paralysis",
    "Fatigue",
)

ELEAZAR_NAME_ALIASES: dict[tuple[str, str], str] = {
    ("gene/protein", "ctgf"): "CCN2",
    ("effect/phenotype", "ichthyosis"): "Generalized ichthyosis",
    (
        "effect/phenotype",
        "hyperpigmentation of the skin",
    ): "Generalized hyperpigmentation",
    ("effect/phenotype", "scleroderma"): "Proximal scleroderma",
}


def _resolve_single(
    name_to_id_by_type: dict[str, dict[str, tuple[str, str]]],
    ntype: str,
    query: str,
) -> tuple[str, str]:
    lookup = name_to_id_by_type.get(ntype, {})
    key = query.strip().lower()
    if key in lookup:
        return lookup[key]
    alias = ELEAZAR_NAME_ALIASES.get((ntype, key))
    if alias is not None and alias.strip().lower() in lookup:
        return lookup[alias.strip().lower()]
    raise KeyError(
        f"Could not resolve Eleazar target ({ntype!r}, {query!r}) in knowledge graph."
    )


def resolve_eleazar_edges(
    name_to_id_by_type: dict[str, dict[str, tuple[str, str]]],
) -> tuple[list[tuple[str, str, str, str, str]], dict[str, list[dict[str, str]]]]:
    edges: list[tuple[str, str, str, str, str]] = []
    resolved: dict[str, list[dict[str, str]]] = {
        "disease_protein": [],
        "disease_phenotype_positive": [],
    }

    for gene in ELEAZAR_GENES:
        nid, canon_name = _resolve_single(name_to_id_by_type, "gene/protein", gene)
        edges.append(
            (ELEAZAR_NODE_TYPE, ELEAZAR_NODE_ID, "disease_protein", "gene/protein", nid)
        )
        resolved["disease_protein"].append(
            {"query": gene, "node_id": nid, "canonical_name": canon_name}
        )

    for pheno in ELEAZAR_PHENOTYPES:
        nid, canon_name = _resolve_single(name_to_id_by_type, "effect/phenotype", pheno)
        edges.append(
            (
                ELEAZAR_NODE_TYPE,
                ELEAZAR_NODE_ID,
                "disease_phenotype_positive",
                "effect/phenotype",
                nid,
            )
        )
        resolved["disease_phenotype_positive"].append(
            {"query": pheno, "node_id": nid, "canonical_name": canon_name}
        )

    return edges, resolved
