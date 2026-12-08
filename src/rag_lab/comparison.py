"""Choosing saved evaluations and checking whether they can be compared."""

from collections.abc import Sequence

from rag_lab.provenance import Evaluation, ProvenanceStore


def select_evaluations(
    store: ProvenanceStore, evaluation_ids: Sequence[str]
) -> list[Evaluation]:
    """Return the evaluations in the order given; at least two different ones.

    Each value is a full ID or the start of one (four characters or more).
    """
    selected: dict[str, Evaluation] = {}
    for given in evaluation_ids:
        matches = store.find_evaluations(given)
        if not matches:
            raise ValueError(f"No evaluation with id '{given}'.")
        if len(matches) > 1:
            full = ", ".join(e.evaluation_id for e in matches)
            raise ValueError(f"Id '{given}' matches several evaluations: {full}.")
        selected[matches[0].evaluation_id] = matches[0]
    if len(selected) < 2:
        raise ValueError("Give at least two different values for --eval-ids.")
    return list(selected.values())


def comparison_warnings(evaluations: Sequence[Evaluation]) -> list[str]:
    """Reasons why the scores may not be directly comparable."""
    warnings = []
    if len({e.questions_checksum for e in evaluations}) > 1:
        warnings.append("Different question files: scores are not directly comparable.")
    if len({e.corpus_version for e in evaluations}) > 1:
        warnings.append("Different corpora: scores are not directly comparable.")
    limits = {(e.top_k, e.token_budget) for e in evaluations}
    if len(limits) > 1:
        if all(budget is None for _, budget in limits):
            warnings.append(
                "Different top-k: precision, hit, MRR and nDCG are not directly "
                "comparable; read coverage next to tokens."
            )
        else:
            warnings.append(
                "Different limits: compare evaluations made with the same token budget."
            )
    return warnings
