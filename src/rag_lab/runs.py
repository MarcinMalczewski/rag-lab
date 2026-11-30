"""Choosing, naming and resetting runs."""

import re

from rag_lab.provenance import ProvenanceStore, Run
from rag_lab.vector_store import QdrantIndex, run_collection

_RUN_NAME = re.compile(r"[a-z0-9_-]+")


def validate_run_name(name: str) -> None:
    """Raise ValueError unless the name uses only a-z, 0-9, "-" and "_".

    >>> validate_run_name("nfcorpus-baseline_2")
    """
    if not _RUN_NAME.fullmatch(name):
        raise ValueError(
            f"Invalid run name '{name}': use lowercase letters, digits, '-' and '_'."
        )


def find_run(
    store: ProvenanceStore, run_id: str | None = None, run_name: str | None = None
) -> Run:
    """Return the run with the given ID or name, whatever its status."""
    if run_id is not None:
        run = store.get_run(run_id)
        if run is None:
            raise ValueError(f"No run with id '{run_id}'.")
        return run
    if run_name is None:
        raise ValueError("Give a run id or a run name.")
    run = store.get_run_by_name(run_name)
    if run is None:
        raise ValueError(
            f"No run named '{run_name}' (failed runs are found by id only)."
        )
    return run


def searchable_run(
    store: ProvenanceStore,
    *,
    run_id: str | None = None,
    run_name: str | None = None,
    setup_id: str | None = None,
) -> Run:
    """Resolve the run to search: by ID, name, or a setup's latest complete run."""
    if setup_id is not None:
        run = store.latest_complete_run(setup_id)
        if run is None:
            raise ValueError(
                f"Setup '{setup_id}' has no complete run; run `raglab ingest` first."
            )
        return run
    run = find_run(store, run_id, run_name)
    if run.status != "complete":
        raise ValueError(
            f"Run {run.run_id} has status '{run.status}'; "
            "only complete runs can be searched."
        )
    if run.collection is None:
        raise ValueError(
            f"Run {run.run_id} has no vectors left "
            "(overwritten by a later ingest); ingest again."
        )
    return run


def reset_run(run: Run, index: QdrantIndex, store: ProvenanceStore) -> None:
    """Permanently delete a run: its vectors, record and evaluations."""
    own = run_collection(run.run_id)
    index.delete_collection(own)
    if run.collection is not None and run.collection != own:
        # A collection shared by earlier runs: remove only this run's points.
        index.delete_points(run.collection, run_id=run.run_id)
        if index.exists(run.collection) and index.count(run.collection) == 0:
            index.delete_collection(run.collection)
    # Last, so a Qdrant failure leaves the record and the reset can be repeated.
    store.delete_run(run.run_id)
