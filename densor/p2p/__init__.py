"""Direct worker-to-worker P2P mesh links, jobs, executors, and controller planning."""

from __future__ import annotations

from ..enums import P2PAlgorithm, P2PCollectiveOp, PeerFrameKind
from .config import (
    _CollectiveGeometry,
    build_geometry,
    chunk_elems_for,
    num_elements,
    p2p_disabled,
    resolve_p2p_algo,
    resolve_p2p_chunk_bytes,
    resolve_p2p_timeout_s,
)
from .controller import ControllerP2P, is_link_failure, rows_for_row_shards
from .executors import execute_p2p_job
from .jobs import (
    P2PJob,
    P2PJobFuture,
    abort_all_p2p_jobs,
    abort_p2p_jobs,
    abort_session_p2p_jobs,
    job_peer_ids,
    join_p2p_jobs,
    join_threads,
    launch_p2p_job,
    wait_p2p_jobs,
)
from .links import PeerLink, PeerTable

__all__ = [
    "ControllerP2P",
    "is_link_failure",
    "P2PAlgorithm",
    "P2PCollectiveOp",
    "P2PJob",
    "P2PJobFuture",
    "PeerFrameKind",
    "PeerLink",
    "PeerTable",
    "_CollectiveGeometry",
    "abort_all_p2p_jobs",
    "abort_p2p_jobs",
    "abort_session_p2p_jobs",
    "build_geometry",
    "chunk_elems_for",
    "execute_p2p_job",
    "job_peer_ids",
    "join_p2p_jobs",
    "join_threads",
    "launch_p2p_job",
    "num_elements",
    "p2p_disabled",
    "resolve_p2p_algo",
    "resolve_p2p_chunk_bytes",
    "resolve_p2p_timeout_s",
    "rows_for_row_shards",
    "wait_p2p_jobs",
]
