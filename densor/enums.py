"""Canonical ``StrEnum`` definitions for backends, RPC commands, worker ops, and modes."""

from __future__ import annotations

from enum import StrEnum


class Backend(StrEnum):
    """Execution device and telemetry backend identifiers across workers and monitoring."""

    CUDA = "cuda"
    MPS = "mps"
    CPU = "cpu"
    AUTO = "auto"
    CONTROLLER = "controller"
    OFFLINE = "offline"
    UNKNOWN = "unknown"


class RpcCommand(StrEnum):
    """TCP RPC command identifiers exchanged between the controller and Densor workers."""

    PING = "PING"
    INFO = "INFO"
    BATCH = "BATCH"
    REGISTER_SESSION = "REGISTER_SESSION"
    HEARTBEAT = "HEARTBEAT"
    UNREGISTER_SESSION = "UNREGISTER_SESSION"
    LIST_SHARDS = "LIST_SHARDS"
    GC = "GC"
    SYNC = "SYNC"
    ALLOC_EMPTY = "ALLOC_EMPTY"
    PUT = "PUT"
    GET = "GET"
    GET_SLICE = "GET_SLICE"
    FREE = "FREE"
    COPY_SHARD = "COPY_SHARD"
    COPY_VIEW = "COPY_VIEW"
    INPLACE_INIT = "INPLACE_INIT"
    UNARY = "UNARY"
    BINARY = "BINARY"
    TERNARY = "TERNARY"
    REDUCE = "REDUCE"
    REDUCE_TO_SHARD = "REDUCE_TO_SHARD"
    MM = "MM"
    MM_PARTIAL = "MM_PARTIAL"
    BMM = "BMM"
    CAT = "CAT"
    INDEX_SELECT = "INDEX_SELECT"
    EMBEDDING_BWD = "EMBEDDING_BWD"
    LAYER_NORM_FWD = "LAYER_NORM_FWD"
    LAYER_NORM_BWD = "LAYER_NORM_BWD"
    RMS_NORM_FWD = "RMS_NORM_FWD"
    RMS_NORM_BWD = "RMS_NORM_BWD"
    SOFTMAX = "SOFTMAX"
    SOFTMAX_BWD = "SOFTMAX_BWD"
    SDPA_FWD = "SDPA_FWD"
    SDPA_BWD = "SDPA_BWD"
    NLL_LOSS_FWD = "NLL_LOSS_FWD"
    NLL_LOSS_BWD = "NLL_LOSS_BWD"
    FUSED_ADAMW = "FUSED_ADAMW"


SESSION_COMMANDS: frozenset[RpcCommand] = frozenset(
    {
        RpcCommand.REGISTER_SESSION,
        RpcCommand.HEARTBEAT,
        RpcCommand.UNREGISTER_SESSION,
    }
)
SESSION_LIFECYCLE_COMMANDS: frozenset[RpcCommand] = frozenset(
    {
        RpcCommand.REGISTER_SESSION,
        RpcCommand.UNREGISTER_SESSION,
    }
)
CONTROL_NO_DELAY_COMMANDS: frozenset[RpcCommand] = SESSION_COMMANDS | frozenset({RpcCommand.INFO})


class InplaceInitOp(StrEnum):
    """Supported worker ``INPLACE_INIT`` operation names."""

    ZERO = "zero_"
    FILL = "fill_"
    NORMAL = "normal_"
    UNIFORM = "uniform_"


class UnaryOp(StrEnum):
    """Supported worker ``UNARY`` operation names."""

    RELU = "relu"
    NEG = "neg"
    ABS = "abs"
    EXP = "exp"
    LOG = "log"
    SIN = "sin"
    COS = "cos"
    TANH = "tanh"
    SIGMOID = "sigmoid"
    SQRT = "sqrt"
    RSQRT = "rsqrt"
    ISNEGINF = "isneginf"
    TRIL = "tril"
    TRIU = "triu"
    GELU = "gelu"
    SILU = "silu"
    MUL_SCALAR = "mul_scalar"
    ADD_SCALAR = "add_scalar"
    SUB_SCALAR = "sub_scalar"
    DIV_SCALAR = "div_scalar"
    POW_SCALAR = "pow_scalar"
    CLAMP = "clamp"
    CAST = "cast"


class BinaryOp(StrEnum):
    """Supported worker ``BINARY`` operation names."""

    ADD = "add"
    SUB = "sub"
    MUL = "mul"
    DIV = "div"
    LERP_SCALAR = "lerp_scalar"
    THRESHOLD_BACKWARD = "threshold_backward"
    SILU_BACKWARD = "silu_backward"
    GELU_BACKWARD = "gelu_backward"
    SIGMOID_BACKWARD = "sigmoid_backward"
    TANH_BACKWARD = "tanh_backward"


class TernaryOp(StrEnum):
    """Supported worker ``TERNARY`` operation names."""

    ADDCMUL = "addcmul"
    ADDCDIV = "addcdiv"
    WHERE = "where"


class ReduceOp(StrEnum):
    """Supported worker ``REDUCE`` and ``REDUCE_TO_SHARD`` operation names."""

    SUM = "sum"
    MEAN = "mean"
    AMAX = "amax"
    AMIN = "amin"
    ALL = "all"


class MatmulOp(StrEnum):
    """Supported worker ``MM`` operation names."""

    MM = "mm"
    ADDMM = "addmm"


class IndexSelectMode(StrEnum):
    """Execution modes for worker ``INDEX_SELECT`` RPCs."""

    LOCAL = "local"
    VOCAB_PARTIAL = "vocab_partial"


class MemoryTier(StrEnum):
    """Storage tier identifiers for worker shard placement."""

    TIER0 = "tier0"
    TIER1 = "tier1"


class StrictMode(StrEnum):
    """Fallback guard modes accepted by ``densor.strict(...)`` and ``DENSOR_STRICT``."""

    OFF = "off"
    WARN = "warn"
    ERROR = "error"


__all__ = [
    "Backend",
    "BinaryOp",
    "CONTROL_NO_DELAY_COMMANDS",
    "IndexSelectMode",
    "InplaceInitOp",
    "MatmulOp",
    "MemoryTier",
    "ReduceOp",
    "RpcCommand",
    "SESSION_COMMANDS",
    "SESSION_LIFECYCLE_COMMANDS",
    "StrictMode",
    "TernaryOp",
    "UnaryOp",
]
