"""Canonical ``StrEnum`` definitions for backends, RPC commands, worker ops, and modes."""

from __future__ import annotations

from enum import StrEnum


class Backend(StrEnum):
    """Execution device and telemetry backend identifiers across workers and monitoring."""

    CUDA = "cuda"
    MPS = "mps"
    CPU = "cpu"
    DENSOR = "densor"
    META = "meta"
    AUTO = "auto"
    CONTROLLER = "controller"
    OFFLINE = "offline"
    UNKNOWN = "unknown"


class RpcCommand(StrEnum):
    """TCP RPC command identifiers exchanged between the controller and Densor workers."""

    PING = "PING"
    AUTH = "AUTH"
    INFO = "INFO"
    BATCH = "BATCH"
    REGISTER_SESSION = "REGISTER_SESSION"
    HEARTBEAT = "HEARTBEAT"
    UNREGISTER_SESSION = "UNREGISTER_SESSION"
    LIST_SHARDS = "LIST_SHARDS"
    GC = "GC"
    SYNC = "SYNC"
    BENCH_DMA = "BENCH_DMA"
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
    SCALED_MM = "SCALED_MM"
    BMM = "BMM"
    CONV_FWD = "CONV_FWD"
    CONV_BWD = "CONV_BWD"
    CAT = "CAT"
    ARANGE = "ARANGE"
    CUMSUM = "CUMSUM"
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
    GROUPED_MM = "GROUPED_MM"
    TOPK = "TOPK"
    SORT = "SORT"
    HISTC = "HISTC"
    INDEX = "INDEX"
    INDEX_PUT = "INDEX_PUT"
    SOLVE_TRIANGULAR = "SOLVE_TRIANGULAR"
    CUMMAX = "CUMMAX"
    GATHER = "GATHER"
    SCATTER = "SCATTER"
    SCATTER_ADD = "SCATTER_ADD"
    SEARCHSORTED = "SEARCHSORTED"
    ATEN = "ATEN"
    LOAD_SHARDS = "LOAD_SHARDS"
    REPLAY_DEFINE = "REPLAY_DEFINE"
    REPLAY_RUN = "REPLAY_RUN"
    REPLAY_DROP = "REPLAY_DROP"
    PREFETCH = "PREFETCH"
    P2P_CONFIGURE = "P2P_CONFIGURE"
    P2P_STATUS = "P2P_STATUS"
    P2P_WAIT = "P2P_WAIT"
    P2P_ABORT = "P2P_ABORT"
    SEND_SHARD = "SEND_SHARD"
    RECV_SHARD = "RECV_SHARD"
    ALL_GATHER = "ALL_GATHER"
    ALL_REDUCE = "ALL_REDUCE"
    REDUCE_SCATTER = "REDUCE_SCATTER"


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
CONTROL_NO_DELAY_COMMANDS: frozenset[RpcCommand] = SESSION_COMMANDS | frozenset(
    {
        RpcCommand.AUTH,
        RpcCommand.INFO,
        RpcCommand.BENCH_DMA,
        RpcCommand.P2P_CONFIGURE,
        RpcCommand.P2P_STATUS,
        RpcCommand.P2P_WAIT,
        RpcCommand.P2P_ABORT,
        RpcCommand.SEND_SHARD,
        RpcCommand.RECV_SHARD,
        RpcCommand.ALL_GATHER,
        RpcCommand.ALL_REDUCE,
        RpcCommand.REDUCE_SCATTER,
    }
)
P2P_JOB_COMMANDS: frozenset[RpcCommand] = frozenset(
    {
        RpcCommand.SEND_SHARD,
        RpcCommand.RECV_SHARD,
        RpcCommand.ALL_GATHER,
        RpcCommand.ALL_REDUCE,
        RpcCommand.REDUCE_SCATTER,
    }
)
PASSIVE_COMMANDS: frozenset[RpcCommand] = SESSION_COMMANDS | frozenset(
    {
        RpcCommand.AUTH,
        RpcCommand.PING,
        RpcCommand.INFO,
        RpcCommand.P2P_STATUS,
    }
)
NON_BATCHABLE_COMMANDS: frozenset[RpcCommand] = frozenset(
    {
        RpcCommand.AUTH,
        RpcCommand.BENCH_DMA,
        RpcCommand.P2P_CONFIGURE,
        RpcCommand.P2P_STATUS,
        RpcCommand.P2P_WAIT,
        RpcCommand.P2P_ABORT,
        RpcCommand.REPLAY_DEFINE,
        RpcCommand.REPLAY_RUN,
        RpcCommand.REPLAY_DROP,
        *P2P_JOB_COMMANDS,
    }
)


class SafetensorsDtype(StrEnum):
    """Mapping from safetensors JSON dtype tokens (member names) to densor wire dtype names."""

    BOOL = "bool"
    U8 = "uint8"
    I8 = "int8"
    I16 = "int16"
    F16 = "float16"
    BF16 = "bfloat16"
    I32 = "int32"
    F32 = "float32"
    F64 = "float64"
    I64 = "int64"
    F8_E4M3 = "float8_e4m3fn"
    F8_E5M2 = "float8_e5m2"


class SafetensorsSourceKind(StrEnum):
    """Origin kind for a resolved ``safetensors`` checkpoint shard."""

    LOCAL = "local"
    HTTP = "http"
    S3 = "s3"
    HF = "hf"


class SafetensorsScatterMode(StrEnum):
    """Fallback transfer strategy when workers lack local checkpoint shard files."""

    AUTO = "auto"
    P2P = "p2p"
    CONTROLLER = "controller"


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
    FLOOR = "floor"
    CEIL = "ceil"
    ROUND = "round"
    TRUNC = "trunc"
    EXPM1 = "expm1"
    RECIPROCAL = "reciprocal"
    LEAKY_RELU = "leaky_relu"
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
    EQ_SCALAR = "eq_scalar"
    NE_SCALAR = "ne_scalar"
    LT_SCALAR = "lt_scalar"
    LE_SCALAR = "le_scalar"
    GT_SCALAR = "gt_scalar"
    GE_SCALAR = "ge_scalar"
    SIGN = "sign"
    SOFTPLUS = "softplus"
    BITWISE_NOT = "bitwise_not"
    FLOOR_DIVIDE_SCALAR = "floor_divide_scalar"
    REMAINDER_SCALAR = "remainder_scalar"
    BITWISE_AND_SCALAR = "bitwise_and_scalar"
    BITWISE_OR_SCALAR = "bitwise_or_scalar"
    BITWISE_XOR_SCALAR = "bitwise_xor_scalar"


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
    EQ = "eq"
    NE = "ne"
    LT = "lt"
    LE = "le"
    GT = "gt"
    GE = "ge"
    FLOOR_DIVIDE = "floor_divide"
    REMAINDER = "remainder"
    BITWISE_AND = "bitwise_and"
    BITWISE_OR = "bitwise_or"
    BITWISE_XOR = "bitwise_xor"
    MASKED_FILL_SCALAR = "masked_fill_scalar"
    MAXIMUM = "maximum"
    MINIMUM = "minimum"
    POW = "pow"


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
    ANY = "any"
    ARGMAX = "argmax"
    ARGMIN = "argmin"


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
    TIER2 = "tier2"


class StrictMode(StrEnum):
    """Fallback guard modes accepted by ``densor.strict(...)`` and ``DENSOR_STRICT``."""

    OFF = "off"
    WARN = "warn"
    ERROR = "error"


class WorkerStatus(StrEnum):
    """Availability status values for cluster and local workers."""

    ONLINE = "online"
    DEGRADED = "degraded"
    OFFLINE = "offline"
    LOCAL = "local"


class ClusterHealth(StrEnum):
    """Aggregate health state for the connected Densor cluster."""

    HEALTHY = "healthy"
    DEGRADED = "degraded"
    OFFLINE = "offline"
    LOCAL = "local"


class NodeEventKind(StrEnum):
    """Lifecycle transition event kinds emitted for cluster workers."""

    DEGRADED = "degraded"
    RECONNECTING = "reconnecting"
    REJOINED = "rejoined"
    WAKE_DETECTED = "wake_detected"
    ENDPOINT_UPDATED = "endpoint_updated"


class TelemetrySource(StrEnum):
    """Hardware telemetry collector source identifiers for a worker."""

    NVIDIA_SMI = "nvidia-smi"
    IOREG_MPS = "ioreg+mps"
    CPU = "cpu"
    DEGRADED = "degraded"
    OFFLINE = "offline"
    UNKNOWN = "unknown"


class TopologyNodeKind(StrEnum):
    """Node role classifications in the cluster topology graph."""

    CONTROLLER = "controller"
    WORKER = "worker"


class TopologyEdgeKind(StrEnum):
    """Link classifications connecting cluster topology graph nodes."""

    CONTROL = "control"
    P2P = "p2p"


class TopologyLayout(StrEnum):
    """Layout algorithm identifiers for the cluster topology graph."""

    HUB_AND_SPOKE = "hub-and-spoke"
    MESH = "mesh"
    DAG = "dag"


class TransportKind(StrEnum):
    """Underlying transport protocols for controller-to-worker links."""

    TCP = "tcp"
    LOOPBACK = "loopback"


class ClusterMode(StrEnum):
    """Collection source modes for cluster snapshots and the debug dashboard."""

    CLUSTER = "cluster"
    LOCAL = "local"
    STATE_FILE = "state-file"


class ShardTierSummary(StrEnum):
    """Aggregate memory tier residency labels across a sharded logical tensor."""

    TIER0 = "tier0"
    TIER1 = "tier1"
    TIER2 = "tier2"
    MIXED = "mixed"


class TierFilter(StrEnum):
    """Supported tier filter values for ``GET /api/shards`` queries."""

    ALL = "all"
    TIER0 = "tier0"
    TIER1 = "tier1"
    TIER2 = "tier2"
    MIXED = "mixed"


class ShardSource(StrEnum):
    """Origin subsystem reporting a tracked tensor storage entry."""

    RUNTIME = "runtime"
    WORKER = "worker"


class OpPath(StrEnum):
    """Execution dispatch paths recorded in the runtime operation ring buffer."""

    NATIVE = "native"
    CPU_FALLBACK = "cpu_fallback"


class SessionStatus(StrEnum):
    """Controller and worker session lease lifecycle statuses."""

    ACTIVE = "active"
    UNTRACKED = "untracked"


class ProbeAction(StrEnum):
    """Supported loopback diagnostic probe actions for ``POST /api/probe``."""

    ALLOC = "alloc"
    NATIVE_OP = "native_op"
    FALLBACK_OP = "fallback_op"
    CLEAR_PROBE = "clear_probe"


class P2PAlgorithm(StrEnum):
    """Collective communication algorithms for worker peer rings/trees."""

    RING = "ring"
    TREE = "tree"


class PeerFrameKind(StrEnum):
    """Frame command identifiers exchanged over direct worker-to-worker links."""

    HELLO = "PEER_HELLO"
    HELLO_ACK = "PEER_HELLO_ACK"
    CHUNK = "P2P_CHUNK"
    ABORT = "P2P_ABORT"


class P2PCollectiveOp(StrEnum):
    """Reduce operations supported by P2P collective workers."""

    SUM = "sum"
    MEAN = "mean"


class WireCompression(StrEnum):
    """Optional wire payload compression codecs."""

    OFF = "off"
    NONE = "none"
    RAW = "raw"
    LZ4 = "lz4"


class WireDtype(StrEnum):
    """Optional lossy wire payload dtype casting modes."""

    OFF = "off"
    BF16 = "bf16"
    FP8_E4M3FN = "fp8_e4m3fn"
    FP8_E5M2 = "fp8_e5m2"


class QuantMethod(StrEnum):
    """Supported HuggingFace quantization formats for direct Densor loading."""

    FP8 = "fp8"
    FBGEMM_FP8 = "fbgemm_fp8"
    COMPRESSED_TENSORS = "compressed-tensors"
    BITS_AND_BYTES = "bitsandbytes"
    GPTQ = "gptq"
    AWQ = "awq"


class DeviceTargetKind(StrEnum):
    """Placement target classifications for heterogeneous ``device_map`` entries."""

    DENSOR = "densor"
    DENSOR_WORKER = "densor_worker"
    CPU = "cpu"
    DISK = "disk"
    OTHER = "other"


class PeftType(StrEnum):
    """Supported PEFT adapter types for Densor checkpoint loading."""

    LORA = "LORA"


class CheckpointFormat(StrEnum):
    """Recognized checkpoint serialization formats for HuggingFace loading."""

    SAFETENSORS = "safetensors"
    LEGACY_BIN = "legacy_bin"


class DoctorStatus(StrEnum):
    """Outcome status for an individual ``densor doctor`` diagnostic check."""

    PASS = "pass"
    WARN = "warn"
    FAIL = "fail"
    SKIP = "skip"


class DoctorCategory(StrEnum):
    """Subsystem grouping for ``densor doctor`` diagnostic checks."""

    ENVIRONMENT = "environment"
    EXTENSION = "extension"
    CLUSTER = "cluster"
    BANDWIDTH = "bandwidth"
    NVML = "nvml"


__all__ = [
    "Backend",
    "BinaryOp",
    "CONTROL_NO_DELAY_COMMANDS",
    "CheckpointFormat",
    "ClusterHealth",
    "ClusterMode",
    "DeviceTargetKind",
    "DoctorCategory",
    "DoctorStatus",
    "IndexSelectMode",
    "InplaceInitOp",
    "MatmulOp",
    "MemoryTier",
    "NodeEventKind",
    "OpPath",
    "PASSIVE_COMMANDS",
    "ProbeAction",
    "QuantMethod",
    "PeftType",
    "ReduceOp",
    "NON_BATCHABLE_COMMANDS",
    "P2PAlgorithm",
    "P2PCollectiveOp",
    "P2P_JOB_COMMANDS",
    "PeerFrameKind",
    "RpcCommand",
    "SESSION_COMMANDS",
    "SESSION_LIFECYCLE_COMMANDS",
    "SafetensorsDtype",
    "SafetensorsScatterMode",
    "SafetensorsSourceKind",
    "SessionStatus",
    "ShardSource",
    "ShardTierSummary",
    "StrictMode",
    "TelemetrySource",
    "TernaryOp",
    "TierFilter",
    "TopologyEdgeKind",
    "TopologyLayout",
    "TopologyNodeKind",
    "TransportKind",
    "UnaryOp",
    "WireCompression",
    "WireDtype",
    "WorkerStatus",
]
