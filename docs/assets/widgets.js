/* Interactive figures for Densor documentation.
   Zero external dependencies; pure DOM/CSS layout (no overflowing SVGs). */

function el(tag, cls, text) {
  const node = document.createElement(tag);
  if (cls) node.className = cls;
  if (text !== undefined) node.textContent = text;
  return node;
}

/* ==========================================================================
 * 1. dispatch-tracer: step through PyTorch -> PrivateUse1 -> TCP -> GPUs
 * ========================================================================== */
function mountDispatchTracer(root) {
  root.classList.add("w");

  const OPS = {
    randn: {
      label: "torch.randn(16384, 16384, device='densor:0')",
      kind: "Native Distributed",
      verdictCls: "good",
      wireBytes: "~320 B (RPC headers only, 0 B tensor transfer)",
      cudaWork: "empty([8192, 16384]) + normal_() on RTX 5070 Ti (512 MiB)",
      mpsWork: "empty([8192, 16384]) + normal_() on Apple M1 Pro (512 MiB)",
      stages: [
        "Controller calls aten::empty.memory_format + aten::normal_ on device='densor:0'.",
        "csrc/densor_backend.cpp allocates DensorStorageMeta{sid, 1GiB} (0 B local VRAM) and calls on_alloc.",
        "densor/runtime/ splits dim 0 into [0:8192] (Worker 0) and [8192:16384] (Worker 1), queuing ALLOC_EMPTY + INPLACE_INIT asynchronously.",
        "Consecutive zero-payload ops coalesce into a TCP BATCH frame (!QQ + JSON) framed natively by densor._net with the GIL released; received payload leases use the pooled pinned staging buffers.",
        "RTX 5070 Ti allocates 512 MiB Tier-0 CUDA VRAM; Apple M1 Pro allocates 512 MiB Tier-0 Metal VRAM simultaneously."
      ]
    },
    add: {
      label: "z = x + y  (async pipelined)",
      kind: "Native Distributed (Zero Copy)",
      verdictCls: "good",
      wireBytes: "~190 B coalesced in BATCH (0 B payload)",
      cudaWork: "torch.add(shard_a, shard_b) in RTX 5070 Ti VRAM",
      mpsWork: "torch.add(shard_a, shard_b) in Apple M1 Pro VRAM",
      stages: [
        "PyTorch dispatches aten::add.Tensor (or aten::add.out with strided/contiguous out_view) on PrivateUse1.",
        "densor_boxed_fallback converts Tensor args via torch::jit::toPyObject and invokes Python runtime.",
        "densor/runtime/ checks _resolve_shard_views(x, y): matching [0:M/2] and [M/2:M] shards; queues BINARY('add') without waiting for TCP RTT.",
        "_writer_loop coalesces consecutive elementwise RPCs (up to 64/frame) into one TCP BATCH frame.",
        "Each GPU runs native add on its local shard (promoting from Tier-1 RAM or Tier-2 NVMe mmap if evicted) and stores output in VRAM."
      ]
    },
    load: {
      label: "AutoModelForCausalLM.from_pretrained(..., device_map='densor:0')",
      kind: "Direct Parallel Safetensors (Header-Only) + HuggingFace/accelerate Hook",
      verdictCls: "good",
      wireBytes: "~metadata only: LOAD_SHARDS tensor dim-0 slices (0 B controller payload)",
      cudaWork: "mmap worker-local safetensors slice -> Tier-0 VRAM / Tier-1 RAM / Tier-2 NVMe",
      mpsWork: "mmap worker-local safetensors slice -> Tier-0 VRAM / Tier-1 RAM / Tier-2 NVMe",
      stages: [
        "densor.enable_hf() idempotently patches transformers/accelerate/peft for uniform densor:0, heterogeneous device_map (densor:worker:*, cpu, disk; each layer runs on the worker that holds its weights), FP8/BNB/GPTQ/AWQ quantization, PEFT/LoRA, and safe streamed legacy .bin loading; non-densor calls pass through untouched.",
        "Controller reads config + only each .safetensors JSON header/metadata (or subfolder/variant/index; no full-file mmap), plans dim-0 row slices, and instantiates a meta-device skeleton.",
        "Bounded LOAD_SHARDS RPCs (metadata only, no tensor payloads) are dispatched in parallel per worker.",
        "Each worker reads only its assigned dim-0 rows via safetensors.safe_open (or coalesced parallel HTTP Range requests for HTTP/S3/HF URLs) directly into Tier-0/Tier-1/Tier-2; local-only files missing on remote workers fan out via donor/seed P2P scatter.",
        "Optional densor.prefetch() / PREFETCH RPC reads Tier-2 shards ahead into Tier-1 pinned RAM; unmodified Qwen2.5-0.5B loads in 1.097 s with +1.1 MiB controller RSS, 0 fallbacks, and exact token parity."
      ]
    },
    batch: {
      label: "500-op chain (async pipelining + TCP BATCH)",
      kind: "Async Pipelined (29.6x-33.5x Faster)",
      verdictCls: "good",
      wireBytes: "12x-32x fewer TCP frames (479.6 ms vs 14,220.7 ms sync); native densor._net framing + opt-in LZ4/BF16/FP8",
      cudaWork: "Executes BATCH sub-commands sequentially under RLock",
      mpsWork: "Executes BATCH sub-commands sequentially under RLock",
      stages: [
        "Python issues 500 elementwise + linear ops on densor:0; O(1) static shapes keep shaperules async fast-path green.",
        "C++ allocates metadata handles and returns immediately; no per-op TCP wait occurs on the controller thread.",
        "WorkerClient._writer_loop lingers up to 200 us (cancelled immediately on flush) and packs <= 64 ops per BATCH frame.",
        "Wire frames drop >= 10x across Tailscale/SSH while HEARTBEAT frames use a separate control connection; native densor._net I/O releases the GIL and optional PING-negotiated LZ4/BF16/FP8 codecs shrink large payloads 2x-4x.",
        "Workers run every BATCH under RLock with stop-on-error failed_index attribution; ClusterClient.flush() drains in parallel on barrier."
      ]
    },
    sdpa: {
      label: "F.scaled_dot_product_attention(q, k, v) (strict mode)",
      kind: "Native LLM Core Op (Zero Fallback)",
      verdictCls: "good",
      wireBytes: "~260 B (RPC headers only, 0 B Q/K/V transfer)",
      cudaWork: "Native CUDA Flash/math SDPA forward + backward shard-local",
      mpsWork: "Native Apple MPS SDPA forward + backward shard-local",
      stages: [
        "Controller calls F.scaled_dot_product_attention inside with densor.strict('error'):.",
        "densor/llm_ops.py intercepts CompositeImplicitAutograd SDPA on AutogradPrivateUse1 before PyTorch decomposes it.",
        "_resolve_shard_views keeps Q/K/V batch/head slices shard-local with 0 B cross-node data movement.",
        "Controller pipelines SDPA_FWD (and analytical SDPA_BWD on backward) cleanly without hitting _cpu_fallback.",
        "Both GPUs run native attention in parallel and pass densor.strict('error') + densor.profile() with 0 fallback ops."
      ]
    },
    mm: {
      label: "out = x @ w  ([128, 64] @ [64, 32])",
      kind: "Native Distributed Matmul",
      verdictCls: "good",
      wireBytes: "0 B controller tensor payload with P2P mesh (8.2 KiB fallback)",
      cudaWork: "torch.mm(x[0:64], w) via cuBLAS on RTX 5070 Ti",
      mpsWork: "torch.mm(x[64:128], w) via Metal MPS on Apple M1 Pro",
      stages: [
        "PyTorch calls aten::mm (or aten::mm.out with pre-allocated empty output).",
        "densor_boxed_fallback hands args to runtime._handle_mm; _resolve_out_views aligns output shards/views.",
        "densor/runtime/ dispatches MM asynchronously (or zero-payload co-located addmm inside BATCH when bias/weight shards match).",
        "RHS w replicates worker-to-worker via P2P ALL_GATHER temp shards (or co-located zero-payload addmm); output rows [0:64] and [64:128] never leave GPU VRAM and controller payloads stay 0 B.",
        "RTX 5070 Ti computes top half; Apple M1 Pro computes bottom half in parallel."
      ]
    },
    backward: {
      label: "loss = lin(a).relu().sum(); loss.backward()",
      kind: "Autograd + Native Backward",
      verdictCls: "good",
      wireBytes: "0 B controller tensor payload for MM_PARTIAL reduce-scatter with P2P mesh",
      cudaWork: "addmm + relu + partial sum + threshold_backward + MM_PARTIAL",
      mpsWork: "addmm + relu + partial sum + threshold_backward + MM_PARTIAL",
      stages: [
        "PyTorch AutogradPrivateUse1 records forward graph above PrivateUse1; backward() triggers reverse ATen ops.",
        "DensorHooksInterface + DensorGeneratorImpl satisfy PyTorch's C++ autograd engine checks.",
        "threshold_backward and MM_PARTIAL (A^T @ B) run natively on workers; partial grads reduce via P2P REDUCE_SCATTER without crossing controller memory.",
        "Backward ops pipeline via async TCP BATCH; freed intermediates enter C++ g_freed_ids immediately on refcount 0.",
        "All gradients match CPU reference (torch.allclose atol=1e-3); loss.item() acts as sync barrier and surfaces any error."
      ]
    },
    nonzero: {
      label: "idx = torch.nonzero(x > 0) (shaperules barrier)",
      kind: "Data-Dependent Sync Barrier",
      verdictCls: "np",
      wireBytes: "Parallel flush + gather output-shape metadata",
      cudaWork: "Drains pending async BATCH queue before reading data",
      mpsWork: "Drains pending async BATCH queue before reading data",
      stages: [
        "Controller dispatches torch.nonzero(x > 0) after earlier async ops on x.",
        "densor/sync_barriers.py queries shaperules.library('torch') + fast-path cache and flags nonzero as data-dependent shape.",
        "ClusterClient.flush() drains all in-flight async BATCH queues in parallel and raises any deferred WorkerError.",
        "runtime._cpu_fallback evaluates exact output shape deterministically once all prior worker writes have committed.",
        "Result index tensor is scattered/allocated on densor:0 and subsequent async pipelining resumes transparently."
      ]
    },
    svd: {
      label: "U, S, Vh = torch.linalg.svd(small_mat)",
      kind: "Universal CPU Fallback (~1,900 Ops)",
      verdictCls: "np",
      wireBytes: "2x tensor size (flush -> gather CPU -> scatter)",
      cudaWork: "Flush + GET shard -> waits -> PUT result shard",
      mpsWork: "Flush + GET shard -> waits -> PUT result shard",
      stages: [
        "PyTorch dispatches aten::_linalg_svd (no custom distributed kernel written; blocked if densor.strict('error') is active).",
        "densor_boxed_fallback forwards op_name + overload + args to runtime.on_fallback.",
        "runtime._cpu_fallback flushes active async queues, inspects op._schema.arguments, and gathers shards.",
        "CPU executes vanilla PyTorch torch.ops.aten._linalg_svd and wraps output tensors via make_empty_unmaterialized.",
        "Result shards (U, S, Vh) scatter back to RTX 5070 Ti and Apple M1 Pro VRAM via async PUT."
      ]
    },
    del: {
      label: "del x; gc.collect()",
      kind: "GIL-Free Deleter + Session-Lease GC",
      verdictCls: "hot",
      wireBytes: "~96 B (coalesced FREE)",
      cudaWork: "del shards[sid]; torch.cuda.empty_cache() when idle",
      mpsWork: "del shards[sid]; torch.mps.empty_cache() when idle",
      stages: [
        "Python drops the last reference to tensor x; c10::StorageImpl refcount hits 0.",
        "C++ densor_deleter(void* ctx) runs WITHOUT acquiring the GIL and pushes storage_id to g_freed_ids.",
        "50 ms background sweeper (alongside 3s HEARTBEAT session leases) drains _C.drain_freed_storage_ids().",
        "FREE(shard_ids) coalesces directly into the worker TCP stream alongside pending BATCH frames.",
        "Both workers delete Tier-0/Tier-1/Tier-2 shards, unlink NVMe mmap cache files, and reclaim VRAM; SIGKILLed controllers are auto-reaped after lease TTL."
      ]
    }
  };

  let opKey = "randn";
  let host = "mac";
  let stageIdx = 4;

  const ctrl = el("div", "w-controls");
  ctrl.appendChild(el("span", "w-label", "Operation"));
  const sel = el("select", "w-select");
  Object.entries(OPS).forEach(([k, v]) => {
    const opt = el("option", "", v.label);
    opt.value = k;
    sel.appendChild(opt);
  });
  ctrl.appendChild(sel);

  ctrl.appendChild(el("span", "w-label", "Controller"));
  const hostSeg = el("div", "w-seg");
  const btnMac = el("button", "on", "macOS (torch 2.8)");
  const btnLin = el("button", "", "Ubuntu (torch 2.9+cu128)");
  hostSeg.append(btnMac, btnLin);
  ctrl.appendChild(hostSeg);
  root.appendChild(ctrl);

  const grid = el("div", "pipe-grid");
  const n0 = el("div", "pipe-node");
  const n1 = el("div", "pipe-node");
  const n2 = el("div", "pipe-node");
  const wire = el("div", "pipe-wire");
  const workers = el("div", "pipe-workers");
  const w0 = el("div", "pipe-node cuda");
  const w1 = el("div", "pipe-node mps");
  workers.append(w0, w1);
  grid.append(n0, n1, n2, wire, workers);
  root.appendChild(grid);

  const detail = el("div", "pipe-detail");
  const readout = el("div", "w-readout");
  const verdict = el("p", "w-verdict");
  const nav = el("div", "w-controls bottom");
  const prevBtn = el("button", "w-btn", "← Prev stage");
  const nextBtn = el("button", "w-btn primary", "Next stage →");
  const stageLbl = el("span", "w-note");
  nav.append(prevBtn, nextBtn, el("div", "w-spacer"), stageLbl);

  root.append(detail, readout, verdict, nav);

  function fillNode(node, step, title, sub, idx) {
    node.innerHTML = "";
    node.append(el("div", "pipe-step", step), el("div", "pipe-title", title), el("div", "pipe-sub", sub));
    node.classList.toggle("active", stageIdx === idx);
  }

  function render() {
    const op = OPS[opKey];
    const hostTitle = host === "mac" ? "Controller · macOS arm64" : "Controller · Ubuntu x86_64";
    const hostSub = host === "mac" ? "PyTorch 2.8.0 (Python script)" : "PyTorch 2.9.1+cu128 (Python script)";
    fillNode(n0, "Stage 1", hostTitle, hostSub, 0);
    fillNode(n1, "Stage 2", "C++ PrivateUse1 (_C)", "DensorAllocator + densor_boxed_fallback", 1);
    fillNode(n2, "Stage 3", "Python Runtime & Async Queue", "ShardRegistry + BATCH coalescer + shaperules", 2);

    wire.textContent = `Stage 4 · Native Wire (densor._net !QQ + JSON + BATCH + WirePayload, optional LZ4/BF16/FP8) — ${op.wireBytes}`;
    wire.classList.toggle("active", stageIdx === 3);

    fillNode(w0, "Stage 5a · Worker 0 (:7701)", "Ubuntu RTX 5070 Ti (CUDA 13.2)", op.cudaWork, 4);
    fillNode(w1, "Stage 5b · Worker 1 (:7702)", "macOS Apple M1 Pro (MPS)", op.mpsWork, 4);

    detail.innerHTML = "";
    detail.appendChild(el("strong", "", `Stage ${stageIdx + 1} of 5: `));
    detail.appendChild(document.createTextNode(op.stages[stageIdx]));

    readout.innerHTML = "";
    const stats = [
      ["Dispatch path", op.kind, op.verdictCls],
      ["Network payload", op.wireBytes.split("(")[0].trim(), "hot"],
      ["Controller VRAM", "0 B (meta handle)", ""]
    ];
    stats.forEach(([lbl, val, cls]) => {
      const s = el("div", `w-stat ${cls}`);
      s.append(el("span", "w-stat-v", val), el("span", "w-stat-l", lbl));
      readout.appendChild(s);
    });

    verdict.className = `w-verdict ${op.verdictCls}`;
    verdict.textContent = `${op.kind}: ${op.label}`;
    stageLbl.textContent = `Stage ${stageIdx + 1} / 5 (click any block to jump)`;
    prevBtn.disabled = stageIdx === 0;
    nextBtn.disabled = stageIdx === 4;
  }

  sel.addEventListener("change", () => { opKey = sel.value; render(); });
  btnMac.addEventListener("click", () => { host = "mac"; btnMac.classList.add("on"); btnLin.classList.remove("on"); render(); });
  btnLin.addEventListener("click", () => { host = "lin"; btnLin.classList.add("on"); btnMac.classList.remove("on"); render(); });
  [n0, n1, n2].forEach((n, idx) => n.addEventListener("click", () => { stageIdx = idx; render(); }));
  wire.addEventListener("click", () => { stageIdx = 3; render(); });
  [w0, w1].forEach((n) => n.addEventListener("click", () => { stageIdx = 4; render(); }));
  prevBtn.addEventListener("click", () => { if (stageIdx > 0) { stageIdx--; render(); } });
  nextBtn.addEventListener("click", () => { if (stageIdx < 4) { stageIdx++; render(); } });

  render();
}

/* ==========================================================================
 * 2. vram-pool: interactive dim-0 shard & VRAM pool calculator
 * ========================================================================== */
function mountVramPool(root) {
  root.classList.add("w");

  const CUDA_TOTAL = 16303;
  const CUDA_BASE = 1504;
  const MPS_TOTAL = 25559;
  const MPS_BASE = 1;

  const SHAPES = [
    [4096, 4096],
    [16384, 16384],
    [32768, 32768],
    [49152, 32768],
    [65536, 32768]
  ];
  const DTYPES = {
    float32: 4,
    float16: 2,
    bfloat16: 2,
    float64: 8
  };

  let shapeIdx = 1;
  let dtype = "float32";
  let splitMode = "even"; // "even" (50/50) | "prop" (39/61)
  let tier2Enabled = false;

  const ctrl = el("div", "w-controls");
  ctrl.appendChild(el("span", "w-label", "Shape"));
  const shapeSel = el("select", "w-select");
  SHAPES.forEach((s, i) => {
    const opt = el("option", "", `[${s[0]}, ${s[1]}]`);
    opt.value = String(i);
    if (i === shapeIdx) opt.selected = true;
    shapeSel.appendChild(opt);
  });
  ctrl.appendChild(shapeSel);

  ctrl.appendChild(el("span", "w-label", "Dtype"));
  const dtSeg = el("div", "w-seg");
  const dtBtns = {};
  Object.keys(DTYPES).forEach((dt) => {
    const b = el("button", dt === dtype ? "on" : "", dt);
    b.addEventListener("click", () => {
      dtype = dt;
      Object.entries(dtBtns).forEach(([k, btn]) => btn.classList.toggle("on", k === dt));
      render();
    });
    dtBtns[dt] = b;
    dtSeg.appendChild(b);
  });
  ctrl.appendChild(dtSeg);

  ctrl.appendChild(el("span", "w-label", "Split"));
  const spSeg = el("div", "w-seg");
  const bEven = el("button", "on", "50 / 50 (Prototype)");
  const bProp = el("button", "", "39 / 61 (VRAM-Proportional)");
  spSeg.append(bEven, bProp);
  ctrl.appendChild(spSeg);

  ctrl.appendChild(el("span", "w-label", "Tier-2 NVMe"));
  const nvSeg = el("div", "w-seg");
  const bNvOff = el("button", "on", "Off");
  const bNvOn = el("button", "", "--nvme-cache-dir");
  nvSeg.append(bNvOff, bNvOn);
  ctrl.appendChild(nvSeg);
  root.appendChild(ctrl);

  const splitBar = el("div", "split-bar");
  const vramRows = el("div", "vram-rows");
  const readout = el("div", "w-readout");
  const verdict = el("p", "w-verdict");
  root.append(splitBar, vramRows, readout, verdict);

  function addVramRow(title, baseMib, shardMib, totalMib, cls) {
    const used = baseMib + shardMib;
    const oom = used > totalMib;
    const row = el("div", "vram-row");
    const head = el("div", "vram-head");
    head.append(
      el("span", "", title),
      el("span", "mono", `${used.toFixed(0)} / ${totalMib} MiB (+${shardMib.toFixed(0)} MiB)${oom ? " — OOM!" : ""}`)
    );
    const track = el("div", "vram-track");
    const basePct = Math.min(100, (baseMib / totalMib) * 100);
    const addPct = Math.min(100 - basePct, (shardMib / totalMib) * 100);
    const bEl = el("div", "vram-fill-base");
    bEl.style.width = `${basePct.toFixed(2)}%`;
    const aEl = el("div", oom ? "vram-fill-oom" : cls);
    aEl.style.width = `${addPct.toFixed(2)}%`;
    track.append(bEl, aEl);
    row.append(head, track);
    vramRows.appendChild(row);
    return oom;
  }

  function render() {
    const [rows, cols] = SHAPES[shapeIdx];
    const elemB = DTYPES[dtype];
    const totalMib = (rows * cols * elemB) / (1024 * 1024);

    const cudaFrac = splitMode === "even" ? 0.5 : 0.39;
    const cudaRows = Math.floor(rows * cudaFrac);
    const mpsRows = rows - cudaRows;
    const cudaMib = (cudaRows * cols * elemB) / (1024 * 1024);
    const mpsMib = totalMib - cudaMib;

    splitBar.innerHTML = "";
    const seg0 = el("div", "split-seg cuda", `CUDA [0:${cudaRows}] · ${cudaMib.toFixed(0)} MiB`);
    seg0.style.width = `${(cudaFrac * 100).toFixed(1)}%`;
    const seg1 = el(
      "div",
      dtype === "float64" ? "split-seg cpu" : "split-seg mps",
      `${dtype === "float64" ? "Mac CPU (f64 guard)" : "MPS"} [${cudaRows}:${rows}] · ${mpsMib.toFixed(0)} MiB`
    );
    seg1.style.width = `${((1 - cudaFrac) * 100).toFixed(1)}%`;
    splitBar.append(seg0, seg1);

    vramRows.innerHTML = "";
    const oomCuda = addVramRow("Worker 0 · NVIDIA RTX 5070 Ti (CUDA 13.2)", CUDA_BASE, cudaMib, CUDA_TOTAL, "vram-fill-cuda");
    const oomMps = dtype === "float64"
      ? (addVramRow("Worker 1 · Mac M1 Pro (MPS f64 -> CPU fallback)", MPS_BASE, 0, MPS_TOTAL, "vram-fill-mps"), false)
      : addVramRow("Worker 1 · Apple M1 Pro (Metal MPS)", MPS_BASE, mpsMib, MPS_TOTAL, "vram-fill-mps");

    const singleCudaOom = (CUDA_BASE + totalMib) > CUDA_TOTAL;
    const densorSmiUsed = CUDA_BASE + cudaMib + (dtype === "float64" ? 0 : MPS_BASE + mpsMib);
    const cudaOver = Math.max(0, CUDA_BASE + cudaMib - CUDA_TOTAL);
    const mpsOver = dtype === "float64" ? 0 : Math.max(0, MPS_BASE + mpsMib - MPS_TOTAL);
    const tier2SpillMib = cudaOver + mpsOver;

    readout.innerHTML = "";
    [
      ["Tensor size", `${totalMib.toFixed(0)} MiB`, "hot"],
      ["densor-smi GPU 1", `${densorSmiUsed.toFixed(0)} / 41862 MiB`, (oomCuda || oomMps) && !tier2Enabled ? "bad" : "good"],
      ["Single RTX 5070 Ti", singleCudaOom ? (tier2Enabled ? "Tier-2 spill" : "WOULD OOM") : "Fits locally", singleCudaOom && !tier2Enabled ? "bad" : ""],
      ["Tier-2 NVMe spill", tier2Enabled ? `${tier2SpillMib.toFixed(0)} MiB mmap` : "disabled", tier2Enabled ? "good" : ""]
    ].forEach(([lbl, val, cls]) => {
      const s = el("div", `w-stat ${cls}`);
      s.append(el("span", "w-stat-v", val), el("span", "w-stat-l", lbl));
      readout.appendChild(s);
    });

    if ((oomCuda || oomMps) && !tier2Enabled) {
      verdict.className = "w-verdict bad";
      verdict.textContent = `OOM on ${oomCuda ? "RTX 5070 Ti" : "Mac MPS"} under ${splitMode === "even" ? "50/50 split" : "39/61 split"} — enable --nvme-cache-dir Tier-2 mmap spill, switch to 39/61, or use float16!`;
    } else if ((oomCuda || oomMps) && tier2Enabled) {
      verdict.className = "w-verdict good";
      verdict.textContent = `Tier-0/Tier-1 overflow (${tier2SpillMib.toFixed(0)} MiB) spills into shared Tier-2 NVMe mmap arenas (--nvme-cache-dir / --nvme-budget / --nvme-arena-bytes) with promotion on use and PREFETCH read-ahead.`;
    } else if (dtype === "float64") {
      verdict.className = "w-verdict np";
      verdict.textContent = `Heterogeneity guard active: Apple MPS lacks float64, so Worker 1 keeps [${cudaRows}:${rows}] on Mac CPU while RTX 5070 Ti runs CUDA.`;
    } else if (singleCudaOom) {
      verdict.className = "w-verdict good";
      verdict.textContent = `Exceeds single RTX 5070 Ti VRAM (${totalMib.toFixed(0)} MiB > 16,303 MiB), yet fits cleanly across the pooled densor:0 cluster!`;
    } else {
      verdict.className = "w-verdict good";
      verdict.textContent = `Fits cleanly: ${cudaMib.toFixed(0)} MiB in CUDA + ${mpsMib.toFixed(0)} MiB in Apple MPS.`;
    }
  }

  shapeSel.addEventListener("change", () => { shapeIdx = Number(shapeSel.value); render(); });
  bEven.addEventListener("click", () => { splitMode = "even"; bEven.classList.add("on"); bProp.classList.remove("on"); render(); });
  bProp.addEventListener("click", () => { splitMode = "prop"; bProp.classList.add("on"); bEven.classList.remove("on"); render(); });
  bNvOff.addEventListener("click", () => { tier2Enabled = false; bNvOff.classList.add("on"); bNvOn.classList.remove("on"); render(); });
  bNvOn.addEventListener("click", () => { tier2Enabled = true; bNvOn.classList.add("on"); bNvOff.classList.remove("on"); render(); });

  render();
}

/* ==========================================================================
 * 3. nvml-router: inspect how /usr/bin/nvidia-smi calls route through proxy
 * ========================================================================== */
function mountNvmlRouter(root) {
  root.classList.add("w");

  const CALLS = {
    count: {
      label: "nvmlDeviceGetCount_v2(&cnt)",
      target: "Cluster",
      route: "shim_overrides.c",
      badge: "shim",
      checks: [
        ["shim", "Calls real_nvmlDeviceGetCount_v2(&real_cnt) -> real_cnt = 1 (RTX 5070 Ti)."],
        ["ok", "Increments *deviceCount = real_cnt + 1 = 2 so nvidia-smi enumerates GPU 0 and GPU 1."]
      ],
      ret: "0 (NVML_SUCCESS)",
      effect: "nvidia-smi discovers 2 GPUs without modifying /usr/bin/nvidia-smi."
    },
    handle1: {
      label: "nvmlDeviceGetHandleByIndex_v2(1, &dev)",
      target: "GPU 1 (Densor)",
      route: "shim_overrides.c",
      badge: "shim",
      checks: [
        ["shim", "index == real_cnt (1) matches our synthetic virtual device slot."],
        ["ok", "Writes *device = DENSOR_FAKE_HANDLE (0xDEADBEEF0001) and skips real driver."]
      ],
      ret: "0 (NVML_SUCCESS)",
      effect: "Every subsequent GPU 1 query passes 0xDEADBEEF0001 in %rdi."
    },
    mem1: {
      label: "nvmlDeviceGetMemoryInfo_v2(0xDEADBEEF0001, &mem)",
      target: "GPU 1 (Densor)",
      route: "shim_overrides.c",
      badge: "shim",
      checks: [
        ["shim", "Matches DENSOR_FAKE_HANDLE; parses /tmp/densor_cluster_state.json updated by state_updater.py."],
        ["ok", "Populates 40-byte nvmlMemory_v2_t: total=43,896 MB, used=CUDA+MPS used, free=total-used."]
      ],
      ret: "0 (NVML_SUCCESS)",
      effect: "Renders '2607MiB / 41863MiB' live in GPU 1's Memory-Usage column."
    },
    export3: {
      label: "nvmlInternalGetExportTable() -> slot[3](0xDEADBEEF0001, &cnt)",
      target: "GPU 1 (Densor)",
      route: "fake_exp_q3 (export table wrapper)",
      badge: "shim",
      checks: [
        ["warn", "Real nvidia-smi pulls ~276 internal function pointers from nvmlInternalGetExportTable, bypassing PLT/dlsym."],
        ["shim", "Shim clones the table, redirects code pointers to trampolines.S, and binds slot[3] to fake_exp_q3."],
        ["ok", "fake_exp_q3 checks dev == 0xDEADBEEF0001, sets *cnt = 0, prevents SIGSEGV on cmpb $0x1,(%rdi)."]
      ],
      ret: "0 (NVML_SUCCESS)",
      effect: "GPU 1 passes process-detail queries cleanly with zero crash."
    },
    inforom: {
      label: "nvmlDeviceValidateInforom(0xDEADBEEF0001)",
      target: "GPU 1 (Densor)",
      route: "shim_overrides.c",
      badge: "shim",
      checks: [
        ["warn", "Without override, trampolines.S returned 3 (NOT_SUPPORTED) and nvidia-smi exited with code 3."],
        ["ok", "Override returns NVML_SUCCESS (0) for DENSOR_FAKE_HANDLE (alongside IsMigDeviceHandle & MaxMigDeviceCount)."]
      ],
      ret: "0 (NVML_SUCCESS)",
      effect: "/usr/bin/nvidia-smi exits cleanly with EXIT=0."
    },
    temp: {
      label: "nvmlDeviceGetTemperatureV(0xDEADBEEF0001, ...)",
      target: "GPU 1 (Densor)",
      route: "trampolines.S -> densor_tramp_unsup",
      badge: "warn",
      checks: [
        ["shim", "Non-overridden nvmlDevice* symbol checks cmpq $0xDEADBEEF0001, %rdi and %rsi."],
        ["ok", "Matches fake handle and returns NVML_ERROR_NOT_SUPPORTED (3) before touching real libnvidia-ml."]
      ],
      ret: "3 (NVML_ERROR_NOT_SUPPORTED)",
      effect: "nvidia-smi gracefully prints 'N/A' for Fan / Temp / Power."
    },
    gpu0: {
      label: "nvmlDeviceGetMemoryInfo_v2(real_gpu0, &mem)",
      target: "GPU 0 (RTX 5070 Ti)",
      route: "real_nvmlDeviceGetMemoryInfo_v2 (passthrough)",
      badge: "ok",
      checks: [
        ["ok", "Handle != 0xDEADBEEF0001 -> forwards straight to dlopen'd libnvidia-ml.so.595.112.07."],
        ["ok", "Reads authentic kernel driver telemetry for RTX 5070 Ti."]
      ],
      ret: "0 (NVML_SUCCESS)",
      effect: "GPU 0 reports live physical RTX 5070 Ti VRAM (e.g. 2094MiB / 16303MiB)."
    }
  };

  let curKey = "export3";

  const ctrl = el("div", "w-controls");
  ctrl.appendChild(el("span", "w-label", "NVML Call"));
  const sel = el("select", "w-select");
  Object.entries(CALLS).forEach(([k, v]) => {
    const opt = el("option", "", v.label);
    opt.value = k;
    if (k === curKey) opt.selected = true;
    sel.appendChild(opt);
  });
  ctrl.appendChild(sel);
  root.appendChild(ctrl);

  const readout = el("div", "w-readout");
  const list = el("ul", "chk-list");
  const verdict = el("p", "w-verdict");
  root.append(readout, list, verdict);

  function render() {
    const c = CALLS[curKey];
    readout.innerHTML = "";
    [
      ["Target", c.target, c.badge === "ok" ? "good" : "hot"],
      ["Handler", c.route, ""],
      ["Return value", c.ret, c.badge === "warn" ? "np" : "good"]
    ].forEach(([lbl, val, cls]) => {
      const s = el("div", `w-stat ${cls}`);
      s.append(el("span", "w-stat-v", val), el("span", "w-stat-l", lbl));
      readout.appendChild(s);
    });

    list.innerHTML = "";
    c.checks.forEach(([bCls, txt]) => {
      const li = el("li", "chk-item");
      const tag = bCls === "ok" ? "PASS" : bCls === "shim" ? "SHIM" : "TRAP";
      li.append(el("span", `chk-badge ${bCls}`, tag), el("span", "", txt));
      list.appendChild(li);
    });

    verdict.className = `w-verdict ${c.badge === "warn" ? "np" : "good"}`;
    verdict.textContent = `nvidia-smi effect: ${c.effect}`;
  }

  sel.addEventListener("change", () => { curKey = sel.value; render(); });
  render();
}

/* ==========================================================================
 * 4. proof-explorer: measured bidirectional proof telemetry
 * ========================================================================== */
function mountProofExplorer(root) {
  root.classList.add("w");

  const DATA = {
    mac: {
      title: "MacBookPro (macOS arm64, PyTorch 2.8.0)",
      phases: {
        before: {
          cudaAlloc: 0.0, cudaSmi: 1504, mpsAlloc: 0.0, mpsDriver: 0.4, mpsIoreg: 915.7, shards: "0 / 0",
          verdictCls: "", verdict: "Baseline before allocation: 0 tensor shards across both machines.",
          smi: `| 0 NVIDIA GeForce RTX 5070 Ti | 1504MiB / 16303MiB |  0% |\n| 1 Densor Unified (CUDA+MPS)  | 1504MiB / 41862MiB |  0% |`
        },
        during: {
          cudaAlloc: 512.0, cudaSmi: 2018, mpsAlloc: 512.0, mpsDriver: 512.4, mpsIoreg: 1453.2, shards: "1 / 1",
          verdictCls: "good", verdict: "Single torch.randn(16384, 16384, device='densor:0') -> +512.0 MiB CUDA & +512.0 MiB Apple MPS!",
          smi: `| 0 NVIDIA GeForce RTX 5070 Ti | 2018MiB / 16303MiB |  0% |\n| 1 Densor Unified (CUDA+MPS)  | 2531MiB / 41863MiB | 14% |`
        },
        after: {
          cudaAlloc: 9.1, cudaSmi: 1582, mpsAlloc: 0.0, mpsDriver: 0.7, mpsIoreg: 1021.5, shards: "0 / 0",
          verdictCls: "hot", verdict: "del x + C++ deleter GC freed both 512 MiB shards (CUDA retains 9.1 MiB cuBLAS workspace).",
          smi: `| 0 NVIDIA GeForce RTX 5070 Ti | 1582MiB / 16303MiB |  0% |\n| 1 Densor Unified (CUDA+MPS)  | 1583MiB / 41863MiB |  0% |`
        }
      }
    },
    ubuntu: {
      title: "sofeikov-mp (Ubuntu x86_64, PyTorch 2.9.1+cu128)",
      phases: {
        before: {
          cudaAlloc: 9.1, cudaSmi: 1582, mpsAlloc: 0.0, mpsDriver: 0.7, mpsIoreg: 918.4, shards: "0 / 0",
          verdictCls: "", verdict: "Baseline before Ubuntu-initiated allocation: 0 active shards on either GPU.",
          smi: `| 0 NVIDIA GeForce RTX 5070 Ti | 1582MiB / 16303MiB |  0% |\n| 1 Densor Unified (CUDA+MPS)  | 1583MiB / 41863MiB |  0% |`
        },
        during: {
          cudaAlloc: 521.1, cudaSmi: 2094, mpsAlloc: 512.0, mpsDriver: 512.7, mpsIoreg: 1497.5, shards: "1 / 1",
          verdictCls: "good", verdict: "Initiated on Ubuntu -> +512.0 MiB RTX 5070 Ti AND +512.0 MiB Mac M1 Pro MPS over SSH -R!",
          smi: `| 0 NVIDIA GeForce RTX 5070 Ti | 2094MiB / 16303MiB |  0% |\n| 1 Densor Unified (CUDA+MPS)  | 2607MiB / 41863MiB | 57% |`
        },
        after: {
          cudaAlloc: 9.1, cudaSmi: 1582, mpsAlloc: 0.0, mpsDriver: 0.7, mpsIoreg: 944.6, shards: "0 / 0",
          verdictCls: "hot", verdict: "Cleanup complete: 0 shards on CUDA and MPS; Mac driver VRAM returns to 0.7 MiB.",
          smi: `| 0 NVIDIA GeForce RTX 5070 Ti | 1582MiB / 16303MiB |  0% |\n| 1 Densor Unified (CUDA+MPS)  | 1583MiB / 41863MiB |  0% |`
        }
      }
    }
  };

  let host = "ubuntu";
  let phase = "during";

  const ctrl = el("div", "w-controls");
  ctrl.appendChild(el("span", "w-label", "Controller"));
  const hSeg = el("div", "w-seg");
  const bMac = el("button", "", "Mac (PyTorch 2.8)");
  const bUbu = el("button", "on", "Ubuntu (PyTorch 2.9+cu128)");
  hSeg.append(bMac, bUbu);
  ctrl.appendChild(hSeg);

  ctrl.appendChild(el("span", "w-label", "Phase"));
  const pSeg = el("div", "w-seg");
  const pBtns = {};
  [["before", "1. Before"], ["during", "2. During (1 GiB)"], ["after", "3. After del x"]].forEach(([k, lbl]) => {
    const b = el("button", k === phase ? "on" : "", lbl);
    b.addEventListener("click", () => {
      phase = k;
      Object.entries(pBtns).forEach(([pk, pb]) => pb.classList.toggle("on", pk === k));
      render();
    });
    pBtns[k] = b;
    pSeg.appendChild(b);
  });
  ctrl.appendChild(pSeg);
  root.appendChild(ctrl);

  const bars = el("div", "vram-rows");
  const readout = el("div", "w-readout");
  const smiPre = el("div", "smi-box");
  const verdict = el("p", "w-verdict");
  root.append(bars, readout, smiPre, verdict);

  function addMeasuredBar(name, baseVal, curVal, totalVal, cls) {
    const delta = Math.max(0, curVal - baseVal);
    const row = el("div", "vram-row");
    const head = el("div", "vram-head");
    head.append(el("span", "", name), el("span", "mono", `${curVal.toFixed(1)} / ${totalVal} MiB`));
    const track = el("div", "vram-track");
    const b = el("div", "vram-fill-base");
    b.style.width = `${((baseVal / totalVal) * 100).toFixed(2)}%`;
    const d = el("div", cls);
    d.style.width = `${((delta / totalVal) * 100).toFixed(2)}%`;
    track.append(b, d);
    row.append(head, track);
    bars.appendChild(row);
  }

  function render() {
    const d = DATA[host];
    const base = d.phases.before;
    const p = d.phases[phase];

    bars.innerHTML = "";
    addMeasuredBar("Ubuntu RTX 5070 Ti (nvidia-smi used)", base.cudaSmi, p.cudaSmi, 16303, "vram-fill-cuda");
    addMeasuredBar("Mac M1 Pro MPS (driver_allocated_memory)", base.mpsDriver, p.mpsDriver, 25559, "vram-fill-mps");

    readout.innerHTML = "";
    [
      ["CUDA torch_alloc", `${p.cudaAlloc.toFixed(1)} MiB`, phase === "during" ? "good" : ""],
      ["MPS torch_alloc", `${p.mpsAlloc.toFixed(1)} MiB`, phase === "during" ? "np" : ""],
      ["Mac ioreg sys", `${p.mpsIoreg.toFixed(1)} MiB`, ""],
      ["Shards (CUDA / MPS)", p.shards, phase === "during" ? "hot" : ""]
    ].forEach(([lbl, val, cls]) => {
      const s = el("div", `w-stat ${cls}`);
      s.append(el("span", "w-stat-v", val), el("span", "w-stat-l", lbl));
      readout.appendChild(s);
    });

    smiPre.textContent = `Controller: ${d.title}\n$ ~/densor/nvml_shim/densor-smi\n${p.smi}\n\nTier-2 NVMe proof: 2x(64MiB VRAM+64MiB RAM) allocated 512MiB tensor in Tier-2 mmap (268,435,456 B/worker); Qwen2.5-0.5B via unmodified AutoModel device_map="densor:0" +1.1 MiB RSS, 1.097 s, 0 fallbacks; Qwen2.5-32B (61 GiB > any single machine's memory) 46.66 GiB Tier-2 NVMe spill, 86.1 s load, +6.4 MiB RSS, 0 fallbacks, 0 leaks.`;
    verdict.className = `w-verdict ${p.verdictCls}`;
    verdict.textContent = p.verdict;
  }

  bMac.addEventListener("click", () => { host = "mac"; bMac.classList.add("on"); bUbu.classList.remove("on"); render(); });
  bUbu.addEventListener("click", () => { host = "ubuntu"; bUbu.classList.add("on"); bMac.classList.remove("on"); render(); });

  render();
}

const REGISTRY = {
  "dispatch-tracer": mountDispatchTracer,
  "vram-pool": mountVramPool,
  "nvml-router": mountNvmlRouter,
  "proof-explorer": mountProofExplorer
};

export function mountAllWidgets() {
  document.querySelectorAll("[data-widget]").forEach((node) => {
    const name = node.getAttribute("data-widget");
    const fn = REGISTRY[name];
    if (fn) fn(node);
  });
}
