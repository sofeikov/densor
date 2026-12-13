(function () {
  "use strict";

  var state = {
    pollMs: 1500,
    eventSource: null,
    shardTier: "all",
    shardQuery: "",
    expandedStorageIds: {},
    opPath: "all",
    opQuery: "",
    pauseOps: false,
    lastClusterData: null,
    lastShardsData: null,
    lastOpsData: null,
    selectedWorker: null,
    enableProbe: true,
    inFlight: false
  };

  function escHtml(val) {
    return String(val === undefined || val === null ? "" : val)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function fmtBytes(bytes) {
    var b = Number(bytes || 0);
    if (!isFinite(b) || b <= 0) return "0 B";
    var units = ["B", "KiB", "MiB", "GiB", "TiB"];
    var idx = Math.min(units.length - 1, Math.floor(Math.log(b) / Math.log(1024)));
    var val = b / Math.pow(1024, idx);
    return (idx <= 1 ? Math.round(val) : val.toFixed(val >= 100 ? 0 : 1)) + " " + units[idx];
  }

  function setToast(msg, kind) {
    var el = document.getElementById("action-toast");
    el.textContent = msg;
    el.className = "toast" + (kind ? " " + kind : "");
  }

  function setLiveStatus(kind, label) {
    var dot = document.getElementById("live-dot");
    var txt = document.getElementById("live-text");
    dot.className = "pulse" + (kind === "paused" ? " paused" : kind === "error" ? " error" : "");
    txt.textContent = label;
  }

  function applyProbeAvailability(enabled) {
    state.enableProbe = Boolean(enabled);
    var btns = document.querySelectorAll("[data-probe]");
    for (var i = 0; i < btns.length; i++) {
      btns[i].style.display = state.enableProbe ? "" : "none";
    }
  }

  function renderCluster(data) {
    var unified = data.unified || {};
    var workers = data.workers || [];
    var t0Used = Number(unified.tier0_used_bytes || 0);
    var t0Total = Number(unified.tier0_total_bytes || 0);
    var t1Used = Number(unified.tier1_used_bytes || 0);
    var t1Total = Number(unified.tier1_total_bytes || 0);
    var poolUsed = Number(unified.pool_used_bytes || (t0Used + t1Used));
    var poolTotal = Number(unified.pool_total_bytes || (t0Total + t1Total));
    var pct = poolTotal > 0 ? ((poolUsed * 100) / poolTotal).toFixed(1) : "0.0";

    document.getElementById("kpi-pool").textContent = fmtBytes(poolUsed) + " / " + fmtBytes(poolTotal);
    document.getElementById("kpi-pool-sub").textContent =
      pct + "% pool · T0 " + fmtBytes(t0Used) + " · T1 " + fmtBytes(t1Used);

    var active = Number(unified.active_nodes || 0);
    var configured = Number(unified.configured_nodes || workers.length);
    var avgRtt = unified.avg_rtt_ms !== undefined && unified.avg_rtt_ms !== null
      ? unified.avg_rtt_ms + " ms"
      : "--";
    document.getElementById("kpi-nodes").textContent = active + " / " + configured + " online";
    document.getElementById("kpi-nodes-sub").textContent = "Avg worker RTT: " + avgRtt;

    var evictions = Number(unified.evictions || 0);
    var numShards = Number(unified.num_shards || 0);
    document.getElementById("kpi-shards").textContent = numShards + " shards";
    document.getElementById("kpi-shards-sub").textContent =
      "PyTorch alloc: " + fmtBytes(unified.torch_allocated_bytes || 0) + " · evictions: " + evictions;

    state.lastClusterData = data;
    document.getElementById("cluster-mode-meta").textContent =
      "mode=" + (data.mode || "cluster") + " · updated " + new Date((data.timestamp || Date.now() / 1000) * 1000).toLocaleTimeString();

    var topoCanvas = document.getElementById("topo-canvas");
    if (globalThis.DensorTopology && topoCanvas) {
      globalThis.DensorTopology.render(topoCanvas, data.topology, {
        selectedWorkerName: state.selectedWorker,
        onSelectNode: function (nodeInfo) {
          if (nodeInfo.kind === "controller") {
            state.selectedWorker = null;
          } else {
            state.selectedWorker = (state.selectedWorker === nodeInfo.label) ? null : nodeInfo.label;
          }
          var searchInput = document.getElementById("shard-search");
          if (searchInput) {
            searchInput.value = state.selectedWorker || "";
          }
          state.shardQuery = state.selectedWorker || "";
          if (state.lastClusterData) renderCluster(state.lastClusterData);
          if (state.lastShardsData) renderShards(state.lastShardsData);
        }
      });
    }

    if (!workers.length) {
      document.getElementById("workers-grid").innerHTML = '<div class="empty-state">No workers configured.</div>';
      return;
    }

    var cards = "";
    for (var j = 0; j < workers.length; j++) {
      var wk = workers[j];
      var isOffline = wk.status === "offline";
      var backend = String(wk.backend || "cpu").toLowerCase();
      var wkT0Used = Number(wk.tier0_used_bytes || 0);
      var wkT0Tot = Number(wk.tier0_total_bytes || 0);
      var wkT1Used = Number(wk.tier1_used_bytes || 0);
      var wkT1Tot = Number(wk.tier1_total_bytes || 0);
      var denom = Math.max(1, wkT0Tot + wkT1Tot);
      var pctT0 = Math.min(100, (wkT0Used * 100) / denom).toFixed(2);
      var pctT1 = Math.min(100 - Number(pctT0), (wkT1Used * 100) / denom).toFixed(2);
      var rttText = (wk.rtt_ms !== undefined && wk.rtt_ms !== null) ? (wk.rtt_ms + " ms") : "--";
      var bwText = (wk.bandwidth_mb_s !== undefined && wk.bandwidth_mb_s !== null) ? (wk.bandwidth_mb_s + " MB/s") : "--";
      var hostRam = Number(wk.host_ram_total_bytes || 0) > 0
        ? fmtBytes(wk.host_ram_used_bytes || 0) + " / " + fmtBytes(wk.host_ram_total_bytes)
        : "--";
      var driverText = backend === "mps" && Number(wk.ioreg_in_use_bytes || 0) > 0
        ? "io:" + fmtBytes(wk.ioreg_in_use_bytes)
        : fmtBytes(wk.driver_vram_bytes || 0);

      cards += '<article class="worker-card' + (isOffline ? " offline" : "") + '">';
      cards += '  <div class="worker-top">';
      cards += '    <div>';
      cards += '      <div class="worker-name">' + escHtml(wk.name) +
        ' <span class="badge ' + escHtml(isOffline ? "offline" : backend) + '">' + escHtml(backend.toUpperCase()) + "</span>" +
        (Number(wk.evictions || 0) > 0 ? ' <span class="badge warn">ev:' + escHtml(wk.evictions) + "</span>" : "") +
        "</div>";
      cards += '      <div class="worker-dev">' + escHtml(wk.device_name || "Unknown") + " · " + escHtml(wk.endpoint || "") +
        (wk.pid ? " · PID " + escHtml(wk.pid) : "") + "</div>";
      cards += "    </div>";
      cards += '    <div style="text-align:right;font-family:var(--mono);font-size:12px;">';
      cards += "      <div>RTT: <strong>" + escHtml(rttText) + "</strong></div>";
      cards += '      <div style="color:var(--muted);">BW: ' + escHtml(bwText) + "</div>";
      cards += "    </div>";
      cards += "  </div>";

      if (isOffline) {
        cards += '  <div class="mono" style="color:var(--bad);font-size:12px;">Offline: ' + escHtml(wk.error || "unreachable") + "</div>";
      } else {
        cards += '  <div class="mem-block">';
        cards += '    <div class="mem-labels">';
        cards += "      <span>Tier-0 VRAM: <strong>" + escHtml(fmtBytes(wkT0Used)) + "</strong> / " + escHtml(fmtBytes(wkT0Tot)) + "</span>";
        cards += "      <span>Util: <strong>" + escHtml(wk.util_gpu || 0) + "%</strong></span>";
        cards += "    </div>";
        cards += '    <div class="stacked-bar" title="Tier-0 VRAM + Tier-1 Pinned RAM">';
        cards += '      <div class="seg-t0 ' + escHtml(backend) + '" style="width:' + pctT0 + '%"></div>';
        cards += '      <div class="seg-t1" style="width:' + pctT1 + '%"></div>';
        cards += "    </div>";
        cards += '    <div class="mem-legend">';
        cards += '      <span><span class="swatch" style="background:' + (backend === "cuda" ? "var(--good)" : backend === "mps" ? "var(--np)" : "var(--hot)") + '"></span>Tier-0 VRAM (' + escHtml(fmtBytes(wkT0Used)) + ")</span>";
        cards += '      <span><span class="swatch" style="background:#8b5cf6"></span>Tier-1 Pinned RAM (' + escHtml(fmtBytes(wkT1Used)) + (wkT1Tot > 0 ? " / " + escHtml(fmtBytes(wkT1Tot)) : "") + ")</span>";
        cards += "    </div>";
        cards += "  </div>";
        cards += '  <div class="stats-mini">';
        cards += "    <div><span>Torch Alloc</span>" + escHtml(fmtBytes(wk.torch_allocated_bytes || 0)) + "</div>";
        cards += "    <div><span>Shards (" + escHtml(wk.num_shards || 0) + ")</span>" + escHtml(fmtBytes(wk.shard_bytes || 0)) + "</div>";
        cards += "    <div><span>Driver / IO</span>" + escHtml(driverText) + "</div>";
        cards += "    <div><span>Host RAM</span>" + escHtml(hostRam) + "</div>";
        cards += "    <div><span>Evictions</span>" + escHtml(wk.evictions || 0) + "</div>";
        cards += "    <div><span>Source</span>" + escHtml(wk.telemetry_source || backend) + "</div>";
        cards += "  </div>";
      }
      cards += "</article>";
    }
    document.getElementById("workers-grid").innerHTML = cards;
  }

  function renderShards(data) {
    state.lastShardsData = data;
    var rows = data.shards || [];
    var q = state.shardQuery.trim().toLowerCase();
    var filtered = rows.filter(function (row) {
      if (state.shardTier !== "all" && String(row.tier || "tier0") !== state.shardTier) {
        return false;
      }
      if (!q) return true;
      var blob = [
        row.storage_id,
        row.dtype,
        row.placement,
        row.tier,
        row.session_id,
        JSON.stringify(row.shape || []),
        JSON.stringify(row.shards || [])
      ].join(" ").toLowerCase();
      return blob.indexOf(q) !== -1;
    });

    var tierSum = data.tier_summary || {};
    document.getElementById("shards-meta").textContent =
      filtered.length + " / " + rows.length + " tensors · T0 " +
      fmtBytes(tierSum.tier0_bytes || 0) + " (" + (tierSum.tier0_shards || 0) + " sh) · T1 " +
      fmtBytes(tierSum.tier1_bytes || 0) + " (" + (tierSum.tier1_shards || 0) + " sh)";

    var tbody = document.getElementById("shards-tbody");
    if (!filtered.length) {
      tbody.innerHTML = '<tr><td colspan="7" class="empty-state">No active StorageEntry shards match the current filter. Try allocating a tensor above or running a PyTorch workload on <code>densor:0</code>.</td></tr>';
      return;
    }

    var html = "";
    for (var i = 0; i < filtered.length; i++) {
      var r = filtered[i];
      var sid = String(r.storage_id);
      var isExpanded = Boolean(state.expandedStorageIds[sid]);
      var tier = String(r.tier || "tier0");
      var tierBadge = tier === "tier1"
        ? '<span class="badge warn">Tier-1 RAM</span>'
        : tier === "mixed"
          ? '<span class="badge hot">Mixed T0+T1</span>'
          : '<span class="badge cuda">Tier-0 VRAM</span>';

      var pills = "";
      var shardList = r.shards || [];
      for (var j = 0; j < shardList.length; j++) {
        var sh = shardList[j];
        var sliceStr = (sh.start !== null && sh.start !== undefined && sh.end !== null && sh.end !== undefined)
          ? "[" + sh.start + ":" + sh.end + "]"
          : "#" + sh.shard_id;
        var tTag = sh.tier === "tier1" ? "T1" : "T0";
        pills += '<span class="shard-pill">' +
          "<strong>" + escHtml(sh.worker_name || ("w" + sh.worker_idx)) + "</strong>" +
          "<span>" + escHtml(sliceStr) + "</span>" +
          '<span style="color:var(--muted)">#' + escHtml(sh.shard_id) + " · " + escHtml(tTag) + "</span>" +
          "</span>";
      }

      html += '<tr class="clickable" data-sid="' + escHtml(sid) + '">';
      html += '<td class="mono"><strong>#' + escHtml(sid) + "</strong></td>";
      html += '<td class="mono">[' + escHtml((r.shape || []).join(", ")) + "] · " + escHtml(r.dtype) + "</td>";
      html += '<td class="mono">' + escHtml(fmtBytes(r.nbytes || 0)) + "</td>";
      html += '<td class="mono">' + escHtml(r.placement || "Single") + "</td>";
      html += '<td><div class="shard-pills">' + pills + "</div></td>";
      html += "<td>" + tierBadge + "</td>";
      html += '<td class="mono" style="font-size:12px;">' + escHtml(r.session_id || "--") +
        (r.owner_pid ? "<br><span style='color:var(--muted)'>PID " + escHtml(r.owner_pid) + "</span>" : "") + "</td>";
      html += "</tr>";

      if (isExpanded) {
        html += '<tr class="detail-row"><td colspan="7"><pre>' + escHtml(JSON.stringify(r, null, 2)) + "</pre></td></tr>";
      }
    }
    tbody.innerHTML = html;
  }

  function renderOps(data) {
    state.lastOpsData = data;
    var stats = data.stats || {};
    var total = Number(stats.total || 0);
    var nativeCnt = Number(stats.native || 0);
    var fallbackCnt = Number(stats.cpu_fallback || 0);
    var nativePct = Number(stats.native_pct || 0);
    var fallbackPct = Number(stats.fallback_pct || 0);

    document.getElementById("kpi-ops").textContent = nativePct.toFixed(1) + "% native";
    document.getElementById("kpi-ops-sub").textContent =
      nativeCnt + " GPU · " + fallbackCnt + " fallback · p50 " + (stats.p50_latency_ms || 0) + "ms";

    document.getElementById("ratio-native").style.width = (total > 0 ? nativePct : 100) + "%";
    document.getElementById("ratio-fallback").style.width = (total > 0 ? fallbackPct : 0) + "%";

    var ops = data.ops || [];
    var q = state.opQuery.trim().toLowerCase();
    var filtered = ops.filter(function (op) {
      if (state.opPath !== "all" && op.path !== state.opPath) return false;
      if (!q) return true;
      var blob = [op.full_op, op.dtype, (op.input_shapes || []).join(" "), (op.output_shape || []).join(" ")].join(" ").toLowerCase();
      return blob.indexOf(q) !== -1;
    });

    document.getElementById("ops-meta").textContent =
      filtered.length + " shown · " + total + " total · wire " + fmtBytes(stats.wire_bytes_total || 0);

    var tbody = document.getElementById("ops-tbody");
    if (!filtered.length) {
      tbody.innerHTML = '<tr><td colspan="7" class="empty-state">No ATen operations recorded yet. Click "Native MatMul + ReLU" or "Trigger CPU Fallback" above.</td></tr>';
      return;
    }

    var html = "";
    for (var i = 0; i < filtered.length; i++) {
      var op = filtered[i];
      var isFb = op.path === "cpu_fallback";
      var pathBadge = isFb
        ? '<span class="badge offline">CPU Fallback</span>'
        : '<span class="badge cuda">Native GPU</span>';
      var inStr = (op.input_shapes && op.input_shapes.length) ? op.input_shapes.join(", ") : "[]";
      var outStr = (op.output_shape && op.output_shape.length) ? op.output_shape.join(", ") : "scalar";

      html += '<tr class="' + (isFb ? "fallback-row" : "") + '">';
      html += '<td class="mono" style="color:var(--muted)">#' + escHtml(op.seq) + "</td>";
      html += "<td>" + pathBadge + "</td>";
      html += '<td class="mono"><strong>' + escHtml(op.full_op || op.op) + "</strong>" +
        (op.error ? '<div style="color:var(--bad);font-size:11px;">' + escHtml(op.error) + "</div>" : "") + "</td>";
      html += '<td class="mono" style="font-size:12px;">' + escHtml(inStr) + " &rarr; " + escHtml(outStr) +
        (op.dtype ? " <span style='color:var(--muted)'>(" + escHtml(op.dtype) + ")</span>" : "") + "</td>";
      html += '<td class="mono">' + escHtml(op.latency_ms) + " ms</td>";
      html += '<td class="mono">' + escHtml(fmtBytes(op.wire_bytes || 0)) + "</td>";
      html += '<td class="mono">' + escHtml(op.evictions || 0) + "</td>";
      html += "</tr>";
    }
    tbody.innerHTML = html;
  }

  function renderSessions(data) {
    var sessions = data.sessions || [];
    document.getElementById("sessions-meta").textContent = sessions.length + " active";
    var box = document.getElementById("sessions-list");
    if (!sessions.length) {
      box.innerHTML = '<div class="empty-state">No active controller sessions.</div>';
      return;
    }
    var html = "";
    for (var i = 0; i < sessions.length; i++) {
      var s = sessions[i];
      html += '<div class="session-card">';
      html += '  <div class="session-head">';
      html += '    <strong class="mono">' + escHtml(s.session_id) + "</strong>";
      html += '    <span class="badge ' + (s.is_local ? "cuda" : "hot") + '">' +
        (s.is_local ? "Controller" : "Remote Lease") +
        (s.ephemeral ? " · Ephemeral" : "") + "</span>";
      html += "  </div>";
      html += '  <div class="mono" style="font-size:12px;color:var(--muted);">';
      html += "    PID: " + escHtml(s.pid || s.owner_pid || "--") +
        " · Host: " + escHtml(s.hostname || "worker") +
        (s.uptime_s !== undefined && s.uptime_s !== null ? " · Up " + escHtml(s.uptime_s) + "s" : "") +
        (s.lease_ttl_s !== undefined && s.lease_ttl_s !== null ? " · TTL: " + escHtml(s.lease_ttl_s) + "s" : "") +
        (s.expires_in_s !== undefined && s.expires_in_s !== null ? " · Expires: " + escHtml(s.expires_in_s) + "s" : "") + "<br>";
      html += "    Storages: " + escHtml(s.num_storages !== undefined && s.num_storages !== null ? s.num_storages : "--") +
        " · Shards: " + escHtml(s.num_shards || 0) +
        " · Alloc: " + escHtml(fmtBytes(s.allocated_bytes || s.bytes || 0));
      html += "  </div>";
      html += "</div>";
    }
    box.innerHTML = html;
  }

  function applySnapshot(snap) {
    if (!snap) return;
    if (snap.health) applyProbeAvailability(snap.health.enable_probe);
    if (snap.cluster) renderCluster(snap.cluster);
    if (snap.shards) renderShards(snap.shards);
    if (snap.sessions) renderSessions(snap.sessions);
    if (!state.pauseOps && snap.ops) renderOps(snap.ops);
  }

  async function fetchJson(url, opts) {
    var res = await fetch(url, opts);
    var body = await res.json();
    if (!res.ok) {
      var detail = body && (body.detail || body.error);
      if (typeof detail !== "string" && detail) {
        detail = JSON.stringify(detail);
      }
      throw new Error(detail || ("HTTP " + res.status));
    }
    return body;
  }

  async function refreshAll() {
    if (state.inFlight) return;
    state.inFlight = true;
    try {
      var requests = [
        fetchJson("/api/health"),
        fetchJson("/api/cluster"),
        fetchJson("/api/shards"),
        fetchJson("/api/sessions")
      ];
      if (!state.pauseOps) {
        requests.push(fetchJson("/api/ops/recent?limit=150"));
      }
      var results = await Promise.all(requests);
      applySnapshot({
        health: results[0],
        cluster: results[1],
        shards: results[2],
        sessions: results[3],
        ops: results[4]
      });
      setLiveStatus(
        state.pollMs === 0 ? "paused" : "live",
        (state.pollMs === 0 ? "Paused · " : "Live · ") + new Date().toLocaleTimeString()
      );
    } catch (err) {
      setLiveStatus("error", "Disconnected: " + err.message);
    } finally {
      state.inFlight = false;
    }
  }

  function closeStream() {
    if (state.eventSource) {
      state.eventSource.close();
      state.eventSource = null;
    }
  }

  function connectStream() {
    closeStream();
    if (state.pollMs <= 0) {
      setLiveStatus("paused", "Stream paused");
      return;
    }
    if (typeof window.EventSource !== "function") {
      refreshAll();
      return;
    }

    var intervalSec = Math.max(0.25, state.pollMs / 1000).toFixed(2);
    var es = new window.EventSource("/api/events?interval=" + intervalSec + "&ops_limit=150");
    state.eventSource = es;

    es.addEventListener("snapshot", function (ev) {
      try {
        var snap = JSON.parse(ev.data);
        applySnapshot(snap);
        setLiveStatus("live", "SSE Live · " + new Date().toLocaleTimeString());
      } catch (_err) {
        // Ignore malformed frame
      }
    });

    es.onerror = function () {
      if (state.pollMs > 0) {
        setLiveStatus("error", "Reconnecting SSE...");
      }
    };
  }

  async function runProbe(action, sizeMb) {
    setToast("Running " + action + "...", "");
    try {
      var res = await fetchJson("/api/probe", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ action: action, size_mb: sizeMb || 16 })
      });
      setToast(res.message || (action + " ok"), "ok");
      await refreshAll();
    } catch (err) {
      setToast("Probe error: " + err.message, "err");
    }
  }

  async function runGc() {
    setToast("Running GC + empty_cache...", "");
    try {
      var res = await fetchJson("/api/gc", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ empty_cache: true, release_demo: true })
      });
      var summary = "GC freed " + (res.freed_shards || 0) + " runtime + " +
        (res.worker_freed_shards || 0) + " worker shards · remaining: " + (res.remaining_storages || 0);
      setToast(summary, "ok");
      document.getElementById("gc-summary").textContent = summary + " (" + new Date().toLocaleTimeString() + ")";
      await refreshAll();
    } catch (err) {
      setToast("GC failed: " + err.message, "err");
    }
  }

  function buildCurlBox() {
    var origin = window.location.origin;
    var cmds = [
      "curl -s " + origin + "/api/cluster | jq .",
      "curl -s " + origin + "/api/shards | jq .",
      "curl -s '" + origin + "/api/ops/recent?limit=50' | jq .",
      "curl -s " + origin + "/api/sessions | jq .",
      "curl -sN '" + origin + "/api/events?max_events=3'",
      "curl -s -X POST " + origin + "/api/gc | jq ."
    ];
    var html = "";
    for (var i = 0; i < cmds.length; i++) {
      html += '<div class="curl-item"><code>' + escHtml(cmds[i]) +
        '</code><button type="button" class="copy-btn" data-copy="' + escHtml(cmds[i]) + '">Copy</button></div>';
    }
    document.getElementById("curl-box").innerHTML = html;
  }

  document.getElementById("btn-theme").addEventListener("click", function () {
    var cur = document.documentElement.dataset.theme === "dark" ? "dark" : "light";
    var next = cur === "dark" ? "light" : "dark";
    document.documentElement.dataset.theme = next;
    try { localStorage.setItem("densor-dash-theme", next); } catch (e) {}
  });

  document.getElementById("btn-refresh").addEventListener("click", refreshAll);

  document.getElementById("poll-interval").addEventListener("change", function (e) {
    state.pollMs = Number(e.target.value || 0);
    connectStream();
  });

  var probeBtns = document.querySelectorAll("[data-probe]");
  for (var i = 0; i < probeBtns.length; i++) {
    probeBtns[i].addEventListener("click", function () {
      runProbe(this.getAttribute("data-probe"), Number(this.getAttribute("data-size") || 16));
    });
  }

  document.getElementById("btn-gc-top").addEventListener("click", runGc);
  document.getElementById("btn-gc-panel").addEventListener("click", runGc);

  document.querySelectorAll(".tier-filter").forEach(function (btn) {
    btn.addEventListener("click", function () {
      document.querySelectorAll(".tier-filter").forEach(function (b) { b.classList.remove("active"); });
      this.classList.add("active");
      state.shardTier = this.getAttribute("data-tier") || "all";
      if (state.lastShardsData) renderShards(state.lastShardsData);
    });
  });

  document.getElementById("shard-search").addEventListener("input", function (e) {
    state.shardQuery = e.target.value || "";
    if (!state.shardQuery && state.selectedWorker) {
      state.selectedWorker = null;
      if (state.lastClusterData) renderCluster(state.lastClusterData);
    }
    if (state.lastShardsData) renderShards(state.lastShardsData);
  });

  document.getElementById("shards-tbody").addEventListener("click", function (e) {
    var tr = e.target.closest("tr[data-sid]");
    if (!tr) return;
    var sid = tr.getAttribute("data-sid");
    state.expandedStorageIds[sid] = !state.expandedStorageIds[sid];
    if (state.lastShardsData) renderShards(state.lastShardsData);
  });

  document.querySelectorAll(".op-filter").forEach(function (btn) {
    btn.addEventListener("click", function () {
      document.querySelectorAll(".op-filter").forEach(function (b) { b.classList.remove("active"); });
      this.classList.add("active");
      state.opPath = this.getAttribute("data-path") || "all";
      if (state.lastOpsData) renderOps(state.lastOpsData);
    });
  });

  document.getElementById("op-search").addEventListener("input", function (e) {
    state.opQuery = e.target.value || "";
    if (state.lastOpsData) renderOps(state.lastOpsData);
  });

  document.getElementById("btn-pause-ops").addEventListener("click", function () {
    state.pauseOps = !state.pauseOps;
    this.textContent = state.pauseOps ? "Resume Feed" : "Pause Feed";
    this.classList.toggle("active", state.pauseOps);
    if (!state.pauseOps) refreshAll();
  });

  document.getElementById("curl-box").addEventListener("click", function (e) {
    var btn = e.target.closest("button[data-copy]");
    if (!btn) return;
    var txt = btn.getAttribute("data-copy") || "";
    if (navigator.clipboard && navigator.clipboard.writeText) {
      navigator.clipboard.writeText(txt).then(function () {
        setToast("Copied curl command", "ok");
      });
    }
  });

  window.addEventListener("beforeunload", closeStream);

  buildCurlBox();
  refreshAll();
  connectStream();
})();
