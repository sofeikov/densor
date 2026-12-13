(function (global) {
  "use strict";

  function escXml(val) {
    return String(val === undefined || val === null ? "" : val)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function trunc(str, maxLen) {
    var s = String(str || "");
    if (s.length <= maxLen) return s;
    return s.slice(0, Math.max(1, maxLen - 3)) + "...";
  }

  function fmtBytes(bytes) {
    var b = Number(bytes || 0);
    if (!isFinite(b) || b <= 0) return "0 B";
    var units = ["B", "KiB", "MiB", "GiB", "TiB"];
    var idx = Math.min(units.length - 1, Math.floor(Math.log(b) / Math.log(1024)));
    var val = b / Math.pow(1024, idx);
    return (idx <= 1 ? Math.round(val) : val.toFixed(val >= 100 ? 0 : 1)) + " " + units[idx];
  }

  function edgeLabelText(edge) {
    if (edge.status === "offline") return "OFFLINE";
    var parts = [];
    if (edge.rtt_ms !== undefined && edge.rtt_ms !== null) {
      parts.push(edge.rtt_ms + " ms");
    }
    if (edge.bandwidth_mb_s !== undefined && edge.bandwidth_mb_s !== null) {
      parts.push(edge.bandwidth_mb_s + " MB/s");
    }
    var tp = String(edge.transport || "tcp").toUpperCase();
    parts.push(tp);
    return parts.join(" · ");
  }

  function renderTopology(container, topology, opts) {
    if (!container) return;
    opts = opts || {};
    var selectedWorker = opts.selectedWorkerName || null;
    var onSelectNode = typeof opts.onSelectNode === "function" ? opts.onSelectNode : null;

    if (!topology || !Array.isArray(topology.nodes) || !topology.nodes.length) {
      container.innerHTML = '<div class="empty-state">No topology nodes discovered yet.</div>';
      return;
    }

    var controllers = [];
    var workers = [];
    for (var i = 0; i < topology.nodes.length; i++) {
      var n = topology.nodes[i];
      if (n.kind === "controller") controllers.push(n);
      else workers.push(n);
    }
    if (!controllers.length) {
      controllers.push({
        id: "controller:local",
        kind: "controller",
        label: "Controller",
        subtitle: "densor:0",
        backend: "controller",
        status: "online",
        metrics: {}
      });
    }

    var nodeW = 264;
    var ctrlH = 92;
    var wkH = 100;
    var gapY = 22;
    var padX = 28;
    var padY = 22;
    var hasP2P = (topology.edges || []).some(function (e) { return e.kind === "p2p"; });
    var rightReserve = hasP2P ? 88 : 28;

    var useTwoWorkerCols = workers.length > 6;
    var colGapX = useTwoWorkerCols ? 210 : 280;
    var wkCols = useTwoWorkerCols ? 2 : 1;
    var wkRowsPerCol = useTwoWorkerCols ? Math.ceil(workers.length / 2) : Math.max(1, workers.length);

    var workersTotalH = wkRowsPerCol * wkH + Math.max(0, wkRowsPerCol - 1) * gapY;
    var ctrlsTotalH = controllers.length * ctrlH + Math.max(0, controllers.length - 1) * gapY;
    var innerH = Math.max(180, workersTotalH, ctrlsTotalH);
    var totalH = innerH + padY * 2;
    var totalW = padX + nodeW + colGapX + (wkCols === 2 ? nodeW + 170 + nodeW : nodeW) + rightReserve;

    var posById = {};

    // Place controller(s) vertically centered on the left
    var ctrlStartY = padY + (innerH - ctrlsTotalH) / 2;
    for (var c = 0; c < controllers.length; c++) {
      var cn = controllers[c];
      posById[cn.id] = {
        node: cn,
        x: padX,
        y: ctrlStartY + c * (ctrlH + gapY),
        w: nodeW,
        h: ctrlH
      };
    }

    // Place workers in 1 (or 2 if > 6) vertical column(s) on the right
    var wkStartX = padX + nodeW + colGapX;
    for (var w = 0; w < workers.length; w++) {
      var wn = workers[w];
      var colIdx = useTwoWorkerCols ? Math.floor(w / wkRowsPerCol) : 0;
      var rowIdx = useTwoWorkerCols ? (w % wkRowsPerCol) : w;
      var colCount = useTwoWorkerCols
        ? (colIdx === 0 ? wkRowsPerCol : Math.max(1, workers.length - wkRowsPerCol))
        : workers.length;
      var colH = colCount * wkH + Math.max(0, colCount - 1) * gapY;
      var colStartY = padY + (innerH - colH) / 2;
      var wx = wkStartX + colIdx * (nodeW + 170);
      var wy = colStartY + rowIdx * (wkH + gapY);
      posById[wn.id] = {
        node: wn,
        x: wx,
        y: wy,
        w: nodeW,
        h: wkH
      };
    }

    var svg = [];
    svg.push(
      '<svg class="topo-svg" viewBox="0 0 ' + totalW + " " + totalH +
      '" role="img" aria-label="Cluster Topology Graph">'
    );
    svg.push("<defs>");
    svg.push(
      '<marker id="topo-arrow-online" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">' +
      '<path d="M 0 1.5 L 9 5 L 0 8.5 z" class="topo-arrow-fill online"></path></marker>'
    );
    svg.push(
      '<marker id="topo-arrow-offline" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">' +
      '<path d="M 0 1.5 L 9 5 L 0 8.5 z" class="topo-arrow-fill offline"></path></marker>'
    );
    svg.push(
      '<marker id="topo-arrow-p2p" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">' +
      '<path d="M 0 1.5 L 9 5 L 0 8.5 z" class="topo-arrow-fill p2p"></path></marker>'
    );
    svg.push("</defs>");

    // Draw edges first so nodes sit cleanly on top
    var edges = topology.edges || [];
    for (var e = 0; e < edges.length; e++) {
      var edge = edges[e];
      var src = posById[edge.source];
      var dst = posById[edge.target];
      if (!src || !dst) continue;

      var isOffline = edge.status === "offline";
      var isP2P = edge.kind === "p2p";
      var pathD = "";
      var labelX = 0;
      var labelY = 0;

      if (isP2P) {
        // Right-side arc connecting two worker nodes cleanly without crossing control spokes
        var sx = src.x + src.w;
        var sy = src.y + src.h / 2;
        var dx = dst.x + dst.w;
        var dy = dst.y + dst.h / 2;
        var arcOffset = Math.max(46, Math.abs(dy - sy) * 0.28);
        var cx = Math.max(sx, dx) + arcOffset;
        pathD = "M " + sx + " " + sy + " C " + cx + " " + sy + ", " + cx + " " + dy + ", " + dx + " " + dy;
        labelX = 0.125 * sx + 0.75 * cx + 0.125 * dx;
        labelY = (sy + dy) / 2;
      } else {
        // Parallel Bezier spoke from controller right port to worker left port
        var x1 = src.x + src.w;
        var y1 = src.y + src.h / 2;
        var x2 = dst.x;
        var y2 = dst.y + dst.h / 2;
        var dxSpan = (x2 - x1) * 0.48;
        pathD = "M " + x1 + " " + y1 + " C " + (x1 + dxSpan) + " " + y1 + ", " + (x2 - dxSpan) + " " + y2 + ", " + x2 + " " + y2;
        // Midpoint of cubic Bezier at t = 0.5
        labelX = (x1 + x2) / 2;
        labelY = (y1 + y2) / 2;
      }

      var edgeCls = "topo-edge " + (isP2P ? "p2p" : (isOffline ? "offline" : "online"));
      var markerId = isP2P ? "topo-arrow-p2p" : (isOffline ? "topo-arrow-offline" : "topo-arrow-online");
      var markerAttrs = 'marker-end="url(#' + markerId + ')"' +
        (edge.bidirectional ? ' marker-start="url(#' + markerId + ')"' : "");

      svg.push('<g class="topo-edge-group">');
      svg.push('<path d="' + pathD + '" class="' + edgeCls + '" ' + markerAttrs + "></path>");

      var lbl = edgeLabelText(edge);
      var pillW = Math.max(76, lbl.length * 6.8 + 18);
      var pillH = 21;
      svg.push(
        '<rect x="' + (labelX - pillW / 2) + '" y="' + (labelY - pillH / 2) +
        '" width="' + pillW + '" height="' + pillH + '" rx="6" class="topo-edge-pill ' +
        (isP2P ? "p2p" : (isOffline ? "offline" : "online")) + '"></rect>'
      );
      svg.push(
        '<text x="' + labelX + '" y="' + (labelY + 3.5) +
        '" text-anchor="middle" class="topo-edge-text ' +
        (isP2P ? "p2p" : (isOffline ? "offline" : "online")) + '">' + escXml(lbl) + "</text>"
      );
      svg.push("</g>");
    }

    // Draw nodes
    var allNodeIds = Object.keys(posById);
    for (var k = 0; k < allNodeIds.length; k++) {
      var box = posById[allNodeIds[k]];
      var node = box.node;
      var x = box.x;
      var y = box.y;
      var wBox = box.w;
      var hBox = box.h;
      var m = node.metrics || {};
      var isCtrl = node.kind === "controller";
      var isOff = node.status === "offline";
      var backend = String(node.backend || "cpu").toLowerCase();
      var isSelected = !isCtrl && selectedWorker && selectedWorker === node.label;

      var cardCls = "topo-node-card " + (isCtrl ? "controller" : (isOff ? "offline" : backend)) +
        (isSelected ? " selected" : "");

      svg.push(
        '<g class="topo-node-group' + (onSelectNode ? " clickable" : "") + '" data-node-kind="' +
        escXml(node.kind) + '" data-node-label="' + escXml(node.label) + '">'
      );
      svg.push('<rect x="' + x + '" y="' + y + '" width="' + wBox + '" height="' + hBox + '" rx="10" class="' + cardCls + '"></rect>');

      // Status dot + title
      var dotCls = "topo-dot " + (isCtrl ? "controller" : (isOff ? "offline" : backend));
      svg.push('<circle cx="' + (x + 16) + '" cy="' + (y + 22) + '" r="4.5" class="' + dotCls + '"></circle>');
      svg.push(
        '<text x="' + (x + 28) + '" y="' + (y + 26) + '" class="topo-node-title">' +
        escXml(trunc(node.label, 21)) + "</text>"
      );

      // Backend pill top-right
      var tagText = isCtrl ? "PYTHON" : backend.toUpperCase();
      var tagW = Math.max(44, tagText.length * 6.8 + 14);
      svg.push(
        '<rect x="' + (x + wBox - tagW - 12) + '" y="' + (y + 12) + '" width="' + tagW +
        '" height="19" rx="5" class="topo-badge-bg ' + escXml(isCtrl ? "controller" : (isOff ? "offline" : backend)) + '"></rect>'
      );
      svg.push(
        '<text x="' + (x + wBox - 12 - tagW / 2) + '" y="' + (y + 24.5) +
        '" text-anchor="middle" class="topo-badge-txt ' + escXml(isCtrl ? "controller" : (isOff ? "offline" : backend)) + '">' +
        escXml(tagText) + "</text>"
      );

      // Subtitle
      svg.push(
        '<text x="' + (x + 14) + '" y="' + (y + 45) + '" class="topo-node-sub">' +
        escXml(trunc(node.subtitle || "", 34)) + "</text>"
      );

      if (isCtrl) {
        var ctrlMeta = (m.num_storages || 0) + " tensors · " + fmtBytes(m.allocated_bytes || 0) + " · " + (m.op_count || 0) + " ops";
        svg.push(
          '<text x="' + (x + 14) + '" y="' + (y + 69) + '" class="topo-node-meta">' +
          escXml(trunc(ctrlMeta, 36)) + "</text>"
        );
      } else if (isOff) {
        svg.push(
          '<text x="' + (x + 14) + '" y="' + (y + 66) + '" class="topo-node-meta">' +
          escXml(trunc(node.endpoint || "unreachable", 34)) + "</text>"
        );
        svg.push(
          '<text x="' + (x + 14) + '" y="' + (y + 84) + '" class="topo-node-meta offline">Offline</text>'
        );
      } else {
        var shardsTxt = (m.num_shards || 0) + " shards · util " + (m.util_gpu || 0) + "%" +
          (Number(m.evictions || 0) > 0 ? " · ev:" + m.evictions : "");
        svg.push(
          '<text x="' + (x + 14) + '" y="' + (y + 64) + '" class="topo-node-meta">' +
          escXml(trunc((node.endpoint || "") + " · " + shardsTxt, 36)) + "</text>"
        );

        // Mini Tier-0 + Tier-1 stacked memory bar inside worker SVG card
        var barX = x + 14;
        var barY = y + 76;
        var barW = wBox - 28;
        var barH = 8;
        var t0U = Number(m.tier0_used_bytes || 0);
        var t0T = Number(m.tier0_total_bytes || 0);
        var t1U = Number(m.tier1_used_bytes || 0);
        var t1T = Number(m.tier1_total_bytes || 0);
        var denom = Math.max(1, t0T + t1T);
        var wT0 = Math.min(barW, Math.max(0, (t0U / denom) * barW));
        var wT1 = Math.min(barW - wT0, Math.max(0, (t1U / denom) * barW));

        svg.push('<rect x="' + barX + '" y="' + barY + '" width="' + barW + '" height="' + barH + '" rx="4" class="topo-mem-track"></rect>');
        if (wT0 > 0) {
          svg.push('<rect x="' + barX + '" y="' + barY + '" width="' + wT0.toFixed(1) + '" height="' + barH + '" rx="4" class="topo-mem-t0 ' + escXml(backend) + '"></rect>');
        }
        if (wT1 > 0) {
          svg.push('<rect x="' + (barX + wT0).toFixed(1) + '" y="' + barY + '" width="' + wT1.toFixed(1) + '" height="' + barH + '" rx="3" class="topo-mem-t1"></rect>');
        }
      }
      svg.push("</g>");
    }

    svg.push("</svg>");
    container.innerHTML = svg.join("");

    if (onSelectNode) {
      var groups = container.querySelectorAll(".topo-node-group");
      for (var g = 0; g < groups.length; g++) {
        groups[g].addEventListener("click", function () {
          onSelectNode({
            kind: this.getAttribute("data-node-kind"),
            label: this.getAttribute("data-node-label")
          });
        });
      }
    }
  }

  global.DensorTopology = {
    render: renderTopology
  };
})(window);
