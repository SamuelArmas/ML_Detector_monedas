(() => {
  const HANDLE_SIZE = 7;

  let config = { classes: [], cuda_available: false, gpu_name: "CPU" };
  let allImages = [];
  let filteredImages = [];
  let currentFilter = "all";
  let currentFolder = "ALL";
  let currentRelPath = null;
  let currentExpected = null;
  let currentStatus = "pendiente";

  let imgObj = new Image();
  let imgLoaded = false;

  // Cajas en coordenadas normalizadas [0..1]
  let boxes = [];
  let history = [];
  let selectedIdx = -1;
  let activeClassId = 0;
  let dirty = false;

  // Vista (zoom y paneo)
  let view = { scale: 1, offsetX: 0, offsetY: 0, baseScale: 1, baseX: 0, baseY: 0 };

  // Estado de interacción del mouse
  let mode = null; // 'draw' | 'move' | 'resize' | 'pan'
  let resizeHandle = null;
  let dragStart = null;
  let boxSnapshot = null;
  let drawPreview = null;
  let mouseCanvas = { x: 0, y: 0, inside: false };
  let spacePressed = false;

  const canvas = document.getElementById("canvas");
  const ctx = canvas.getContext("2d");
  const container = document.getElementById("canvas-container");

  // --- Utilidades ---
  function toast(msg, ms = 2200) {
    const el = document.getElementById("toast");
    el.textContent = msg;
    el.classList.remove("hidden");
    clearTimeout(el._timer);
    el._timer = setTimeout(() => el.classList.add("hidden"), ms);
  }

  function clsInfo(cid) {
    return config.classes.find((c) => c.id === cid) || { id: cid, label: "?", value: 0, color: "#fff" };
  }

  function pushHistory() {
    history.push(JSON.parse(JSON.stringify(boxes)));
    if (history.length > 50) history.shift();
  }

  function undo() {
    if (!history.length) return;
    boxes = history.pop();
    selectedIdx = Math.min(selectedIdx, boxes.length - 1);
    dirty = true;
    renderAll();
  }

  // --- Conversión entre coordenadas de imagen [0..1] y canvas ---
  function fitImageToCanvas() {
    if (!imgLoaded) return;
    const cw = canvas.width;
    const ch = canvas.height;
    const pad = 24;
    const sx = (cw - pad * 2) / imgObj.naturalWidth;
    const sy = (ch - pad * 2) / imgObj.naturalHeight;
    view.baseScale = Math.min(sx, sy);
    view.scale = 1;
    view.offsetX = 0;
    view.offsetY = 0;
    const drawW = imgObj.naturalWidth * view.baseScale;
    const drawH = imgObj.naturalHeight * view.baseScale;
    view.baseX = (cw - drawW) / 2;
    view.baseY = (ch - drawH) / 2;
  }

  function getImageRect() {
    const effScale = view.baseScale * view.scale;
    const w = imgObj.naturalWidth * effScale;
    const h = imgObj.naturalHeight * effScale;
    const x = view.baseX * view.scale + view.offsetX;
    const y = view.baseY * view.scale + view.offsetY;
    return { x, y, w, h };
  }

  function normToCanvas(nx, ny) {
    const r = getImageRect();
    return { x: r.x + nx * r.w, y: r.y + ny * r.h };
  }

  function canvasToNorm(cx, cy) {
    const r = getImageRect();
    return {
      x: Math.max(0, Math.min(1, (cx - r.x) / r.w)),
      y: Math.max(0, Math.min(1, (cy - r.y) / r.h)),
    };
  }

  function boxToCanvasRect(b) {
    const r = getImageRect();
    const x1 = r.x + (b.cx - b.w / 2) * r.w;
    const y1 = r.y + (b.cy - b.h / 2) * r.h;
    const w = b.w * r.w;
    const h = b.h * r.h;
    return { x: x1, y: y1, w, h, x2: x1 + w, y2: y1 + h };
  }

  function getHandles(rc) {
    const mx = rc.x + rc.w / 2;
    const my = rc.y + rc.h / 2;
    return [
      { id: "nw", x: rc.x, y: rc.y },
      { id: "n", x: mx, y: rc.y },
      { id: "ne", x: rc.x2, y: rc.y },
      { id: "e", x: rc.x2, y: my },
      { id: "se", x: rc.x2, y: rc.y2 },
      { id: "s", x: mx, y: rc.y2 },
      { id: "sw", x: rc.x, y: rc.y2 },
      { id: "w", x: rc.x, y: my },
    ];
  }

  // --- Dibujo en canvas ---
  function draw() {
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    if (!imgLoaded) return;

    const r = getImageRect();
    ctx.drawImage(imgObj, r.x, r.y, r.w, r.h);

    // Guías cruzadas al dibujar
    if (mouseCanvas.inside && (mode === null || mode === "draw") && !spacePressed) {
      ctx.save();
      ctx.strokeStyle = "rgba(255,255,255,0.22)";
      ctx.lineWidth = 1;
      ctx.setLineDash([4, 4]);
      ctx.beginPath();
      ctx.moveTo(mouseCanvas.x, 0);
      ctx.lineTo(mouseCanvas.x, canvas.height);
      ctx.moveTo(0, mouseCanvas.y);
      ctx.lineTo(canvas.width, mouseCanvas.y);
      ctx.stroke();
      ctx.restore();
    }

    // Cajas existentes
    boxes.forEach((b, idx) => {
      const info = clsInfo(b.class_id);
      const rc = boxToCanvasRect(b);
      const isSel = idx === selectedIdx;

      ctx.save();
      ctx.strokeStyle = info.color;
      ctx.lineWidth = isSel ? 3 : 2;
      ctx.fillStyle = info.color + (isSel ? "2e" : "18");
      ctx.fillRect(rc.x, rc.y, rc.w, rc.h);
      ctx.strokeRect(rc.x, rc.y, rc.w, rc.h);

      // Etiqueta superior
      const tag = `#${idx + 1} ${info.label}`;
      ctx.font = "bold 12px system-ui, sans-serif";
      const tw = ctx.measureText(tag).width + 10;
      const th = 19;
      const ty = rc.y - th >= 0 ? rc.y - th : rc.y;
      ctx.fillStyle = info.color;
      ctx.fillRect(rc.x, ty, tw, th);
      ctx.fillStyle = "#090e1a";
      ctx.fillText(tag, rc.x + 5, ty + 13);

      // Manijas si está seleccionada
      if (isSel) {
        ctx.fillStyle = "#ffffff";
        ctx.strokeStyle = "#090e1a";
        ctx.lineWidth = 1.5;
        getHandles(rc).forEach((h) => {
          ctx.fillRect(h.x - HANDLE_SIZE / 2, h.y - HANDLE_SIZE / 2, HANDLE_SIZE, HANDLE_SIZE);
          ctx.strokeRect(h.x - HANDLE_SIZE / 2, h.y - HANDLE_SIZE / 2, HANDLE_SIZE, HANDLE_SIZE);
        });
      }
      ctx.restore();
    });

    // Caja en proceso de dibujo
    if (drawPreview) {
      const info = clsInfo(activeClassId);
      const p1 = normToCanvas(drawPreview.x1, drawPreview.y1);
      const p2 = normToCanvas(drawPreview.x2, drawPreview.y2);
      ctx.save();
      ctx.strokeStyle = info.color;
      ctx.lineWidth = 2;
      ctx.setLineDash([6, 4]);
      ctx.fillStyle = info.color + "22";
      ctx.fillRect(p1.x, p1.y, p2.x - p1.x, p2.y - p1.y);
      ctx.strokeRect(p1.x, p1.y, p2.x - p1.x, p2.y - p1.y);
      ctx.restore();
    }
  }

  // --- Validador y paneles ---
  function renderValidator() {
    const bar = document.getElementById("validator-bar");
    const pillsEl = document.getElementById("denom-pills");
    const totalEl = document.getElementById("total-pill");
    const statusPill = document.getElementById("current-status-pill");

    const counts = { 0: 0, 1: 0, 2: 0, 3: 0 };
    let total = 0;
    boxes.forEach((b) => {
      counts[b.class_id] = (counts[b.class_id] || 0) + 1;
      total += clsInfo(b.class_id).value;
    });

    const exp = currentExpected || { valid: false, expected_counts: {}, expected_total: null };
    pillsEl.innerHTML = "";

    let hasExtra = false;
    let hasMissing = false;

    config.classes.forEach((c) => {
      const act = counts[c.id] || 0;
      const target = exp.valid ? (exp.expected_counts[String(c.id)] || 0) : null;
      const pill = document.createElement("span");
      pill.className = "denom-pill";

      if (exp.valid) {
        if (target === 0 && act === 0) {
          pill.classList.add("zero");
          pill.textContent = `${c.label}: 0`;
        } else if (act === target) {
          pill.classList.add("ok");
          pill.textContent = `${c.label}: ${act}/${target} ✓`;
        } else if (act < target) {
          pill.classList.add("missing");
          pill.textContent = `${c.label}: ${act}/${target}`;
          hasMissing = true;
        } else {
          pill.classList.add("extra");
          pill.textContent = `${c.label}: ${act}/${target} !`;
          hasExtra = true;
        }
      } else {
        pill.textContent = `${c.label}: ${act}`;
      }
      pillsEl.appendChild(pill);
    });

    bar.classList.remove("match-ok", "match-warn", "match-err");
    if (exp.valid) {
      if (!hasExtra && !hasMissing && total === exp.expected_total) {
        bar.classList.add("match-ok");
        totalEl.textContent = `Total: $${total} / $${exp.expected_total} ✅`;
      } else if (hasExtra) {
        bar.classList.add("match-err");
        totalEl.textContent = `Total: $${total} / $${exp.expected_total} (sobran)`;
      } else {
        bar.classList.add("match-warn");
        totalEl.textContent = `Total: $${total} / $${exp.expected_total}`;
      }
    } else {
      totalEl.textContent = `Total: $${total}`;
    }

    statusPill.textContent = currentStatus.replace("_", " ");
    statusPill.className = `status-pill ${currentStatus}`;
  }

  function renderBoxList() {
    document.getElementById("box-count").textContent = String(boxes.length);
    const list = document.getElementById("box-list");
    list.innerHTML = "";
    boxes.forEach((b, idx) => {
      const info = clsInfo(b.class_id);
      const row = document.createElement("div");
      row.className = "box-row" + (idx === selectedIdx ? " selected" : "");
      row.onclick = () => {
        selectedIdx = idx;
        renderAll();
      };

      const left = document.createElement("div");
      left.className = "box-row-left";
      left.innerHTML = `<span class="dot" style="background:${info.color}"></span> #${idx + 1} ${info.label}`;

      const btns = document.createElement("div");
      btns.className = "box-quick-btns";
      config.classes.forEach((c) => {
        const mb = document.createElement("button");
        mb.className = "mini-btn";
        mb.textContent = c.value;
        mb.title = `Cambiar a ${c.label}`;
        mb.onclick = (e) => {
          e.stopPropagation();
          pushHistory();
          boxes[idx].class_id = c.id;
          selectedIdx = idx;
          dirty = true;
          renderAll();
        };
        btns.appendChild(mb);
      });

      const del = document.createElement("button");
      del.className = "mini-btn del";
      del.textContent = "×";
      del.title = "Eliminar caja";
      del.onclick = (e) => {
        e.stopPropagation();
        pushHistory();
        boxes.splice(idx, 1);
        if (selectedIdx >= boxes.length) selectedIdx = boxes.length - 1;
        dirty = true;
        renderAll();
      };
      btns.appendChild(del);

      row.appendChild(left);
      row.appendChild(btns);
      list.appendChild(row);
    });
  }

  function renderClassPicker() {
    const el = document.getElementById("class-picker");
    el.innerHTML = "";
    config.classes.forEach((c) => {
      const btn = document.createElement("button");
      btn.className = "cls-btn" + (c.id === activeClassId ? " active" : "");
      btn.style.borderColor = c.id === activeClassId ? c.color : "";
      btn.innerHTML = `<span class="swatch" style="background:${c.color}"></span>[${c.key}] ${c.label}`;
      btn.onclick = () => selectClass(c.id);
      el.appendChild(btn);
    });
  }

  function selectClass(cid) {
    activeClassId = cid;
    if (selectedIdx >= 0 && selectedIdx < boxes.length) {
      pushHistory();
      boxes[selectedIdx].class_id = cid;
      dirty = true;
    }
    renderClassPicker();
    renderAll();
  }

  function renderAll() {
    draw();
    renderValidator();
    renderBoxList();
  }

  // --- Lista lateral y navegación ---
  function applyFilters() {
    filteredImages = allImages.filter((it) => {
      if (currentFolder !== "ALL" && it.folder !== currentFolder) return false;
      if (currentFilter === "todo") return it.status !== "completa";
      if (currentFilter === "auto_revisar") return it.status === "auto_revisar";
      if (currentFilter === "completa") return it.status === "completa";
      return true;
    });
    renderImageList();
  }

  function renderImageList() {
    const list = document.getElementById("image-list");
    list.innerHTML = "";
    filteredImages.forEach((it) => {
      const div = document.createElement("div");
      div.className = "img-item" + (it.rel_path === currentRelPath ? " active" : "");
      div.onclick = () => openImage(it.rel_path);
      const expN = it.expected && it.expected.valid ? it.expected.expected_total_coins : "?";
      div.innerHTML = `
        <span class="dot ${it.status}"></span>
        <span class="img-name" title="${it.rel_path}">${it.filename}</span>
        <span class="img-meta">${it.box_count}/${expN}</span>
      `;
      list.appendChild(div);
    });
    const activeEl = list.querySelector(".img-item.active");
    if (activeEl) activeEl.scrollIntoView({ block: "nearest" });
  }

  async function refreshImageIndex(keepCurrent = true) {
    const res = await fetch("/api/images");
    const data = await res.json();
    allImages = data.images;

    const s = data.stats;
    const pct = s.total ? Math.round((s.completa / s.total) * 100) : 0;
    document.getElementById("progress-text").textContent =
      `${s.completa}/${s.total} completas (${pct}%) · ${s.verified} verificadas · ${s.total_boxes} monedas`;
    document.getElementById("progress-fill").style.width = `${pct}%`;

    const sel = document.getElementById("folder-select");
    const prevVal = sel.value;
    sel.innerHTML = '<option value="ALL">Todas las carpetas (' + s.total + ")</option>";
    data.folders.forEach((f) => {
      const fImgs = allImages.filter((i) => i.folder === f);
      const done = fImgs.filter((i) => i.status === "completa").length;
      const opt = document.createElement("option");
      opt.value = f;
      opt.textContent = `${f} (${done}/${fImgs.length})`;
      sel.appendChild(opt);
    });
    if ([...sel.options].some((o) => o.value === prevVal)) sel.value = prevVal;

    applyFilters();

    if (!keepCurrent || !currentRelPath) {
      const firstTodo = filteredImages.find((i) => i.status !== "completa") || filteredImages[0];
      if (firstTodo) await openImage(firstTodo.rel_path);
    }
  }

  async function openImage(relPath) {
    if (dirty && currentRelPath) {
      await saveCurrent(false);
    }
    currentRelPath = relPath;
    selectedIdx = -1;
    history = [];
    dirty = false;

    const metaRes = await fetch(`/api/labels/${encodeURI(relPath)}`);
    const meta = await metaRes.json();
    boxes = meta.boxes || [];
    currentExpected = meta.expected;
    currentStatus = meta.status;

    // Si es foto individual, seleccionar automáticamente su clase para dibujar directo
    if (currentExpected && currentExpected.is_single && currentExpected.expected_counts) {
      activeClassId = Number(Object.keys(currentExpected.expected_counts)[0]);
      renderClassPicker();
    }

    const parts = relPath.split("/");
    document.getElementById("current-folder").textContent = parts[0];
    document.getElementById("current-filename").textContent = parts.slice(1).join("/");

    imgLoaded = false;
    imgObj = new Image();
    imgObj.onload = () => {
      imgLoaded = true;
      resizeCanvas();
      fitImageToCanvas();
      renderAll();
    };
    imgObj.src = `/api/image/${encodeURI(relPath)}`;

    renderImageList();
    renderValidator();
    renderBoxList();
  }

  async function saveCurrent(verified = true) {
    if (!currentRelPath) return;
    const res = await fetch(`/api/labels/${encodeURI(currentRelPath)}`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ boxes, verified }),
    });
    const out = await res.json();
    currentStatus = out.status;
    dirty = false;

    const item = allImages.find((i) => i.rel_path === currentRelPath);
    if (item) {
      item.box_count = out.box_count;
      item.actual_total = out.actual_total;
      item.matches_expected = out.matches_expected;
      item.verified = out.verified;
      item.status = out.status;
    }
    await refreshImageIndex(true);
    renderValidator();
    return out;
  }

  function stepImage(delta) {
    if (!filteredImages.length) return;
    const idx = filteredImages.findIndex((i) => i.rel_path === currentRelPath);
    const nextIdx = idx === -1 ? 0 : Math.max(0, Math.min(filteredImages.length - 1, idx + delta));
    if (filteredImages[nextIdx] && filteredImages[nextIdx].rel_path !== currentRelPath) {
      openImage(filteredImages[nextIdx].rel_path);
    } else if (delta > 0 && idx === filteredImages.length - 1) {
      toast("¡Llegaste a la última imagen de este filtro!");
    }
  }

  async function saveAndNext() {
    const currentIdx = filteredImages.findIndex((i) => i.rel_path === currentRelPath);
    const nextPath =
      currentIdx >= 0 && currentIdx + 1 < filteredImages.length
        ? filteredImages[currentIdx + 1].rel_path
        : null;

    const out = await saveCurrent(true);
    if (out && out.matches_expected) {
      toast("✅ Guardada (coincide exacto)");
    } else {
      toast("💾 Guardada (revisa el conteo cuando puedas)");
    }

    if (nextPath && filteredImages.some((i) => i.rel_path === nextPath)) {
      await openImage(nextPath);
    } else if (filteredImages.length > 0 && currentFilter !== "all") {
      await openImage(filteredImages[0].rel_path);
    }
  }

  async function suggestCurrent() {
    if (!currentRelPath) return;
    const res = await fetch(`/api/propose/${encodeURI(currentRelPath)}`, { method: "POST" });
    const data = await res.json();
    if (!data.boxes || !data.boxes.length) {
      toast("No se detectaron monedas automáticamente; dibújalas manualmente.");
      return;
    }
    pushHistory();
    boxes = data.boxes;
    selectedIdx = 0;
    dirty = true;
    renderAll();
    toast(`✨ ${boxes.length} caja(s) sugerida(s)`);
  }

  // --- Eventos del canvas ---
  function resizeCanvas() {
    const rect = container.getBoundingClientRect();
    canvas.width = Math.max(200, Math.floor(rect.width));
    canvas.height = Math.max(200, Math.floor(rect.height));
    if (imgLoaded) {
      const prevScale = view.scale;
      const prevOx = view.offsetX;
      const prevOy = view.offsetY;
      fitImageToCanvas();
      view.scale = prevScale;
      view.offsetX = prevOx;
      view.offsetY = prevOy;
      draw();
    }
  }

  function getCanvasPos(e) {
    const rect = canvas.getBoundingClientRect();
    return { x: e.clientX - rect.left, y: e.clientY - rect.top };
  }

  function hitTestHandle(px, py) {
    if (selectedIdx < 0 || selectedIdx >= boxes.length) return null;
    const rc = boxToCanvasRect(boxes[selectedIdx]);
    for (const h of getHandles(rc)) {
      if (Math.abs(px - h.x) <= HANDLE_SIZE + 3 && Math.abs(py - h.y) <= HANDLE_SIZE + 3) {
        return h.id;
      }
    }
    return null;
  }

  function hitTestBox(px, py) {
    for (let i = boxes.length - 1; i >= 0; i--) {
      const rc = boxToCanvasRect(boxes[i]);
      if (px >= rc.x && px <= rc.x2 && py >= rc.y && py <= rc.y2) return i;
    }
    return -1;
  }

  canvas.addEventListener("contextmenu", (e) => e.preventDefault());

  canvas.addEventListener("mousedown", (e) => {
    if (!imgLoaded) return;
    const pos = getCanvasPos(e);

    // Clic derecho o espacio: paneo
    if (e.button === 2 || spacePressed) {
      mode = "pan";
      dragStart = { x: pos.x, y: pos.y, ox: view.offsetX, oy: view.offsetY };
      canvas.style.cursor = "grabbing";
      return;
    }
    if (e.button !== 0) return;

    // 1. Verificar manijas de la caja seleccionada
    const h = hitTestHandle(pos.x, pos.y);
    if (h) {
      mode = "resize";
      resizeHandle = h;
      dragStart = canvasToNorm(pos.x, pos.y);
      boxSnapshot = { ...boxes[selectedIdx] };
      pushHistory();
      return;
    }

    // 2. Verificar si clic sobre una caja existente
    const hitIdx = hitTestBox(pos.x, pos.y);
    if (hitIdx >= 0) {
      selectedIdx = hitIdx;
      mode = "move";
      dragStart = canvasToNorm(pos.x, pos.y);
      boxSnapshot = { ...boxes[selectedIdx] };
      pushHistory();
      renderAll();
      return;
    }

    // 3. Dibujar caja nueva
    selectedIdx = -1;
    mode = "draw";
    const norm = canvasToNorm(pos.x, pos.y);
    drawPreview = { x1: norm.x, y1: norm.y, x2: norm.x, y2: norm.y };
    renderAll();
  });

  window.addEventListener("mousemove", (e) => {
    if (!imgLoaded) return;
    const pos = getCanvasPos(e);
    mouseCanvas = { x: pos.x, y: pos.y, inside: e.target === canvas };

    if (mode === "pan") {
      view.offsetX = dragStart.ox + (pos.x - dragStart.x);
      view.offsetY = dragStart.oy + (pos.y - dragStart.y);
      draw();
      return;
    }

    if (mode === "draw" && drawPreview) {
      const norm = canvasToNorm(pos.x, pos.y);
      drawPreview.x2 = norm.x;
      drawPreview.y2 = norm.y;
      draw();
      return;
    }

    if (mode === "move" && selectedIdx >= 0) {
      const norm = canvasToNorm(pos.x, pos.y);
      const dx = norm.x - dragStart.x;
      const dy = norm.y - dragStart.y;
      const b = boxes[selectedIdx];
      b.cx = Math.max(b.w / 2, Math.min(1 - b.w / 2, boxSnapshot.cx + dx));
      b.cy = Math.max(b.h / 2, Math.min(1 - b.h / 2, boxSnapshot.cy + dy));
      dirty = true;
      draw();
      return;
    }

    if (mode === "resize" && selectedIdx >= 0) {
      const norm = canvasToNorm(pos.x, pos.y);
      let x1 = boxSnapshot.cx - boxSnapshot.w / 2;
      let y1 = boxSnapshot.cy - boxSnapshot.h / 2;
      let x2 = boxSnapshot.cx + boxSnapshot.w / 2;
      let y2 = boxSnapshot.cy + boxSnapshot.h / 2;

      if (resizeHandle.includes("w")) x1 = Math.min(x2 - 0.008, norm.x);
      if (resizeHandle.includes("e")) x2 = Math.max(x1 + 0.008, norm.x);
      if (resizeHandle.includes("n")) y1 = Math.min(y2 - 0.008, norm.y);
      if (resizeHandle.includes("s")) y2 = Math.max(y1 + 0.008, norm.y);

      const b = boxes[selectedIdx];
      b.w = Math.max(0.008, x2 - x1);
      b.h = Math.max(0.008, y2 - y1);
      b.cx = x1 + b.w / 2;
      b.cy = y1 + b.h / 2;
      dirty = true;
      draw();
      return;
    }

    if (e.target === canvas) draw();
  });

  window.addEventListener("mouseup", () => {
    if (mode === "draw" && drawPreview) {
      const x1 = Math.min(drawPreview.x1, drawPreview.x2);
      const y1 = Math.min(drawPreview.y1, drawPreview.y2);
      const x2 = Math.max(drawPreview.x1, drawPreview.x2);
      const y2 = Math.max(drawPreview.y1, drawPreview.y2);
      const w = x2 - x1;
      const h = y2 - y1;
      drawPreview = null;
      if (w > 0.01 && h > 0.01) {
        pushHistory();
        boxes.push({ class_id: activeClassId, cx: x1 + w / 2, cy: y1 + h / 2, w, h });
        selectedIdx = boxes.length - 1;
        dirty = true;
      }
      renderAll();
    }
    mode = null;
    resizeHandle = null;
    canvas.style.cursor = spacePressed ? "grab" : "crosshair";
  });

  canvas.addEventListener(
    "wheel",
    (e) => {
      if (!imgLoaded) return;
      e.preventDefault();
      const pos = getCanvasPos(e);
      const factor = e.deltaY < 0 ? 1.15 : 1 / 1.15;
      const nextScale = Math.max(0.5, Math.min(8, view.scale * factor));
      const ratio = nextScale / view.scale;
      view.offsetX = pos.x - (pos.x - view.offsetX) * ratio;
      view.offsetY = pos.y - (pos.y - view.offsetY) * ratio;
      view.scale = nextScale;
      draw();
    },
    { passive: false }
  );

  // --- Teclado ---
  window.addEventListener("keydown", (e) => {
    if (e.target.tagName === "INPUT" || e.target.tagName === "SELECT") return;

    if (e.code === "Space") {
      spacePressed = true;
      canvas.style.cursor = "grab";
      return;
    }

    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "z") {
      e.preventDefault();
      undo();
      return;
    }

    if (e.key === "1") return selectClass(0);
    if (e.key === "2") return selectClass(1);
    if (e.key === "5" || e.key === "3") return selectClass(2);
    if (e.key === "0" || e.key === "4") return selectClass(3);

    if (e.key === "Enter") {
      e.preventDefault();
      saveAndNext();
      return;
    }
    if (e.key === "ArrowRight") {
      e.preventDefault();
      stepImage(1);
      return;
    }
    if (e.key === "ArrowLeft") {
      e.preventDefault();
      stepImage(-1);
      return;
    }
    if (e.key === "Delete" || e.key === "Backspace") {
      if (selectedIdx >= 0) {
        e.preventDefault();
        pushHistory();
        boxes.splice(selectedIdx, 1);
        selectedIdx = Math.min(selectedIdx, boxes.length - 1);
        dirty = true;
        renderAll();
      }
      return;
    }
    if (e.key.toLowerCase() === "s") {
      e.preventDefault();
      suggestCurrent();
      return;
    }
    if (e.key.toLowerCase() === "r") {
      fitImageToCanvas();
      draw();
    }
  });

  window.addEventListener("keyup", (e) => {
    if (e.code === "Space") {
      spacePressed = false;
      canvas.style.cursor = "crosshair";
    }
  });

  window.addEventListener("resize", resizeCanvas);

  // --- Botones ---
  document.getElementById("btn-suggest").onclick = suggestCurrent;
  document.getElementById("btn-undo").onclick = undo;
  document.getElementById("btn-clear").onclick = () => {
    if (!boxes.length) return;
    pushHistory();
    boxes = [];
    selectedIdx = -1;
    dirty = true;
    renderAll();
  };
  document.getElementById("btn-reset-zoom").onclick = () => {
    fitImageToCanvas();
    draw();
  };
  document.getElementById("btn-prev").onclick = () => stepImage(-1);
  document.getElementById("btn-next").onclick = () => stepImage(1);
  document.getElementById("btn-save-next").onclick = saveAndNext;

  document.getElementById("folder-select").onchange = (e) => {
    currentFolder = e.target.value;
    applyFilters();
    if (filteredImages.length && !filteredImages.some((i) => i.rel_path === currentRelPath)) {
      openImage(filteredImages[0].rel_path);
    }
  };

  document.querySelectorAll(".tab").forEach((tab) => {
    tab.onclick = () => {
      document.querySelectorAll(".tab").forEach((t) => t.classList.remove("active"));
      tab.classList.add("active");
      currentFilter = tab.dataset.filter;
      applyFilters();
    };
  });

  document.getElementById("btn-propose-singles").onclick = async () => {
    const btn = document.getElementById("btn-propose-singles");
    btn.disabled = true;
    try {
      const res = await fetch("/api/propose_singles", { method: "POST" });
      const data = await res.json();
      toast(`✨ ${data.proposed_count} fotos individuales pre-etiquetadas. Revísalas con Enter.`);
      await refreshImageIndex(true);
      if (currentRelPath) await openImage(currentRelPath);
    } finally {
      btn.disabled = false;
    }
  };

  let pollTimer = null;
  async function pollAutolabel() {
    const res = await fetch("/api/autolabel/status");
    const st = await res.json();
    const banner = document.getElementById("autolabel-banner");
    const msgEl = document.getElementById("autolabel-msg");
    const pctEl = document.getElementById("autolabel-pct");
    const fillEl = document.getElementById("autolabel-fill");

    if (st.running || st.stage === "done" || st.stage === "error") {
      banner.classList.remove("hidden");
      msgEl.textContent = st.message;
      pctEl.textContent = `${st.progress || 0}%`;
      fillEl.style.width = `${st.progress || 0}%`;
    }

    if (!st.running) {
      clearInterval(pollTimer);
      pollTimer = null;
      document.getElementById("btn-autolabel").disabled = false;
      if (st.stage === "done") {
        await refreshImageIndex(true);
        if (currentRelPath) await openImage(currentRelPath);
      }
    }
  }

  document.getElementById("btn-autolabel").onclick = async () => {
    const verifiedCount = allImages.filter((i) => i.verified).length;
    if (verifiedCount < 20) {
      toast(`Verifica primero al menos 20 fotos (llevas ${verifiedCount}). Recomendado: ~55 (43 individuales + ~15 conjuntos).`, 4000);
      return;
    }
    if (!confirm(`Se entrenará un YOLO11n auxiliar con tus ${verifiedCount} fotos verificadas y se pre-etiquetarán las pendientes. ¿Continuar?`)) {
      return;
    }
    document.getElementById("btn-autolabel").disabled = true;
    const res = await fetch("/api/autolabel/start", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ epochs: 40, conf: 0.25 }),
    });
    if (!res.ok) {
      const err = await res.json();
      toast(err.detail || "No se pudo iniciar auto-etiquetado", 3500);
      document.getElementById("btn-autolabel").disabled = false;
      return;
    }
    pollAutolabel();
    pollTimer = setInterval(pollAutolabel, 1500);
  };

  // --- Arranque ---
  async function init() {
    const cfgRes = await fetch("/api/config");
    config = await cfgRes.json();
    const badge = document.getElementById("gpu-badge");
    if (config.cuda_available) {
      badge.textContent = `⚡ ${config.gpu_name} (CUDA)`;
      badge.classList.add("cuda");
    } else {
      badge.textContent = "CPU (sin CUDA)";
    }
    renderClassPicker();
    await refreshImageIndex(false);
    resizeCanvas();
  }

  init();
})();
