(() => {
  const DENOM_COLORS = { 1: "#38bdf8", 2: "#34d399", 5: "#fbbf24", 10: "#c084fc" };

  let ws = null;
  let frameTimes = [];

  const elGpu = document.getElementById("gpu-label");
  const elWsLed = document.getElementById("ws-led");
  const elWsState = document.getElementById("ws-state");
  const elCamLed = document.getElementById("cam-led");
  const elCamState = document.getElementById("cam-state");
  const elLatency = document.getElementById("latency-readout");
  const elFps = document.getElementById("fps-readout");
  const elModelSelect = document.getElementById("model-select");
  const elLiveFrame = document.getElementById("live-frame");
  const elEmptyState = document.getElementById("empty-state");
  const elConfSlider = document.getElementById("conf-slider");
  const elConfVal = document.getElementById("conf-val");
  const elChkSmooth = document.getElementById("chk-smooth");
  const elChkAgnostic = document.getElementById("chk-agnostic");
  const elSmoothBadge = document.getElementById("smooth-badge");
  const elTunnelInput = document.getElementById("input-tunnel-url");
  const elGhInput = document.getElementById("input-gh-url");
  const elQrImg = document.getElementById("qr-img");
  const elQrCaption = document.getElementById("qr-caption");
  const elMobileUrlText = document.getElementById("mobile-url-text");

  // Cargar URL fija de GitHub Pages guardada localmente si existe
  elGhInput.value = localStorage.getItem("visor_mxn_gh_pages") || "";

  function updateMobileLinkUI(tunnelUrl) {
    const cleanTunnel = (tunnelUrl || elTunnelInput.value || "").trim().replace(/\/+$/, "");
    const cleanGh = (elGhInput.value || "").trim().replace(/\/+$/, "");

    let targetUrl = "";
    if (cleanGh && cleanTunnel) {
      targetUrl = `${cleanGh}/?server=${encodeURIComponent(cleanTunnel)}`;
    } else if (cleanTunnel) {
      targetUrl = `${cleanTunnel}/camara`;
    } else if (cleanGh) {
      targetUrl = cleanGh;
    }

    if (targetUrl) {
      elMobileUrlText.textContent = targetUrl;
      elQrCaption.textContent = "Escanea desde tu telefono para transmitir directo a esta PC:";
      elQrImg.src = `https://api.qrserver.com/v1/create-qr-code/?size=160x160&margin=6&data=${encodeURIComponent(targetUrl)}`;
      elQrImg.style.display = "block";
    } else {
      elMobileUrlText.textContent = "";
      elQrCaption.textContent = "Inicia el tunel HTTPS o pega la URL del tunel para generar el QR.";
      elQrImg.style.display = "none";
    }
  }

  function applyEngineStatus(engine, cameraConnected) {
    if (!engine) return;
    elGpu.textContent = `${engine.gpu_name} // ${engine.device}`;
    elCamLed.className = "led " + (cameraConnected ? "on" : "warn");
    elCamState.textContent = cameraConnected ? "EN LINEA" : "EN ESPERA";

    elConfSlider.value = engine.conf_thr;
    elConfVal.textContent = Number(engine.conf_thr).toFixed(2);
    elChkSmooth.checked = Boolean(engine.smoothing_enabled);
    elChkAgnostic.checked = Boolean(engine.agnostic_nms);
    elSmoothBadge.textContent = engine.smoothing_enabled ? "SUAVIZADO: ON" : "SUAVIZADO: OFF";

    // Poblar selector de modelos
    elModelSelect.innerHTML = "";
    (engine.models || []).forEach((m) => {
      const opt = document.createElement("option");
      opt.value = m.id;
      opt.disabled = !m.available;
      opt.textContent = m.available ? m.name : `${m.name} [ENTRENANDO...]`;
      if (m.active) opt.selected = true;
      elModelSelect.appendChild(opt);
    });

    if (engine.tunnel_url && !elTunnelInput.value) {
      elTunnelInput.value = engine.tunnel_url;
    }
    if (engine.github_pages_url && !elGhInput.value) {
      elGhInput.value = engine.github_pages_url;
    }
    updateMobileLinkUI(engine.tunnel_url || elTunnelInput.value);
  }

  function renderResult(result, annotatedJpg) {
    if (annotatedJpg) {
      elLiveFrame.src = "data:image/jpeg;base64," + annotatedJpg;
      elLiveFrame.style.display = "block";
      elEmptyState.style.display = "none";
    }

    const now = performance.now();
    frameTimes.push(now);
    frameTimes = frameTimes.filter((t) => now - t <= 2000);
    const fps = frameTimes.length >= 2
      ? ((frameTimes.length - 1) * 1000) / (frameTimes[frameTimes.length - 1] - frameTimes[0])
      : 0;
    elFps.textContent = `${fps.toFixed(1)} FPS`;
    elLatency.textContent = `${Number(result.infer_ms || 0).toFixed(1)} ms`;

    document.getElementById("total-pesos").textContent = `$${result.total_pesos}`;
    document.getElementById("total-coins").textContent = String(result.total_coins);

    ["1", "2", "5", "10"].forEach((d) => {
      const info = (result.breakdown && result.breakdown[d]) || { count: 0, subtotal: 0 };
      document.getElementById(`cnt-${d}`).textContent = String(info.count);
      document.getElementById(`sub-${d}`).textContent = `$${info.subtotal}`;
      const cell = document.querySelector(`.denom-cell[data-d="${d}"]`);
      if (cell) cell.classList.toggle("active", info.count > 0);
    });

    const dets = result.detections || [];
    document.getElementById("det-count-lbl").textContent = `${dets.length} OBJ`;
    const list = document.getElementById("det-list");
    if (!dets.length) {
      list.innerHTML = '<div class="hint-text">Sin monedas detectadas en este cuadro.</div>';
      return;
    }
    list.innerHTML = dets
      .map((d) => {
        const pct = Math.round((d.confidence || 0) * 100);
        const col = DENOM_COLORS[d.value] || "#38bdf8";
        return `
          <div class="det-row">
            <strong style="color:${col}">${d.label}</strong>
            <div class="det-bar-track"><div class="det-bar-fill" style="width:${pct}%;background:${col}"></div></div>
            <span style="text-align:right">${pct}%</span>
          </div>`;
      })
      .join("");
  }

  async function postSettings(body) {
    const res = await fetch("/api/settings", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    if (res.ok) {
      const data = await res.json();
      applyEngineStatus(data.engine, elCamState.textContent === "EN LINEA");
    }
  }

  function connectWS() {
    const proto = location.protocol === "https:" ? "wss:" : "ws:";
    ws = new WebSocket(`${proto}//${location.host}/ws/monitor`);

    ws.onopen = () => {
      elWsLed.className = "led on";
      elWsState.textContent = "CONECTADO";
    };

    ws.onmessage = (ev) => {
      const msg = JSON.parse(ev.data);
      if (msg.type === "status") {
        applyEngineStatus(msg.engine, msg.camera_connected);
      } else if (msg.type === "frame") {
        renderResult(msg.result, msg.annotated_jpg);
      }
    };

    ws.onclose = () => {
      elWsLed.className = "led err";
      elWsState.textContent = "RECONECTANDO";
      setTimeout(connectWS, 1500);
    };
  }

  // Eventos UI
  elModelSelect.onchange = () => postSettings({ model_id: elModelSelect.value });

  document.getElementById("btn-refresh-models").onclick = async () => {
    const res = await fetch("/api/status");
    const data = await res.json();
    applyEngineStatus(data.engine, data.camera_connected);
  };

  elConfSlider.oninput = () => {
    elConfVal.textContent = Number(elConfSlider.value).toFixed(2);
  };
  elConfSlider.onchange = () => postSettings({ conf_thr: parseFloat(elConfSlider.value) });
  elChkSmooth.onchange = () => postSettings({ smoothing_enabled: elChkSmooth.checked });
  elChkAgnostic.onchange = () => postSettings({ agnostic_nms: elChkAgnostic.checked });

  document.getElementById("btn-save-link").onclick = () => {
    localStorage.setItem("visor_mxn_gh_pages", elGhInput.value.trim());
    postSettings({
      tunnel_url: elTunnelInput.value.trim(),
      github_pages_url: elGhInput.value.trim(),
    });
    updateMobileLinkUI(elTunnelInput.value);
  };

  document.getElementById("btn-copy-mobile").onclick = async () => {
    const url = elMobileUrlText.textContent.trim();
    if (!url) return;
    try {
      await navigator.clipboard.writeText(url);
      document.getElementById("btn-copy-mobile").textContent = "COPIADO";
      setTimeout(() => (document.getElementById("btn-copy-mobile").textContent = "COPIAR"), 1500);
    } catch (_) {}
  };

  // Prueba directa de imagen local desde la PC
  const fileInput = document.getElementById("file-test-input");
  document.getElementById("btn-test-image").onclick = () => fileInput.click();
  fileInput.onchange = async () => {
    const file = fileInput.files && fileInput.files[0];
    if (!file) return;
    const fd = new FormData();
    fd.append("file", file);
    const res = await fetch("/api/predict_image", { method: "POST", body: fd });
    if (res.ok) {
      const data = await res.json();
      renderResult(data.result, data.annotated_jpg);
    }
    fileInput.value = "";
  };

  connectWS();
})();
