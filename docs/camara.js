(() => {
  const MAX_SIDE = 640;
  const JPEG_QUALITY = 0.75;
  const MIN_INTERVAL_MS = 90;

  let stream = null;
  let ws = null;
  let running = false;
  let awaitingReply = false;
  let facingMode = "environment";
  let lastSendTs = 0;
  let previewVisible = true;

  const video = document.getElementById("cam-video");
  const canvas = document.getElementById("capture-canvas");
  const ctx = canvas.getContext("2d");

  const elConnLed = document.getElementById("conn-led");
  const elConnLabel = document.getElementById("conn-label");
  const elModelTag = document.getElementById("model-tag");
  const elStatusMsg = document.getElementById("status-msg");
  const elServerInput = document.getElementById("server-url-input");
  const elDrawer = document.getElementById("conn-drawer");
  const elPreview = document.getElementById("preview-strip");
  const btnStart = document.getElementById("btn-start");
  const btnStop = document.getElementById("btn-stop");
  const btnTogglePreview = document.getElementById("btn-toggle-preview");

  function resolveServerBase() {
    const params = new URLSearchParams(location.search);
    const fromQuery = params.get("server");
    if (fromQuery) {
      const clean = fromQuery.trim().replace(/\/+$/, "");
      localStorage.setItem("visor_mxn_server", clean);
      return clean;
    }
    const saved = (localStorage.getItem("visor_mxn_server") || "").trim().replace(/\/+$/, "");
    // Si estamos servidos directo desde FastAPI (local o trycloudflare), usar mismo origen
    if (!location.hostname.endsWith("github.io") && location.protocol.startsWith("http")) {
      return location.origin;
    }
    return saved;
  }

  function toWsUrl(httpBase) {
    const clean = httpBase.trim().replace(/\/+$/, "");
    if (clean.startsWith("https://")) return "wss://" + clean.slice(8) + "/ws/camera";
    if (clean.startsWith("http://")) return "ws://" + clean.slice(7) + "/ws/camera";
    if (clean.startsWith("wss://") || clean.startsWith("ws://")) return clean + "/ws/camera";
    return "wss://" + clean + "/ws/camera";
  }

  function setConnUI(state, label) {
    elConnLed.className = "led " + state;
    elConnLabel.textContent = label;
  }

  function updateResultUI(msg) {
    document.getElementById("m-total").textContent = `$${msg.total_pesos}`;
    const n = msg.total_coins || 0;
    document.getElementById("m-coins").textContent = n === 1 ? "1 MONEDA EN MESA" : `${n} MONEDAS EN MESA`;
    document.getElementById("m-latency").textContent = `${Number(msg.infer_ms || 0).toFixed(1)} ms`;
    if (msg.model_id) {
      elModelTag.textContent = `MODELO: ${msg.model_id.toUpperCase()}`;
    }
    ["1", "2", "5", "10"].forEach((d) => {
      const info = (msg.breakdown && msg.breakdown[d]) || { count: 0, subtotal: 0 };
      document.getElementById(`m-cnt-${d}`).textContent = String(info.count);
      document.getElementById(`m-sub-${d}`).textContent = `$${info.subtotal}`;
      const cell = document.querySelector(`.denom-cell[data-d="${d}"]`);
      if (cell) cell.classList.toggle("active", info.count > 0);
    });
  }

  function sendNextFrame() {
    if (!running || !ws || ws.readyState !== WebSocket.OPEN) return;
    if (awaitingReply || video.readyState < 2) {
      requestAnimationFrame(sendNextFrame);
      return;
    }
    const now = performance.now();
    if (now - lastSendTs < MIN_INTERVAL_MS) {
      requestAnimationFrame(sendNextFrame);
      return;
    }

    const vw = video.videoWidth;
    const vh = video.videoHeight;
    if (!vw || !vh) {
      requestAnimationFrame(sendNextFrame);
      return;
    }

    const scale = Math.min(1, MAX_SIDE / Math.max(vw, vh));
    canvas.width = Math.round(vw * scale);
    canvas.height = Math.round(vh * scale);
    ctx.drawImage(video, 0, 0, canvas.width, canvas.height);

    awaitingReply = true;
    lastSendTs = now;
    canvas.toBlob(
      (blob) => {
        if (!blob || !running || !ws || ws.readyState !== WebSocket.OPEN) {
          awaitingReply = false;
          return;
        }
        blob.arrayBuffer().then((buf) => {
          if (ws && ws.readyState === WebSocket.OPEN) {
            ws.send(buf);
          } else {
            awaitingReply = false;
          }
        });
      },
      "image/jpeg",
      JPEG_QUALITY
    );
  }

  async function startCameraStream() {
    const base = elServerInput.value.trim() || resolveServerBase();
    if (!base) {
      elDrawer.classList.remove("hidden");
      elStatusMsg.textContent = "Configura primero la URL HTTPS del servidor de tu laptop.";
      return;
    }

    try {
      if (stream) {
        stream.getTracks().forEach((t) => t.stop());
      }
      stream = await navigator.mediaDevices.getUserMedia({
        video: {
          facingMode: { ideal: facingMode },
          width: { ideal: 1280 },
          height: { ideal: 720 },
        },
        audio: false,
      });
      video.srcObject = stream;
      await video.play();
    } catch (err) {
      elStatusMsg.textContent = "No se pudo abrir la camara (requiere HTTPS y permiso del navegador): " + err.message;
      return;
    }

    setConnUI("warn", "CONECTANDO");
    elStatusMsg.textContent = "Conectando con tu laptop (RTX 4060)...";
    const wsUrl = toWsUrl(base);

    ws = new WebSocket(wsUrl);
    ws.onopen = () => {
      running = true;
      awaitingReply = false;
      setConnUI("on", "EN LINEA");
      btnStart.classList.add("hidden");
      btnStop.classList.remove("hidden");
      elStatusMsg.textContent = "Transmitiendo en tiempo real. Contornos activos en el monitor de la PC.";
      requestAnimationFrame(sendNextFrame);
    };

    ws.onmessage = (ev) => {
      const msg = JSON.parse(ev.data);
      if (msg.type === "result") {
        updateResultUI(msg);
        awaitingReply = false;
        if (running) requestAnimationFrame(sendNextFrame);
      }
    };

    ws.onerror = () => {
      setConnUI("err", "ERROR RED");
      elStatusMsg.textContent = "No se logro conectar al servidor. Verifica que la laptop y el tunel esten encendidos.";
    };

    ws.onclose = () => {
      awaitingReply = false;
      if (running) {
        stopCameraStream("Conexion cerrada por el servidor.");
      } else {
        setConnUI("", "DESCONECTADO");
      }
    };
  }

  function stopCameraStream(reason = "Transmision detenida.") {
    running = false;
    awaitingReply = false;
    if (ws) {
      try { ws.close(); } catch (_) {}
      ws = null;
    }
    if (stream) {
      stream.getTracks().forEach((t) => t.stop());
      stream = null;
    }
    video.srcObject = null;
    btnStart.classList.remove("hidden");
    btnStop.classList.add("hidden");
    setConnUI("", "DESCONECTADO");
    elStatusMsg.textContent = reason;
  }

  // Inicializacion
  const initialBase = resolveServerBase();
  elServerInput.value = initialBase;
  if (location.hostname.endsWith("github.io") && !initialBase) {
    elDrawer.classList.remove("hidden");
  }

  document.getElementById("btn-toggle-cfg").onclick = () => elDrawer.classList.toggle("hidden");

  document.getElementById("btn-save-server").onclick = () => {
    const clean = elServerInput.value.trim().replace(/\/+$/, "");
    localStorage.setItem("visor_mxn_server", clean);
    elDrawer.classList.add("hidden");
    elStatusMsg.textContent = clean ? `Servidor configurado: ${clean}` : "Servidor limpiado.";
  };

  btnStart.onclick = startCameraStream;
  btnStop.onclick = () => stopCameraStream();

  document.getElementById("btn-flip").onclick = async () => {
    facingMode = facingMode === "environment" ? "user" : "environment";
    if (running) {
      stopCameraStream("Cambiando lente...");
      await startCameraStream();
    }
  };

  btnTogglePreview.onclick = () => {
    previewVisible = !previewVisible;
    elPreview.classList.toggle("hidden", !previewVisible);
    btnTogglePreview.lastChild.textContent = previewVisible ? " OCULTAR ENCUADRE" : " MOSTRAR ENCUADRE";
  };
})();
