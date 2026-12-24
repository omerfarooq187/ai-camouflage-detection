/* AI-Based Camouflage Detection — Dashboard Client Script */

const $ = (id) => document.getElementById(id);

// Global controls
const confSlider = $("confSlider");
const confVal = $("confVal");
const alphaSlider = $("alphaSlider");
const alphaVal = $("alphaVal");
const enhanceToggle = $("enhanceToggle");
const priorityToggle = $("priorityToggle");
const audioAlarmToggle = $("audioAlarmToggle");
const alertBadge = $("alertBadge");

confSlider.addEventListener("input", () => (confVal.textContent = Number(confSlider.value).toFixed(2)));
alphaSlider.addEventListener("input", () => (alphaVal.textContent = Number(alphaSlider.value).toFixed(2)));

// Short audio beep using Web Audio API (software simulation of 5V GPIO buzzer)
let audioCtx = null;
let lastBeepTime = 0;

function playBeep() {
  if (!audioAlarmToggle.checked) return;
  const now = Date.now();
  if (now - lastBeepTime < 1500) return;
  lastBeepTime = now;
  try {
    audioCtx = audioCtx || new (window.AudioContext || window.webkitAudioContext)();
    const osc = audioCtx.createOscillator();
    const gain = audioCtx.createGain();
    osc.type = "sine";
    osc.frequency.setValueAtTime(880, audioCtx.currentTime);
    gain.gain.setValueAtTime(0.06, audioCtx.currentTime);
    gain.gain.exponentialRampToValueAtTime(0.001, audioCtx.currentTime + 0.2);
    osc.connect(gain);
    gain.connect(audioCtx.destination);
    osc.start();
    osc.stop(audioCtx.currentTime + 0.2);
  } catch (_) {}
}

function setStatus(detected, count = 0) {
  if (detected) {
    alertBadge.className = "status-badge detected";
    alertBadge.textContent = `Detected (${count})`;
    playBeep();
  } else {
    alertBadge.className = "status-badge idle";
    alertBadge.textContent = "Idle";
  }
}

function renderDetectionsTable(boxId, tbodyId, detections) {
  const box = $(boxId);
  const tbody = $(tbodyId);
  if (!detections || !detections.length) {
    box.classList.add("hidden");
    return;
  }
  box.classList.remove("hidden");
  tbody.innerHTML = detections
    .map(
      (d) => `
      <tr>
        <td><strong>${d.label}</strong></td>
        <td>${Math.round(d.confidence * 100)}%</td>
        <td>${Math.round(d.camouflage_score * 100)}%</td>
        <td><span class="tag ${d.is_camouflaged ? "camo" : "ok"}">${
          d.is_camouflaged ? "Camouflaged" : "Visible"
        }</span></td>
        <td>${d.source}</td>
        <td><code>[${d.bbox.join(", ")}]</code></td>
      </tr>`
    )
    .join("");
}

// Tabs (also stop webcam automatically when leaving Webcam tab)
document.querySelectorAll(".tab").forEach((btn) => {
  btn.addEventListener("click", () => {
    if (btn.dataset.tab !== "webcam" && camRunning) {
      stopWebcam();
    }
    document.querySelectorAll(".tab").forEach((b) => b.classList.remove("active"));
    document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
    btn.classList.add("active");
    $(`tab-${btn.dataset.tab}`).classList.add("active");
  });
});

// ========================
// 1. IMAGE DETECTION
// ========================
let selectedImageFile = null;
const imageInput = $("imageInput");
const chooseImageBtn = $("chooseImageBtn");
const runImageBtn = $("runImageBtn");

chooseImageBtn.addEventListener("click", () => imageInput.click());
imageInput.addEventListener("change", () => {
  if (!imageInput.files.length) return;
  selectedImageFile = imageInput.files[0];
  chooseImageBtn.textContent = selectedImageFile.name.slice(0, 22);
  runImageBtn.disabled = false;
  $("imgOriginal").src = URL.createObjectURL(selectedImageFile);
  $("imgOriginal").classList.remove("hidden");
  $("imgOriginalPlaceholder").classList.add("hidden");
});

runImageBtn.addEventListener("click", async () => {
  if (!selectedImageFile) return;
  runImageBtn.disabled = true;
  runImageBtn.textContent = "Running...";
  try {
    const fd = new FormData();
    fd.append("file", selectedImageFile);
    fd.append("conf", confSlider.value);
    fd.append("enhance", enhanceToggle.checked);
    fd.append("enable_fusion", $("imgSimThermalToggle").checked);
    fd.append("fusion_alpha", alphaSlider.value);
    fd.append("filter_priority", priorityToggle.checked);

    const resp = await fetch("/api/detect/image", { method: "POST", body: fd });
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.detail || "Detection failed");

    $("imgOriginal").src = data.original_image;
    $("imgAnnotated").src = data.annotated_image;
    $("imgTexture").src = data.texture_map;

    ["imgOriginal", "imgAnnotated", "imgTexture"].forEach((id) => $(id).classList.remove("hidden"));
    ["imgOriginalPlaceholder", "imgAnnotatedPlaceholder", "imgTexturePlaceholder"].forEach((id) =>
      $(id).classList.add("hidden")
    );

    $("imgMetrics").classList.remove("hidden");
    $("mImgTargets").textContent = data.target_count;
    $("mImgMs").textContent = `${data.inference_ms} ms`;
    $("mImgFps").textContent = `${data.fps} FPS`;
    $("mImgMode").textContent = data.mode;

    renderDetectionsTable("imgDetectionsBox", "imgDetectionsBody", data.detections);
    setStatus(data.alert_triggered, data.target_count);
    refreshLogs();
  } catch (err) {
    alert("Error: " + err.message);
  } finally {
    runImageBtn.disabled = false;
    runImageBtn.textContent = "Run Detection";
  }
});

// ========================
// 2. RGB + THERMAL FUSION
// ========================
let fusionRgbFile = null;
let fusionThermalFile = null;

$("chooseFusionRgbBtn").addEventListener("click", () => $("fusionRgbInput").click());
$("chooseFusionThermalBtn").addEventListener("click", () => $("fusionThermalInput").click());

$("fusionRgbInput").addEventListener("change", () => {
  if (!$("fusionRgbInput").files.length) return;
  fusionRgbFile = $("fusionRgbInput").files[0];
  $("chooseFusionRgbBtn").textContent = "RGB: " + fusionRgbFile.name.slice(0, 16);
  $("runFusionBtn").disabled = false;
});

$("fusionThermalInput").addEventListener("change", () => {
  if (!$("fusionThermalInput").files.length) return;
  fusionThermalFile = $("fusionThermalInput").files[0];
  $("chooseFusionThermalBtn").textContent = "IR: " + fusionThermalFile.name.slice(0, 16);
});

$("runFusionBtn").addEventListener("click", async () => {
  if (!fusionRgbFile) return;
  $("runFusionBtn").disabled = true;
  $("runFusionBtn").textContent = "Running...";
  try {
    const fd = new FormData();
    fd.append("rgb_file", fusionRgbFile);
    if (fusionThermalFile) fd.append("thermal_file", fusionThermalFile);
    fd.append("conf", confSlider.value);
    fd.append("fusion_alpha", alphaSlider.value);
    fd.append("enhance", enhanceToggle.checked);
    fd.append("filter_priority", priorityToggle.checked);

    const resp = await fetch("/api/detect/fusion", { method: "POST", body: fd });
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.detail || "Fusion failed");

    $("fusRgb").src = data.rgb_image;
    $("fusThermal").src = data.thermal_image;
    $("fusAnnotated").src = data.fused_annotated_image;
    ["fusRgb", "fusThermal", "fusAnnotated"].forEach((id) => $(id).classList.remove("hidden"));
    ["fusRgbPlaceholder", "fusThermalPlaceholder", "fusAnnotatedPlaceholder"].forEach((id) =>
      $(id).classList.add("hidden")
    );

    $("fusionMetrics").classList.remove("hidden");
    $("mFusTargets").textContent = data.target_count;
    $("mFusSource").textContent = data.using_real_thermal ? "Real Thermal File" : "Simulated Thermal";
    $("mFusMs").textContent = `${data.inference_ms} ms`;
    $("mFusFps").textContent = `${data.fps} FPS`;

    renderDetectionsTable("fusionDetectionsBox", "fusionDetectionsBody", data.detections);
    setStatus(data.alert_triggered, data.target_count);
    refreshLogs();
  } catch (err) {
    alert("Error: " + err.message);
  } finally {
    $("runFusionBtn").disabled = false;
    $("runFusionBtn").textContent = "Run Fusion";
  }
});

// ========================
// 3. VIDEO TRACKING
// ========================
let selectedVideoFile = null;
$("chooseVideoBtn").addEventListener("click", () => $("videoInput").click());
$("videoInput").addEventListener("change", () => {
  if (!$("videoInput").files.length) return;
  selectedVideoFile = $("videoInput").files[0];
  $("chooseVideoBtn").textContent = selectedVideoFile.name.slice(0, 22);
  $("runVideoBtn").disabled = false;
});

$("runVideoBtn").addEventListener("click", async () => {
  if (!selectedVideoFile) return;
  $("runVideoBtn").disabled = true;
  $("videoProgress").classList.remove("hidden");
  try {
    const fd = new FormData();
    fd.append("file", selectedVideoFile);
    fd.append("conf", confSlider.value);
    fd.append("enhance", enhanceToggle.checked);
    fd.append("enable_fusion", $("vidThermalToggle").checked);
    fd.append("filter_priority", priorityToggle.checked);

    const resp = await fetch("/api/detect/video", { method: "POST", body: fd });
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.detail || "Video processing failed");

    $("videoMetrics").classList.remove("hidden");
    $("mVidFrames").textContent = data.truncated
      ? `${data.processed_frames} / ${data.total_source_frames} (capped)`
      : data.processed_frames;
    $("mVidAlerts").textContent = data.alert_frames;
    $("mVidTotal").textContent = data.total_detections;
    $("mVidFps").textContent = `${data.avg_fps} FPS`;

    if (data.preview_frame) {
      $("vidPreview").src = data.preview_frame;
      $("vidPreview").classList.remove("hidden");
      $("vidPreviewPlaceholder").classList.add("hidden");
    }

    $("vidOutputArea").innerHTML = `
      <p><strong>Detected Classes:</strong> ${
        data.detected_classes.length ? data.detected_classes.join(", ") : "None"
      }</p>
      <p><strong>Avg Camouflage Score:</strong> ${Math.round((data.avg_camouflage_score || 0) * 100)}%</p>
      <a class="btn btn-primary" href="${data.video_url}" download>Download Annotated MP4</a>
    `;

    setStatus(data.total_detections > 0, data.total_detections);
    refreshLogs();
  } catch (err) {
    alert("Error: " + err.message);
  } finally {
    $("videoProgress").classList.add("hidden");
    $("runVideoBtn").disabled = false;
  }
});

// ========================
// 4. LIVE WEBCAM
// ========================
let camStream = null;
let camRunning = false;
const webcamVideo = $("webcamVideo");
const webcamCanvas = $("webcamCanvas");

function stopWebcam() {
  camRunning = false;
  if (camStream) {
    camStream.getTracks().forEach((t) => t.stop());
    camStream = null;
  }
  webcamVideo.classList.add("hidden");
  $("camRawPlaceholder").classList.remove("hidden");
  $("startCamBtn").disabled = false;
  $("stopCamBtn").disabled = true;
  $("mCamState").textContent = "Off";
  setStatus(false);
}

$("startCamBtn").addEventListener("click", async () => {
  try {
    await fetch("/api/tracker/reset", { method: "POST" }).catch(() => {});
    camStream = await navigator.mediaDevices.getUserMedia({ video: { width: 640, height: 480 } });
    webcamVideo.srcObject = camStream;
    webcamVideo.classList.remove("hidden");
    $("camRawPlaceholder").classList.add("hidden");
    $("startCamBtn").disabled = true;
    $("stopCamBtn").disabled = false;
    $("mCamState").textContent = "Running";
    camRunning = true;
    processWebcamLoop();
  } catch (err) {
    alert("Could not access webcam: " + err.message);
  }
});

$("stopCamBtn").addEventListener("click", stopWebcam);

async function processWebcamLoop() {
  if (!camRunning) return;
  if (webcamVideo.readyState >= 2) {
    webcamCanvas.width = webcamVideo.videoWidth || 640;
    webcamCanvas.height = webcamVideo.videoHeight || 480;
    const ctx = webcamCanvas.getContext("2d");
    ctx.drawImage(webcamVideo, 0, 0);

    const blob = await new Promise((res) => webcamCanvas.toBlob(res, "image/jpeg", 0.78));
    if (blob && camRunning) {
      const fd = new FormData();
      fd.append("file", blob, "frame.jpg");
      fd.append("conf", confSlider.value);
      fd.append("enhance", enhanceToggle.checked);
      fd.append("enable_fusion", $("camThermalToggle").checked);
      fd.append("fusion_alpha", alphaSlider.value);
      fd.append("filter_priority", priorityToggle.checked);

      try {
        const resp = await fetch("/api/detect/frame", { method: "POST", body: fd });
        const data = await resp.json();
        if (resp.ok && camRunning) {
          $("camAnnotated").src = data.annotated_image;
          $("camAnnotated").classList.remove("hidden");
          $("camOutPlaceholder").classList.add("hidden");
          $("mCamTargets").textContent = data.target_count;
          $("mCamMs").textContent = `${data.inference_ms} ms`;
          $("mCamFps").textContent = `${data.fps} FPS`;
          setStatus(data.alert_triggered, data.target_count);
          if (data.logged) refreshLogs();
        }
      } catch (_) {}
    }
  }
  if (camRunning) setTimeout(processWebcamLoop, 180);
}

// ========================
// LOGS & HARDWARE STATUS
// ========================
async function refreshLogs() {
  try {
    const resp = await fetch("/api/logs?limit=25");
    const data = await resp.json();
    const tbody = $("logsTableBody");
    if (!data.logs || !data.logs.length) {
      tbody.innerHTML = '<tr><td colspan="6" class="empty-cell">No detections recorded yet.</td></tr>';
      return;
    }
    tbody.innerHTML = data.logs
      .map(
        (l) => `
        <tr>
          <td>${l.timestamp_utc}</td>
          <td>${l.mode}</td>
          <td><strong>${l.target_count}</strong></td>
          <td>${l.labels}</td>
          <td>${Math.round(l.avg_camouflage_score * 100)}%</td>
          <td>${l.inference_ms} ms</td>
        </tr>`
      )
      .join("");
  } catch (_) {}
}

async function refreshHardwareStatus() {
  try {
    const resp = await fetch("/api/hardware/status");
    const data = await resp.json();
    $("hwModePill").textContent = data.mode;
    $("hardwareTableBody").innerHTML = data.components
      .map(
        (c) => `
        <tr>
          <td><strong>${c.name}</strong></td>
          <td>${c.spec}</td>
          <td><code>${c.interface}</code></td>
          <td><span class="tag ${c.status.includes("ONLINE") || c.status.includes("READY") ? "ok" : ""}">${c.status}</span></td>
        </tr>`
      )
      .join("");
  } catch (_) {}
}

$("clearLogsBtn").addEventListener("click", async () => {
  await fetch("/api/logs", { method: "DELETE" });
  refreshLogs();
});

refreshLogs();
refreshHardwareStatus();
