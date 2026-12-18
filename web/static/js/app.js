/* AI-Based Camouflage Detection — Tactical Operator Dashboard Script */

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
const alertText = $("alertText");

confSlider.addEventListener("input", () => (confVal.textContent = Number(confSlider.value).toFixed(2)));
alphaSlider.addEventListener("input", () => (alphaVal.textContent = Number(alphaSlider.value).toFixed(2)));

// Web Audio API Buzzer Simulation (simulates 5V GPIO buzzer on Phase 1)
let audioCtx = null;
let lastBeepTime = 0;

function playBuzzerAlert() {
  if (!audioAlarmToggle.checked) return;
  const now = Date.now();
  if (now - lastBeepTime < 1500) return;
  lastBeepTime = now;
  try {
    audioCtx = audioCtx || new (window.AudioContext || window.webkitAudioContext)();
    const osc = audioCtx.createOscillator();
    const gain = audioCtx.createGain();
    osc.type = "square";
    osc.frequency.setValueAtTime(880, audioCtx.currentTime);
    gain.gain.setValueAtTime(0.06, audioCtx.currentTime);
    gain.gain.exponentialRampToValueAtTime(0.001, audioCtx.currentTime + 0.22);
    osc.connect(gain);
    gain.connect(audioCtx.destination);
    osc.start();
    osc.stop(audioCtx.currentTime + 0.22);
  } catch (_) {
    // Browser autoplay policy may block until user interaction
  }
}

function setAlertState(detected, count = 0) {
  if (detected) {
    alertBadge.classList.remove("standby");
    alertBadge.classList.add("detected");
    alertText.textContent = `TARGET DETECTED (${count})`;
    playBuzzerAlert();
  } else {
    alertBadge.classList.remove("detected");
    alertBadge.classList.add("standby");
    alertText.textContent = "SYSTEM STANDBY";
  }
}

// Tabs
document.querySelectorAll(".tab").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tab").forEach((b) => b.classList.remove("active"));
    document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
    btn.classList.add("active");
    $(`tab-${btn.dataset.tab}`).classList.add("active");
  });
});

// ========================
// 1. IMAGE INSPECTION
// ========================
let selectedImageFile = null;
const imageInput = $("imageInput");
const chooseImageBtn = $("chooseImageBtn");
const runImageBtn = $("runImageBtn");

chooseImageBtn.addEventListener("click", () => imageInput.click());
imageInput.addEventListener("change", () => {
  if (!imageInput.files.length) return;
  selectedImageFile = imageInput.files[0];
  chooseImageBtn.textContent = selectedImageFile.name.slice(0, 24);
  runImageBtn.disabled = false;
  const url = URL.createObjectURL(selectedImageFile);
  $("imgOriginal").src = url;
  $("imgOriginal").classList.remove("hidden");
  $("imgOriginalPlaceholder").classList.add("hidden");
});

runImageBtn.addEventListener("click", async () => {
  if (!selectedImageFile) return;
  runImageBtn.disabled = true;
  runImageBtn.textContent = "Analyzing...";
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
    $("mImgMode").textContent = data.mode.toUpperCase();

    renderDetectionRows(data.detections);
    setAlertState(data.alert_triggered, data.target_count);
    refreshLogs();
  } catch (err) {
    alert("Error: " + err.message);
  } finally {
    runImageBtn.disabled = false;
    runImageBtn.textContent = "Run Detection";
  }
});

function renderDetectionRows(detections) {
  const box = $("imgDetectionsBox");
  const tbody = $("imgDetectionsBody");
  if (!detections || !detections.length) {
    box.classList.add("hidden");
    return;
  }
  box.classList.remove("hidden");
  tbody.innerHTML = detections
    .map(
      (d) => `
      <tr>
        <td><strong>${d.label.toUpperCase()}</strong></td>
        <td>${Math.round(d.confidence * 100)}%</td>
        <td>${Math.round(d.camouflage_score * 100)}%</td>
        <td><span class="pill ${d.is_camouflaged ? "camo" : "ok"}">${
          d.is_camouflaged ? "CAMOUFLAGED" : "VISIBLE"
        }</span></td>
        <td>${d.source.toUpperCase()}</td>
        <td><code>[${d.bbox.join(", ")}]</code></td>
      </tr>`
    )
    .join("");
}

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
  $("runFusionBtn").textContent = "Fusing...";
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
    $("mFusSource").textContent = data.using_real_thermal ? "REAL THERMAL IR" : "SIMULATED IR";
    $("mFusMs").textContent = `${data.inference_ms} ms`;
    $("mFusFps").textContent = `${data.fps} FPS`;

    setAlertState(data.alert_triggered, data.target_count);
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
    $("mVidFrames").textContent = data.processed_frames;
    $("mVidAlerts").textContent = data.alert_frames;
    $("mVidTotal").textContent = data.total_detections;
    $("mVidFps").textContent = `${data.avg_fps} FPS`;

    if (data.preview_frame) {
      $("vidPreview").src = data.preview_frame;
      $("vidPreview").classList.remove("hidden");
      $("vidPreviewPlaceholder").classList.add("hidden");
    }

    $("vidOutputArea").innerHTML = `
      <p><strong>Classes Detected:</strong> ${
        data.detected_classes.length ? data.detected_classes.join(", ") : "None"
      }</p>
      <a class="btn btn-primary" href="${data.video_url}" download>Download Annotated MP4</a>
    `;

    setAlertState(data.total_detections > 0, data.total_detections);
    refreshLogs();
  } catch (err) {
    alert("Error: " + err.message);
  } finally {
    $("videoProgress").classList.add("hidden");
    $("runVideoBtn").disabled = false;
  }
});

// ========================
// 4. LIVE WEBCAM FEED
// ========================
let camStream = null;
let camRunning = false;
const webcamVideo = $("webcamVideo");
const webcamCanvas = $("webcamCanvas");

$("startCamBtn").addEventListener("click", async () => {
  try {
    camStream = await navigator.mediaDevices.getUserMedia({ video: { width: 640, height: 480 } });
    webcamVideo.srcObject = camStream;
    webcamVideo.classList.remove("hidden");
    $("camRawPlaceholder").classList.add("hidden");
    $("startCamBtn").disabled = true;
    $("stopCamBtn").disabled = false;
    $("mCamState").textContent = "LIVE";
    camRunning = true;
    processWebcamLoop();
  } catch (err) {
    alert("Could not access webcam: " + err.message);
  }
});

$("stopCamBtn").addEventListener("click", () => {
  camRunning = false;
  if (camStream) {
    camStream.getTracks().forEach((t) => t.stop());
    camStream = null;
  }
  webcamVideo.classList.add("hidden");
  $("camRawPlaceholder").classList.remove("hidden");
  $("startCamBtn").disabled = false;
  $("stopCamBtn").disabled = true;
  $("mCamState").textContent = "STOPPED";
  setAlertState(false);
});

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
          setAlertState(data.alert_triggered, data.target_count);
          if (data.alert_triggered) refreshLogs();
        }
      } catch (_) {
        // Ignore transient frame drop
      }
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
      tbody.innerHTML = '<tr><td colspan="6" class="muted center">No detections logged yet.</td></tr>';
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
    $("hwModePill").textContent = data.mode.toUpperCase();
    $("hardwareTableBody").innerHTML = data.components
      .map(
        (c) => `
        <tr>
          <td><strong>${c.name}</strong></td>
          <td>${c.spec}</td>
          <td><code>${c.interface}</code></td>
          <td><span class="pill ${c.status.includes("ONLINE") || c.status.includes("READY") ? "ok" : ""}">${c.status}</span></td>
        </tr>`
      )
      .join("");
  } catch (_) {}
}

$("clearLogsBtn").addEventListener("click", async () => {
  await fetch("/api/logs", { method: "DELETE" });
  refreshLogs();
});

// Initial load
refreshLogs();
refreshHardwareStatus();
