import { FINGERS, computeFingerStates } from "./finger-state.js";

const HAND_CONNECTIONS = [
  [0, 1],
  [1, 2],
  [2, 3],
  [3, 4],
  [0, 5],
  [5, 6],
  [6, 7],
  [7, 8],
  [5, 9],
  [9, 10],
  [10, 11],
  [11, 12],
  [9, 13],
  [13, 14],
  [14, 15],
  [15, 16],
  [13, 17],
  [17, 18],
  [18, 19],
  [19, 20],
  [0, 17],
];

const PALM_OUTLINE = [0, 1, 2, 3, 4, 8, 12, 16, 20, 17, 0];

const els = {
  video: document.querySelector("#cameraVideo"),
  nativeStream: document.querySelector("#nativeStream"),
  canvas: document.querySelector("#previewCanvas"),
  start: document.querySelector("#startButton"),
  stop: document.querySelector("#stopButton"),
  calibrateOpen: document.querySelector("#calibrateOpenButton"),
  calibrateClosed: document.querySelector("#calibrateClosedButton"),
  record: document.querySelector("#recordButton"),
  source: document.querySelector("#sourceSelect"),
  camera: document.querySelector("#cameraSelect"),
  nativeUrl: document.querySelector("#nativeUrlInput"),
  model: document.querySelector("#modelSelect"),
  sensitivity: document.querySelector("#sensitivityInput"),
  contrast: document.querySelector("#contrastInput"),
  brightness: document.querySelector("#brightnessInput"),
  landmarks: document.querySelector("#landmarksToggle"),
  skeleton: document.querySelector("#skeletonToggle"),
  outline: document.querySelector("#outlineToggle"),
  mirror: document.querySelector("#mirrorToggle"),
  preprocess: document.querySelector("#preprocessToggle"),
  fps: document.querySelector("#fpsValue"),
  confidence: document.querySelector("#confidenceValue"),
  mode: document.querySelector("#modeValue"),
  status: document.querySelector("#statusLine"),
  table: document.querySelector("#fingerTable"),
  debug: document.querySelector("#debugOutput"),
};

const ctx = els.canvas.getContext("2d", { willReadFrequently: true });

let handLandmarker = null;
let running = false;
let stream = null;
let lastFrameTime = performance.now();
let smoothedFps = 0;
let lastNativePoll = 0;
let nativeState = null;
let lastFingerStates = [];
let calibration = loadCalibration();

renderEmptyTable();
ensureDefaultCameraOption();
populateCameras().catch(() => ensureDefaultCameraOption());

els.start.addEventListener("click", start);
els.stop.addEventListener("click", stop);
els.source.addEventListener("change", syncModeControls);
els.model.addEventListener("change", syncModeControls);
els.calibrateOpen.addEventListener("click", () => saveCalibrationPose("open"));
els.calibrateClosed.addEventListener("click", () => saveCalibrationPose("closed"));
els.record.addEventListener("click", recordFrame);
syncModeControls();

async function populateCameras() {
  const previousCamera = els.camera.value;
  els.camera.innerHTML = "";
  addCameraOption("", "Default camera");

  if (!navigator.mediaDevices?.enumerateDevices) {
    return;
  }

  try {
    const devices = await navigator.mediaDevices.enumerateDevices();
    const cameras = devices.filter((device) => device.kind === "videoinput");

    if (cameras.length === 0) {
      return;
    }

    els.camera.innerHTML = "";
    addCameraOption("", "Default camera");
    cameras.forEach((camera, index) => {
      addCameraOption(camera.deviceId, camera.label || `Camera ${index + 1}`);
    });

    if ([...els.camera.options].some((option) => option.value === previousCamera)) {
      els.camera.value = previousCamera;
    }
  } catch {
    ensureDefaultCameraOption();
  }
}

function addCameraOption(value, label) {
  const option = document.createElement("option");
  option.value = value;
  option.textContent = label;
  els.camera.append(option);
}

function ensureDefaultCameraOption() {
  if (els.camera.options.length === 0) {
    addCameraOption("", "Default camera");
  }
}

async function start() {
  stop();
  running = true;
  els.start.disabled = true;
  els.stop.disabled = false;
  setStatus("Starting capture");

  try {
    if (els.source.value === "browser") {
      await startBrowserCamera();
      await loadHandLandmarker();
    } else {
      startNativeStream();
    }

    lastFrameTime = performance.now();
    requestAnimationFrame(loop);
  } catch (error) {
    stop(error.message || String(error));
  }
}

function stop(statusMessage = "Stopped") {
  running = false;
  els.start.disabled = false;
  els.stop.disabled = true;

  if (stream) {
    stream.getTracks().forEach((track) => track.stop());
    stream = null;
  }

  els.video.srcObject = null;
  els.nativeStream.removeAttribute("src");
  setStatus(statusMessage);
}

async function startBrowserCamera() {
  const constraints = {
    video: {
      deviceId: els.camera.value ? { exact: els.camera.value } : undefined,
      width: { ideal: 960 },
      height: { ideal: 540 },
      frameRate: { ideal: 30, max: 60 },
    },
    audio: false,
  };

  stream = await navigator.mediaDevices.getUserMedia(constraints);
  els.video.srcObject = stream;
  await els.video.play();
  await populateCameras();
  els.mode.textContent = "Browser";
  setStatus("Browser camera active");
}

function startNativeStream() {
  const url = new URL(els.nativeUrl.value);
  els.nativeStream.src = `${url.href}${url.search ? "&" : "?"}t=${Date.now()}`;
  els.mode.textContent = "Native";
  setStatus("Native stream active");
}

async function loadHandLandmarker() {
  if (handLandmarker || els.model.value !== "mediapipe") {
    return;
  }

  setStatus("Loading MediaPipe");
  const { FilesetResolver, HandLandmarker } = await import(
    "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.20"
  );
  const vision = await FilesetResolver.forVisionTasks(
    "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.20/wasm",
  );

  handLandmarker = await HandLandmarker.createFromOptions(vision, {
    baseOptions: {
      modelAssetPath:
        "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
      delegate: "GPU",
    },
    runningMode: "VIDEO",
    numHands: 1,
    minHandDetectionConfidence: 0.45,
    minHandPresenceConfidence: 0.45,
    minTrackingConfidence: 0.45,
  });
}

async function loop(now) {
  if (!running) {
    return;
  }

  updateFps(now);
  drawCurrentFrame();

  if (els.source.value === "browser" && els.model.value === "mediapipe" && handLandmarker) {
    const results = handLandmarker.detectForVideo(els.canvas, now);
    handleMediaPipeResults(results);
  } else if (els.source.value === "native") {
    await maybePollNativeState(now);
    handleNativeResults(nativeState);
  }

  requestAnimationFrame(loop);
}

function drawCurrentFrame() {
  const source = els.source.value === "browser" ? els.video : els.nativeStream;
  const width = source.videoWidth || source.naturalWidth || 960;
  const height = source.videoHeight || source.naturalHeight || 540;

  if (els.canvas.width !== width || els.canvas.height !== height) {
    els.canvas.width = width;
    els.canvas.height = height;
  }

  ctx.save();
  ctx.clearRect(0, 0, width, height);
  ctx.filter = els.preprocess.checked
    ? `grayscale(1) contrast(${Number(els.contrast.value)}%) brightness(${Number(els.brightness.value)}%)`
    : "none";

  if (els.mirror.checked) {
    ctx.translate(width, 0);
    ctx.scale(-1, 1);
  }

  try {
    ctx.drawImage(source, 0, 0, width, height);
  } catch {
    ctx.fillStyle = "#08090b";
    ctx.fillRect(0, 0, width, height);
  }

  ctx.restore();
  ctx.filter = "none";
}

function handleMediaPipeResults(results) {
  const landmarks = results.landmarks?.[0] || null;
  const worldLandmarks = results.worldLandmarks?.[0] || null;
  const handedness = results.handednesses?.[0]?.[0] || null;

  if (!landmarks) {
    lastFingerStates = emptyFingerStates("unknown");
    els.confidence.textContent = "--";
    updateFingerTable(lastFingerStates);
    updateDebug({ source: "mediapipe", hand: false });
    return;
  }

  const states = computeFingerStates(landmarks, worldLandmarks, {
    sensitivity: Number(els.sensitivity.value) / 100,
    calibration,
  });
  lastFingerStates = states;
  els.confidence.textContent = handedness?.score ? handedness.score.toFixed(2) : "--";

  if (els.outline.checked) {
    drawOutline(landmarks);
  }

  if (els.skeleton.checked) {
    drawSkeleton(landmarks);
  }

  if (els.landmarks.checked) {
    drawLandmarks(landmarks, states);
  }

  updateFingerTable(states);
  updateDebug({
    source: "mediapipe",
    handedness: handedness?.categoryName || "unknown",
    confidence: handedness?.score || null,
    fingers: states,
  });
}

async function maybePollNativeState(now) {
  if (now - lastNativePoll < 90) {
    return;
  }

  lastNativePoll = now;
  const base = new URL(els.nativeUrl.value);
  const stateUrl = `${base.origin}/api/state`;

  try {
    const response = await fetch(stateUrl, { cache: "no-store" });
    nativeState = await response.json();
  } catch (error) {
    nativeState = { ok: false, error: error.message };
  }
}

function handleNativeResults(result) {
  if (!result?.ok) {
    lastFingerStates = emptyFingerStates("unknown");
    els.confidence.textContent = "--";
    updateFingerTable(lastFingerStates);
    updateDebug(result || { ok: false });
    return;
  }

  els.confidence.textContent = result.confidence?.toFixed ? result.confidence.toFixed(2) : "--";

  if (els.outline.checked && result.outline?.length) {
    drawNativePolyline(result.outline, "#45c7b7", true);
  }

  if (els.landmarks.checked && result.fingertips?.length) {
    drawNativePoints(result.fingertips);
  }

  const states = nativeToFingerStates(result);
  lastFingerStates = states;
  updateFingerTable(states);
  updateDebug(result);
}

function saveCalibrationPose(kind) {
  if (!lastFingerStates.length || lastFingerStates.every((finger) => finger.state === "unknown")) {
    setStatus("No hand data for calibration");
    return;
  }

  calibration[kind] = Object.fromEntries(
    lastFingerStates.map((finger) => [finger.name, finger.curl ?? finger.calibratedCurl ?? 0.5]),
  );
  localStorage.setItem("ir-hand-calibration", JSON.stringify(calibration));
  setStatus(`${kind === "open" ? "Open" : "Closed"} pose saved`);
}

function loadCalibration() {
  try {
    return JSON.parse(localStorage.getItem("ir-hand-calibration")) || { open: {}, closed: {} };
  } catch {
    return { open: {}, closed: {} };
  }
}

function nativeToFingerStates(result) {
  const names = ["Thumb", "Index", "Middle", "Ring", "Pinky"];
  const points = result.fingertips || [];

  return names.map((name, index) => {
    const point = points[index] || null;
    return {
      name,
      x: point ? point.x / (result.width || els.canvas.width || 1) : null,
      y: point ? point.y / (result.height || els.canvas.height || 1) : null,
      z: null,
      state: point ? "extended" : result.finger_count === 0 ? "curled" : "unknown",
      curl: point ? 0 : 1,
      tipIndex: null,
    };
  });
}

function drawSkeleton(landmarks) {
  ctx.save();
  ctx.lineWidth = Math.max(2, els.canvas.width / 420);
  ctx.strokeStyle = "#67e0a3";
  HAND_CONNECTIONS.forEach(([a, b]) => {
    drawLine(normalizedToCanvas(landmarks[a]), normalizedToCanvas(landmarks[b]));
  });
  ctx.restore();
}

function drawOutline(landmarks) {
  ctx.save();
  ctx.lineWidth = Math.max(2, els.canvas.width / 480);
  ctx.strokeStyle = "rgba(69, 199, 183, 0.84)";
  ctx.fillStyle = "rgba(69, 199, 183, 0.12)";
  ctx.beginPath();
  PALM_OUTLINE.forEach((index, position) => {
    const point = normalizedToCanvas(landmarks[index]);
    if (position === 0) {
      ctx.moveTo(point.x, point.y);
    } else {
      ctx.lineTo(point.x, point.y);
    }
  });
  ctx.closePath();
  ctx.fill();
  ctx.stroke();
  ctx.restore();
}

function drawLandmarks(landmarks, states) {
  const tipStates = new Map(states.map((finger) => [finger.tipIndex, finger.state]));

  ctx.save();
  landmarks.forEach((landmark, index) => {
    const point = normalizedToCanvas(landmark);
    const state = tipStates.get(index);
    ctx.beginPath();
    ctx.arc(point.x, point.y, state ? 7 : 4, 0, Math.PI * 2);
    ctx.fillStyle =
      state === "extended" ? "#67e0a3" : state === "curled" ? "#f2b75e" : "#edf2f4";
    ctx.fill();
    ctx.strokeStyle = "rgba(0, 0, 0, 0.6)";
    ctx.lineWidth = 1;
    ctx.stroke();
  });
  ctx.restore();
}

function drawNativePolyline(points, color, closed) {
  ctx.save();
  ctx.lineWidth = Math.max(2, els.canvas.width / 480);
  ctx.strokeStyle = color;
  ctx.fillStyle = "rgba(69, 199, 183, 0.10)";
  ctx.beginPath();
  points.forEach((point, index) => {
    const canvasPoint = nativePointToCanvas(point);
    if (index === 0) {
      ctx.moveTo(canvasPoint.x, canvasPoint.y);
    } else {
      ctx.lineTo(canvasPoint.x, canvasPoint.y);
    }
  });
  if (closed) {
    ctx.closePath();
    ctx.fill();
  }
  ctx.stroke();
  ctx.restore();
}

function drawNativePoints(points) {
  ctx.save();
  points.forEach((point, index) => {
    const canvasPoint = nativePointToCanvas(point);
    ctx.beginPath();
    ctx.arc(canvasPoint.x, canvasPoint.y, 8, 0, Math.PI * 2);
    ctx.fillStyle = index === 0 ? "#f2b75e" : "#67e0a3";
    ctx.fill();
    ctx.strokeStyle = "#050608";
    ctx.lineWidth = 2;
    ctx.stroke();
  });
  ctx.restore();
}

function normalizedToCanvas(point) {
  return {
    x: point.x * els.canvas.width,
    y: point.y * els.canvas.height,
  };
}

function nativePointToCanvas(point) {
  return {
    x: els.mirror.checked ? els.canvas.width - point.x : point.x,
    y: point.y,
  };
}

function drawLine(a, b) {
  ctx.beginPath();
  ctx.moveTo(a.x, a.y);
  ctx.lineTo(b.x, b.y);
  ctx.stroke();
}

function updateFingerTable(states) {
  els.table.innerHTML = "";
  states.forEach((finger) => {
    const row = document.createElement("tr");
    row.innerHTML = `
      <td>${finger.name}</td>
      <td>${formatNumber(finger.x)}</td>
      <td>${formatNumber(finger.y)}</td>
      <td>${formatNumber(finger.z)}</td>
      <td class="state-${finger.state}">${finger.state}</td>
    `;
    els.table.append(row);
  });
}

function renderEmptyTable() {
  updateFingerTable(emptyFingerStates("unknown"));
}

function emptyFingerStates(state) {
  return FINGERS.map((finger) => ({
    name: finger.name,
    x: null,
    y: null,
    z: null,
    state,
    curl: null,
    tipIndex: finger.tip,
  }));
}

function updateDebug(data) {
  els.debug.textContent = JSON.stringify(data, null, 2);
}

function updateFps(now) {
  const instant = 1000 / Math.max(1, now - lastFrameTime);
  smoothedFps = smoothedFps ? smoothedFps * 0.86 + instant * 0.14 : instant;
  lastFrameTime = now;
  els.fps.textContent = smoothedFps.toFixed(1);
}

function syncModeControls() {
  const native = els.source.value === "native";
  els.camera.disabled = native;
  els.nativeUrl.disabled = !native;

  if (native) {
    els.model.value = "native-classical";
  } else if (els.model.value === "native-classical") {
    els.model.value = "mediapipe";
  }
}

function recordFrame() {
  const link = document.createElement("a");
  const stamp = new Date().toISOString().replace(/[:.]/g, "-");
  link.download = `ir-hand-frame-${stamp}.png`;
  link.href = els.canvas.toDataURL("image/png");
  link.click();
}

function setStatus(message) {
  els.status.textContent = message;
}

function formatNumber(value) {
  if (value === null || value === undefined || Number.isNaN(value)) {
    return "--";
  }

  return Number(value).toFixed(3);
}
