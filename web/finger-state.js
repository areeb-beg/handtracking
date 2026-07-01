export const FINGERS = [
  { name: "Thumb", indices: [1, 2, 3, 4], joints: [2, 3], tip: 4, mcp: 2 },
  { name: "Index", indices: [5, 6, 7, 8], joints: [6, 7], tip: 8, mcp: 5 },
  { name: "Middle", indices: [9, 10, 11, 12], joints: [10, 11], tip: 12, mcp: 9 },
  { name: "Ring", indices: [13, 14, 15, 16], joints: [14, 15], tip: 16, mcp: 13 },
  { name: "Pinky", indices: [17, 18, 19, 20], joints: [18, 19], tip: 20, mcp: 17 },
];

export function computeFingerStates(landmarks, worldLandmarks, options = {}) {
  const sensitivity = options.sensitivity ?? 0.5;
  const calibration = options.calibration ?? { open: {}, closed: {} };
  const extendedCutoff = lerp(0.28, 0.42, 1 - sensitivity);
  const curledCutoff = lerp(0.56, 0.72, 1 - sensitivity);

  return FINGERS.map((finger) => {
    const angles = finger.joints.map((jointIndex) => {
      const jointPosition = landmarks[jointIndex];
      const localIndex = finger.indices.indexOf(jointIndex);
      const previous = landmarks[finger.indices[Math.max(0, localIndex - 1)]];
      const next = landmarks[finger.indices[Math.min(finger.indices.length - 1, localIndex + 1)]];
      return angleDegrees(previous, jointPosition, next);
    });

    const meanAngle = average(angles);
    const curl = clamp((155 - meanAngle) / 75, 0, 1);
    const calibrated = applyCalibration(finger.name, curl, calibration);
    const state =
      calibrated < extendedCutoff ? "extended" : calibrated > curledCutoff ? "curled" : "unknown";

    const tip = landmarks[finger.tip];
    const worldTip = worldLandmarks?.[finger.tip];

    return {
      name: finger.name,
      x: tip.x,
      y: tip.y,
      z: worldTip?.z ?? tip.z ?? null,
      state,
      curl,
      calibratedCurl: calibrated,
      meanAngle,
      tipIndex: finger.tip,
    };
  });
}

export function angleDegrees(a, b, c) {
  const ab = { x: a.x - b.x, y: a.y - b.y, z: (a.z || 0) - (b.z || 0) };
  const cb = { x: c.x - b.x, y: c.y - b.y, z: (c.z || 0) - (b.z || 0) };
  const dot = ab.x * cb.x + ab.y * cb.y + ab.z * cb.z;
  const magA = Math.hypot(ab.x, ab.y, ab.z);
  const magC = Math.hypot(cb.x, cb.y, cb.z);
  const cosine = clamp(dot / Math.max(1e-6, magA * magC), -1, 1);
  return (Math.acos(cosine) * 180) / Math.PI;
}

function applyCalibration(fingerName, curl, calibration) {
  const open = calibration.open?.[fingerName];
  const closed = calibration.closed?.[fingerName];

  if (open === undefined || closed === undefined || Math.abs(closed - open) < 0.05) {
    return curl;
  }

  return clamp((curl - open) / (closed - open), 0, 1);
}

function average(values) {
  return values.reduce((sum, value) => sum + value, 0) / Math.max(1, values.length);
}

function clamp(value, min, max) {
  return Math.min(max, Math.max(min, value));
}

function lerp(a, b, t) {
  return a + (b - a) * t;
}
