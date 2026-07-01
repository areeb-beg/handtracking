import assert from "node:assert/strict";
import test from "node:test";
import { angleDegrees, computeFingerStates } from "../web/finger-state.js";

test("angleDegrees returns a straight-finger angle near 180 degrees", () => {
  const angle = angleDegrees({ x: 0, y: 0 }, { x: 1, y: 0 }, { x: 2, y: 0 });
  assert.ok(Math.abs(angle - 180) < 0.001);
});

test("computeFingerStates classifies an open synthetic hand as extended", () => {
  const landmarks = syntheticHand();
  const states = computeFingerStates(landmarks, null, { sensitivity: 0.5 });
  assert.equal(states.find((finger) => finger.name === "Index").state, "extended");
  assert.equal(states.find((finger) => finger.name === "Middle").state, "extended");
});

test("computeFingerStates classifies a bent synthetic index finger as curled", () => {
  const landmarks = syntheticHand();
  landmarks[5] = { x: 0.38, y: 0.72, z: 0 };
  landmarks[6] = { x: 0.38, y: 0.58, z: 0 };
  landmarks[7] = { x: 0.51, y: 0.58, z: 0 };
  landmarks[8] = { x: 0.51, y: 0.70, z: 0 };

  const states = computeFingerStates(landmarks, null, { sensitivity: 0.5 });
  assert.equal(states.find((finger) => finger.name === "Index").state, "curled");
});

function syntheticHand() {
  const landmarks = Array.from({ length: 21 }, () => ({ x: 0.5, y: 0.8, z: 0 }));
  landmarks[0] = { x: 0.5, y: 0.9, z: 0 };

  setFinger(landmarks, [1, 2, 3, 4], 0.25);
  setFinger(landmarks, [5, 6, 7, 8], 0.38);
  setFinger(landmarks, [9, 10, 11, 12], 0.5);
  setFinger(landmarks, [13, 14, 15, 16], 0.62);
  setFinger(landmarks, [17, 18, 19, 20], 0.74);
  return landmarks;
}

function setFinger(landmarks, indices, x) {
  const ys = [0.72, 0.56, 0.40, 0.24];
  indices.forEach((index, offset) => {
    landmarks[index] = { x, y: ys[offset], z: 0 };
  });
}
