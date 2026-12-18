// Runs SpatialRust image operations off the main thread so the phone UI stays responsive.
import init, { BrowserImagePlayground } from "./pkg/spatialrust_web.js";

let playground;
const ready = init().then(() => {
  playground = new BrowserImagePlayground();
});

self.onmessage = async ({ data }) => {
  if (data.reset) {
    await ready;
    playground.reset();
    return;
  }
  const { id, rgba, width, height, operation, params } = data;
  try {
    await ready;
    const t0 = performance.now();
    const pixels = playground.process(new Uint8Array(rgba), width, height, operation, params[0] ?? 0, params[1] ?? 0, params[2] ?? 0);
    const ms = performance.now() - t0;
    const keypoints = playground.keypoints();
    const scalar = playground.scalar();
    self.postMessage({ id, ok: true, rgba: pixels.buffer, keypoints: keypoints.buffer, scalar, ms }, [pixels.buffer, keypoints.buffer]);
  } catch (error) {
    self.postMessage({ id, ok: false, error: String(error) });
  }
};
