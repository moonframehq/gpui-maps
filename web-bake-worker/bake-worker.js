// The gpui-maps browser bake worker (agentdocs/spec/web-bake-workers).
// A module worker the engine's bake pool starts (`bake_pool::set_bake_workers`).
// Served next to `gpui_maps_bake_worker.js` and `gpui_maps_bake_worker_bg.wasm`.
//
// Page -> worker: { id, styleKey, style?: Uint8Array, bytes: Uint8Array,
//                   z, x, y, bakeZoom, masked }
// Worker -> page: { id, out: Uint8Array | null, styleFailed?, styleMissing?, dead? }
// `out` is transferred. `styleFailed`: the style JSON did not compile.
// `styleMissing`: the style is no longer held (send it again). `dead`: this
// worker can bake no more (its wasm trapped); the page stops sending to it.
import init, { set_style, has_style, bake } from './gpui_maps_bake_worker.js';

const ready = init();
let dead = false;

self.onmessage = async (event) => {
  const m = event.data;
  if (dead) {
    self.postMessage({ id: m.id, out: null, dead: true });
    return;
  }
  try {
    await ready;
    if (m.style && !set_style(m.styleKey, m.style)) {
      self.postMessage({ id: m.id, out: null, styleFailed: true });
      return;
    }
    if (!has_style(m.styleKey)) {
      self.postMessage({ id: m.id, out: null, styleMissing: true });
      return;
    }
    const out = bake(m.styleKey, m.bytes, m.z, m.x, m.y, m.bakeZoom, m.masked) ?? null;
    self.postMessage({ id: m.id, out }, out ? [out.buffer] : []);
  } catch (e) {
    dead = true;
    console.warn('gpui-maps bake worker stopped:', e);
    self.postMessage({ id: m.id, out: null, dead: true });
  }
};
