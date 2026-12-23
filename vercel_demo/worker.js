// Amadeus-Lagrange-Kakuro Pure-Rust WASM SIMD128 Web Worker
// Runs 100% locally in the visitor's browser (zero backend, zero server cost!)

const MODEL_CATALOG = [
  {
    id: 'online_c2_cls',
    label: 'ZeroBP + Online CLS (v2 + 38 unlabeled 9x9 updates · 1.09 MB)',
    file: 'models/amadeus_lagrange_kakuro_online_c2_cls.safetensors',
    beta_max: 1.0,
    tt_eprop: true,
  },
  {
    id: 'v2_eprop_8k',
    label: '100% Zero-Backprop e-prop (v2_eprop_8k · 1.09 MB)',
    file: 'models/amadeus_lagrange_kakuro_v2_eprop_8k.safetensors',
    beta_max: 1.0,
    tt_eprop: true,
  },
  {
    id: 'v2_bptt_8k',
    label: 'Exact 16-Step BPTT Reference (v2_bptt_8k · 1.09 MB)',
    file: 'models/amadeus_lagrange_kakuro_v2_bptt_8k.safetensors',
    beta_max: 1.0,
    tt_eprop: true,
  },
  {
    id: 'gdn2_b20',
    label: 'ZeroBP Gated DeltaNet-2 (b=2.0 reflect, 2.4k abl · 1.12 MB)',
    file: 'models/amadeus_lagrange_kakuro_gdn2_b20.safetensors',
    beta_max: 2.0,
    tt_eprop: false,
  },
];

let wasm = null;
let loadedModels = new Set();
let loadingPromises = new Map();
const enc = new TextEncoder();
const dec = new TextDecoder();

async function ensureWasm() {
  if (wasm) return wasm;
  const resp = await fetch('amadeus_kakuro.wasm?v=2');
  const buf = await resp.arrayBuffer();
  const { instance } = await WebAssembly.instantiate(buf, {});
  wasm = instance.exports;
  wasm.wasm_init();
  return wasm;
}

function writeBytes(u8) {
  const ptr = wasm.wasm_alloc(u8.length);
  new Uint8Array(wasm.memory.buffer, ptr, u8.length).set(u8);
  return ptr;
}

async function ensureModelLoaded(modelId) {
  const entry = MODEL_CATALOG.find(m => m.id === modelId) || MODEL_CATALOG[0];
  if (loadedModels.has(entry.id)) return entry;
  if (loadingPromises.has(entry.id)) return loadingPromises.get(entry.id);

  const p = (async () => {
    await ensureWasm();
    const resp = await fetch(entry.file);
    if (!resp.ok) throw new Error(`Failed to fetch ${entry.file}: HTTP ${resp.status}`);
    const bytes = new Uint8Array(await resp.arrayBuffer());
    const idBytes = enc.encode(entry.id);
    const idPtr = writeBytes(idBytes);
    const bPtr = writeBytes(bytes);
    try {
      wasm.wasm_load_model(idPtr, idBytes.length, bPtr, bytes.length, entry.beta_max);
      loadedModels.add(entry.id);
    } finally {
      wasm.wasm_free(idPtr, idBytes.length);
      wasm.wasm_free(bPtr, bytes.length);
    }
    return entry;
  })();

  loadingPromises.set(entry.id, p);
  try {
    return await p;
  } finally {
    loadingPromises.delete(entry.id);
  }
}

function callWasmApi(path, bodyStr) {
  const pBytes = enc.encode(path);
  const bBytes = enc.encode(bodyStr);
  const pPtr = writeBytes(pBytes);
  const bPtr = writeBytes(bBytes);
  const seedLo = (Math.random() * 0xffffffff) >>> 0;
  const seedHi = (Date.now() ^ ((Math.random() * 0xffffffff) >>> 0)) >>> 0;
  let outStr = '{}';
  try {
    const outPtr = wasm.wasm_handle_api(pPtr, pBytes.length, bPtr, bBytes.length, seedLo, seedHi);
    const outLen = wasm.wasm_last_len();
    outStr = dec.decode(new Uint8Array(wasm.memory.buffer, outPtr, outLen));
  } finally {
    wasm.wasm_free(pPtr, pBytes.length);
    wasm.wasm_free(bPtr, bBytes.length);
  }
  return JSON.parse(outStr);
}

self.onmessage = async (ev) => {
  const { id, path, payload } = ev.data;
  try {
    await ensureWasm();

    if (path === '/api/models') {
      // Preload flagship model immediately so first click is instant!
      await ensureModelLoaded('online_c2_cls');
      self.postMessage({
        id,
        ok: true,
        data: { models: MODEL_CATALOG.map(m => ({ id: m.id, label: m.label, tt_eprop: m.tt_eprop })) },
      });
      return;
    }

    if (path === '/api/hint' || path === '/api/trace' || path === '/api/solve') {
      const mid = (payload && payload.model) || 'online_c2_cls';
      await ensureModelLoaded(mid);
    }

    const t0 = performance.now();
    const data = callWasmApi(path, JSON.stringify(payload || {}));
    const dt = performance.now() - t0;
    if (path === '/api/new') {
      data.gen_ms = dt;
    } else if (!data.tt_unsupported) {
      data.ms = dt;
    }
    self.postMessage({ id, ok: true, data });
  } catch (err) {
    self.postMessage({ id, ok: false, error: err && err.message ? err.message : String(err) });
  }
};
