// chạy Trà Đá bằng CPU (WASM, 1 luồng) trong luồng phụ để giao diện không bị đơ
import * as ort from './ort/ort.webgpu.min.mjs';
import { TradaTTS, normalize, splitSentences } from './tts.js';
import { istft } from './fft-istft.js';
const HF = 'https://huggingface.co/tsdocode/trada-tts/resolve/main';
const net = self.fetch.bind(self);
self.fetch = async url => {
  let c = null; try { c = await caches.open('thuphong11-model'); const h = await c.match(url); if (h) return h; } catch (e) { }
  const r = await net(url); if (r.ok && c) c.put(url, r.clone()).catch(() => { });
  return r;
};
ort.env.wasm.numThreads = 1;
ort.env.wasm.wasmPaths = new URL('./ort/', import.meta.url).href;
let loading = null, queue = Promise.resolve();
const load = () => loading || (loading = Promise.all([
  fetch(new URL('./model/config.json', import.meta.url).href).then(r => r.ok, () => false).then(local => TradaTTS.load(ort, local ? new URL('./model', import.meta.url).href : HF, { executionProviders: ['wasm'] }, istft, null, 'auto', { int8: true })),
  fetch(new URL('./voices.json', import.meta.url).href).then(r => r.json())
]).catch(e => { loading = null; throw e; }));
self.onmessage = ({ data: { id, text, voice, speed } }) => {
  queue = queue.then(async () => {
    try {
      const [tts, voices] = await load(), v = voices.find(x => x.id === voice) || voices[0], parts = [];
      if (text) for (const c of splitSentences(normalize(text), 100)) parts.push(await tts.synthChunk(c, v.emb, { fast: true, speed }));
      const audio = new Float32Array(parts.reduce((n, x) => n + x.length, 0)); let o = 0;
      for (const x of parts) { audio.set(x, o); o += x.length; }
      self.postMessage({ id, audio }, [audio.buffer]);
    } catch (e) { self.postMessage({ id, error: String(e && e.message || e) }); }
  });
};
