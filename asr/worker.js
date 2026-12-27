/* בדיקת דיבור בתוך המכשיר. השמע מגיע מהדף לקובץ הזה בלבד, ולא נשלח לשום מקום.
   מודל: NVIDIA NeMo stt_en_conformer_ctc_small, CC BY 4.0, בהמרת ONNX של sherpa-onnx. מנוע: onnxruntime-web, MIT. */
importScripts('ort.wasm.min.js');
ort.env.wasm.numThreads = 1; ort.env.wasm.wasmPaths = new URL('./', self.location.href).href; ort.env.logLevel = 'error';
const CACHE = 'english-asr-1', SR = 16000, N = 512, HOP = 160, WIN = 400, MELS = 80;
let session = null, loading = null, tokens = null, index = null;

// הורדה עם התקדמות, ושמירה במכשיר לפעמים הבאות
async function grab(name, onPart) {
  const url = new URL(name, self.location.href).href;
  let cache = null; try { cache = await caches.open(CACHE); } catch (e) {}
  const hit = cache && await cache.match(url); if (hit) return new Uint8Array(await hit.arrayBuffer());
  const r = await fetch(url); if (!r.ok) throw new Error('download ' + r.status);
  const total = +r.headers.get('content-length') || 0, reader = r.body.getReader(), parts = []; let n = 0;
  for (;;) { const { done, value } = await reader.read(); if (done) break; parts.push(value); n += value.length; onPart(n, total); }
  const out = new Uint8Array(n); let o = 0; for (const p of parts) { out.set(p, o); o += p.length; }
  try { await cache?.put(url, new Response(out, { headers: { 'content-type': 'application/octet-stream' } })); } catch (e) {}
  return out;
}
function load() {
  return loading ??= (async () => {
    const SIZE = 57.7e6, WASM = 11.2e6;
    tokens = (await (await fetch(new URL('tokens.txt', self.location.href))).text()).trimEnd().split('\n');
    index = new Map(tokens.map((t, i) => [t, i]));
    const wasm = await grab('ort-wasm-simd-threaded.wasm', n => postMessage({ op: 'progress', v: Math.min(.99, n / SIZE) }));
    ort.env.wasm.wasmBinary = wasm.buffer;
    const model = await grab('model.onnx', n => postMessage({ op: 'progress', v: Math.min(.99, (WASM + n) / SIZE) }));
    session = await ort.InferenceSession.create(model, { executionProviders: ['wasm'], graphOptimizationLevel: 'all' });
  })().catch(e => { loading = null; throw e; });
}

/* מאפייני שמע כמו ב-NeMo: ספקטרוגרמת mel לוגריתמית, מנורמלת לכל תדר */
const hann = Float64Array.from({ length: WIN }, (_, i) => .5 - .5 * Math.cos(2 * Math.PI * i / (WIN - 1)));
const mel = (() => {
  const f = m => m < 15 ? m * 200 / 3 : 1000 * Math.exp((m - 15) * Math.log(6.4) / 27), top = 15 + Math.log(8000 / 1000) / (Math.log(6.4) / 27);
  const hz = Array.from({ length: MELS + 2 }, (_, i) => f(i * top / (MELS + 1)));
  return Array.from({ length: MELS }, (_, m) => { const w = []; for (let k = 0; k <= N / 2; k++) { const x = k * SR / N, v = Math.min((x - hz[m]) / (hz[m + 1] - hz[m]), (hz[m + 2] - x) / (hz[m + 2] - hz[m + 1])); if (v > 0) w.push([k, v * 2 / (hz[m + 2] - hz[m])]); } return w; });
})();
function fft(re, im) {
  for (let i = 1, j = 0; i < N; i++) { let b = N >> 1; for (; j & b; b >>= 1) j ^= b; j ^= b; if (i < j) { let t = re[i]; re[i] = re[j]; re[j] = t; t = im[i]; im[i] = im[j]; im[j] = t; } }
  for (let L = 2; L <= N; L <<= 1) { const a = -2 * Math.PI / L, h = L >> 1; for (let k = 0; k < h; k++) { const c = Math.cos(a * k), s = Math.sin(a * k); for (let i = k; i < N; i += L) { const j = i + h, x = re[j] * c - im[j] * s, y = re[j] * s + im[j] * c; re[j] = re[i] - x; im[j] = im[i] - y; re[i] += x; im[i] += y; } } }
}
function features(pcm) {
  const T = Math.floor(pcm.length / HOP) + 1, F = new Float32Array(MELS * T), re = new Float64Array(N), im = new Float64Array(N), p = new Float64Array(N / 2 + 1), off = (N - WIN) >> 1;
  const x = new Float32Array(pcm.length); x[0] = pcm[0]; for (let i = 1; i < pcm.length; i++) x[i] = pcm[i] - .97 * pcm[i - 1];
  for (let t = 0; t < T; t++) {
    re.fill(0); im.fill(0); const s = t * HOP - N / 2;
    for (let i = 0; i < WIN; i++) re[off + i] = (x[s + off + i] || 0) * hann[i];
    fft(re, im); for (let k = 0; k <= N / 2; k++) p[k] = re[k] * re[k] + im[k] * im[k];
    for (let m = 0; m < MELS; m++) { let v = 0; for (const [k, w] of mel[m]) v += p[k] * w; F[m * T + t] = Math.log(v + 2 ** -24); }
  }
  for (let m = 0; m < MELS; m++) { let a = 0, b = 0; for (let t = 0; t < T; t++) a += F[m * T + t]; a /= T; for (let t = 0; t < T; t++) b += (F[m * T + t] - a) ** 2; b = Math.sqrt(b / Math.max(1, T - 1)) + 1e-5; for (let t = 0; t < T; t++) F[m * T + t] = (F[m * T + t] - a) / b; }
  return [F, T];
}
// פירוק המשפט ליחידות של המודל, במינימום יחידות
function pieces(text) {
  const s = '▁' + text.toLowerCase().replace(/[^a-z' ]/g, ' ').trim().replace(/\s+/g, '▁'), best = Array(s.length + 1).fill(null); best[0] = [];
  for (let i = 0; i < s.length; i++) if (best[i]) for (let l = 1; l <= 16 && i + l <= s.length; l++) { const id = index.get(s.slice(i, i + l)); if (id != null && (!best[i + l] || best[i + l].length > best[i].length + 1)) best[i + l] = [...best[i], id]; }
  return best[s.length];
}
const add = (a, b) => a === -Infinity ? b : b === -Infinity ? a : Math.max(a, b) + Math.log1p(Math.exp(-Math.abs(a - b)));
// הסבירות שהמשפט הזה הוא מה שנאמר (CTC forward)
function likelihood(P, T, V, ids) {
  const L = ids.length * 2 + 1, B = V - 1, sym = i => i % 2 ? ids[i >> 1] : B; let a = Array(L).fill(-Infinity); a[0] = P[B]; if (L > 1) a[1] = P[ids[0]];
  for (let t = 1; t < T; t++) { const b = Array(L).fill(-Infinity); for (let i = 0; i < L; i++) { let v = a[i]; if (i) v = add(v, a[i - 1]); if (i > 1 && i % 2 && sym(i) !== sym(i - 2)) v = add(v, a[i - 2]); b[i] = v + P[t * V + sym(i)]; } a = b; }
  return L > 1 ? add(a[L - 1], a[L - 2]) : a[0];
}
async function hear(pcm, targets) {
  await load();
  // חיתוך השקט בהתחלה ובסוף: שקט מסביב פוגע בזיהוי של משפטים קצרים
  const W = 320, E = []; let top = 0; for (let i = 0; i + W <= pcm.length; i += W) { let v = 0; for (let j = i; j < i + W; j++) v += pcm[j] * pcm[j]; E.push(Math.sqrt(v / W)); }
  const srt = [...E].sort((p, q) => p - q), floor = srt[srt.length * .1 | 0] || 0, peak = srt[srt.length * .97 | 0] || 0, thr = Math.max(.002, floor * 2.2, peak * .06);
  let s0 = E.findIndex((v, i) => v > thr && E[i + 1] > thr), s1 = E.length - 1; while (s1 > s0 && !(E[s1] > thr && E[s1 - 1] > thr)) s1--;
  if (s0 < 0 || peak < .004 || s1 - s0 < 5) return { text: '', gaps: targets.map(() => 99), quiet: 1 };
  const x = pcm.slice(Math.max(0, (s0 - 6) * W), Math.min(pcm.length, (s1 + 8) * W)); for (const v of x) top = Math.max(top, Math.abs(v)); for (let i = 0; i < x.length; i++) x[i] *= .7 / top;
  const [F, n] = features(x), [ia, ib] = session.inputNames, out = await session.run({ [ia]: new ort.Tensor('float32', F, [1, MELS, n]), [ib]: new ort.Tensor('int64', BigInt64Array.from([BigInt(n)]), [1]) });
  const o = out[session.outputNames[0]], [, T, V] = o.dims, P = o.data; let last = -1, text = '', greedy = 0;
  for (let t = 0; t < T; t++) { let b = 0; for (let v = 1; v < V; v++) if (P[t * V + v] > P[t * V + b]) b = v; greedy += P[t * V + b]; if (b !== last && b !== V - 1) text += tokens[b]; last = b; }
  // gap: כמה המשפט המבוקש פחות סביר מהתמלול החופשי, לכל יחידה. קרוב ל-0 = התאמה טובה
  const gaps = targets.map(t => { const ids = pieces(t); return ids && ids.length && ids.length * 2 < T * 2 ? Math.min(99, (greedy - likelihood(P, T, V, ids)) / ids.length) : 99; });
  return { text: text.replace(/▁/g, ' ').trim(), gaps };
}
let queue = Promise.resolve();
onmessage = e => { const { op, id, pcm, targets } = e.data; queue = queue.then(async () => { try { if (op === 'load') { await load(); postMessage({ op: 'ready', id }); } else postMessage({ op: 'heard', id, ...(await hear(pcm, targets)) }); } catch (err) { postMessage({ op: 'error', id, message: String(err && err.message || err) }); } }); };
