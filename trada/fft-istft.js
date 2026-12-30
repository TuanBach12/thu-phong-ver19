// iSTFT n_fft 1920, hop 480 bằng FFT cơ số hỗn hợp (nhanh hơn DFT trực tiếp nhiều lần)
const N = 1920, H = 480, FB = 961;
const C = new Float64Array(N), Sn = new Float64Array(N), W = new Float64Array(N);
for (let i = 0; i < N; i++) { const a = 2 * Math.PI * i / N; C[i] = Math.cos(a); Sn[i] = Math.sin(a); W[i] = 0.5 - 0.5 * C[i]; }
function ifft(re, im, off, step, n) {
  if (n === 1) return [[re[off]], [im[off]]];
  const p = n % 2 === 0 ? 2 : n % 3 === 0 ? 3 : 5, m = n / p, sub = [];
  for (let r = 0; r < p; r++) sub.push(ifft(re, im, off + r * step, step * p, m));
  const or = new Float64Array(n), oi = new Float64Array(n), tw = N / n;
  for (let k = 0; k < n; k++) for (let r = 0; r < p; r++) {
    const j = k % m, t = (r * k % n) * tw, a = sub[r][0][j], b = sub[r][1][j];
    or[k] += a * C[t] - b * Sn[t]; oi[k] += a * Sn[t] + b * C[t];
  }
  return [or, oi];
}
export async function istft(mag, phase, T) {
  const len = H * (T - 1) + N, out = new Float32Array(len), ws = new Float32Array(len), re = new Float64Array(N), im = new Float64Array(N);
  for (let f = 0; f < T; f++) {
    for (let k = 0; k < FB; k++) { const m = mag[k * T + f], p = phase[k * T + f]; re[k] = m * Math.cos(p); im[k] = m * Math.sin(p); }
    im[0] = im[FB - 1] = 0;
    for (let k = 1; k < FB - 1; k++) { re[N - k] = re[k]; im[N - k] = -im[k]; }
    const x = ifft(re, im, 0, 1, N)[0], s = f * H;
    for (let n = 0; n < N; n++) { out[s + n] += x[n] / N * W[n]; ws[s + n] += W[n] * W[n]; }
  }
  for (let i = 0; i < len; i++) out[i] = ws[i] > 1e-8 ? out[i] / ws[i] : 0;
  return out.slice(N >> 1, len - (N >> 1));
}
