// trích từ web/app.js của Trà Đá (Apache-2.0)


// ---------------- iSTFT on WebGPU (WGSL; validated against torch.istft) ----------------
const N = 1920, H = 480, FB = 961, MT = 2048;
const WGSL = `
struct P { T2:u32, N:u32, FB:u32, H:u32, outlen:u32 };
@group(0) @binding(0) var<storage,read> mag:array<f32>;
@group(0) @binding(1) var<storage,read> phase:array<f32>;
@group(0) @binding(2) var<storage,read_write> reim:array<f32>;
@group(0) @binding(3) var<storage,read> tcos:array<f32>;
@group(0) @binding(4) var<storage,read> tsin:array<f32>;
@group(0) @binding(5) var<storage,read> win:array<f32>;
@group(0) @binding(6) var<storage,read_write> frame:array<f32>;
@group(0) @binding(7) var<storage,read_write> outp:array<f32>;
@group(0) @binding(8) var<uniform> p:P;
@compute @workgroup_size(64) fn reim_k(@builtin(global_invocation_id) g:vec3<u32>){
  let i=g.x; if(i>=p.T2*p.FB){return;} let f=i/p.FB; let k=i%p.FB;
  let m=mag[k*p.T2+f]; let ph=phase[k*p.T2+f];
  reim[(f*p.FB+k)*2u]=m*cos(ph); reim[(f*p.FB+k)*2u+1u]=m*sin(ph);
}
@compute @workgroup_size(64) fn idft(@builtin(global_invocation_id) g:vec3<u32>){
  let idx=g.x; if(idx>=p.T2*p.N){return;} let f=idx/p.N; let n=idx%p.N;
  var acc=reim[(f*p.FB)*2u];
  let sgn=select(1.0,-1.0,(n&1u)==1u);
  acc=acc+reim[(f*p.FB+(p.FB-1u))*2u]*sgn;
  for(var k=1u;k<p.FB-1u;k++){
    let re=reim[(f*p.FB+k)*2u]; let im=reim[(f*p.FB+k)*2u+1u]; let b=k*p.N+n;
    acc=acc+2.0*(re*tcos[b]-im*tsin[b]);
  }
  frame[idx]=(acc/f32(p.N))*win[n];
}
@compute @workgroup_size(64) fn ola(@builtin(global_invocation_id) g:vec3<u32>){
  let q=g.x; if(q>=p.outlen){return;}
  var lo:u32=0u; if(q+1u>p.N){ lo=(q+1u-p.N+p.H-1u)/p.H; }
  let hi=q/p.H; var acc=0.0; var ws=0.0;
  for(var f=lo;f<=hi;f++){ if(f<p.T2){ let n=q-f*p.H; acc=acc+frame[f*p.N+n]; ws=ws+win[n]*win[n]; } }
  outp[q]=select(0.0,acc/ws,ws>1e-8);
}`;
let G = null;
async function initGPUistft() {
  const ad = await navigator.gpu.requestAdapter();
  const dev = await ad.requestDevice({ requiredLimits: { maxStorageBufferBindingSize: ad.limits.maxStorageBufferBindingSize, maxBufferSize: ad.limits.maxBufferSize } });
  const mod = dev.createShaderModule({ code: WGSL }), ents = [];
  for (let i = 0; i < 8; i++) ents.push({ binding: i, visibility: GPUShaderStage.COMPUTE, buffer: { type: i === 2 || i === 6 || i === 7 ? 'storage' : 'read-only-storage' } });
  ents.push({ binding: 8, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } });
  const bgl = dev.createBindGroupLayout({ entries: ents }), pl = dev.createPipelineLayout({ bindGroupLayouts: [bgl] }), P = {};
  for (const e of ['reim_k', 'idft', 'ola']) P[e] = dev.createComputePipeline({ layout: pl, compute: { module: mod, entryPoint: e } });
  const tcos = new Float32Array(FB * N), tsin = new Float32Array(FB * N), win = new Float32Array(N);
  for (let n = 0; n < N; n++) win[n] = 0.5 - 0.5 * Math.cos(2 * Math.PI * n / N);
  for (let k = 0; k < FB; k++) for (let n = 0; n < N; n++) { const a = 2 * Math.PI * k * n / N; tcos[k * N + n] = Math.cos(a); tsin[k * N + n] = Math.sin(a); }
  const ST = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST, SS = ST | GPUBufferUsage.COPY_SRC;
  const mk = arr => { const b = dev.createBuffer({ size: arr.byteLength, usage: ST }); dev.queue.writeBuffer(b, 0, arr); return b; };
  const MO = H * (MT - 1) + N;
  const B = { tcos: mk(tcos), tsin: mk(tsin), win: mk(win),
    mag: dev.createBuffer({ size: MT * FB * 4, usage: SS }), phase: dev.createBuffer({ size: MT * FB * 4, usage: SS }),
    reim: dev.createBuffer({ size: MT * FB * 8, usage: SS }), frame: dev.createBuffer({ size: MT * N * 4, usage: SS }),
    out: dev.createBuffer({ size: MO * 4, usage: SS }), rb: dev.createBuffer({ size: MO * 4, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ }),
    bp: dev.createBuffer({ size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST }) };
  B.bg = dev.createBindGroup({ layout: bgl, entries: [B.mag, B.phase, B.reim, B.tcos, B.tsin, B.win, B.frame, B.out, B.bp].map((b, i) => ({ binding: i, resource: { buffer: b } })) });
  G = { dev, P, B };
}
async function istftGPU(mag, phase, T2) {
  if (T2 > MT) { const { istftCPU } = await import(`./tts.js?v=11220400`); return istftCPU(mag, phase, T2); }
  const { dev, P, B } = G, outlen = H * (T2 - 1) + N;
  dev.queue.writeBuffer(B.mag, 0, mag); dev.queue.writeBuffer(B.phase, 0, phase); dev.queue.writeBuffer(B.bp, 0, new Uint32Array([T2, N, FB, H, outlen]));
  const enc = dev.createCommandEncoder();
  const pass = (pl, n) => { const p = enc.beginComputePass(); p.setPipeline(P[pl]); p.setBindGroup(0, B.bg); p.dispatchWorkgroups(Math.ceil(n / 64)); p.end(); };
  pass('reim_k', T2 * FB); pass('idft', T2 * N); pass('ola', outlen);
  enc.copyBufferToBuffer(B.out, 0, B.rb, 0, outlen * 4); dev.queue.submit([enc.finish()]);
  await B.rb.mapAsync(GPUMapMode.READ, 0, outlen * 4);
  const full = new Float32Array(B.rb.getMappedRange(0, outlen * 4)).slice(); B.rb.unmap();
  return full.slice(N >> 1, outlen - (N >> 1));
}
export { initGPUistft, istftGPU };
