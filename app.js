"use strict";
// SkinSense on-device: the ONNX model runs in the browser (WebGPU -> WebGL -> WebAssembly). No image leaves the device.
const $ = (id) => document.getElementById(id);
const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
const LABEL = { mel: "Melanoma", normal: "Normal skin", other: "Other lesion" };
let cfg, session, backend, stream = null;

async function load() {
  try {
    cfg = await (await fetch("model/model.json", { cache: "no-cache" })).json();
    ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.22.0/dist/";
    const buf = await (await fetch("model/" + cfg.model)).arrayBuffer();
    // integrity check: refuse a model file that does not match the recorded hash
    const digest = await crypto.subtle.digest("SHA-256", buf);
    const hex = [...new Uint8Array(digest)].map((b) => b.toString(16).padStart(2, "0")).join("");
    if (hex !== cfg.sha256) throw Error("model integrity check failed");
    const tries = [];
    if (navigator.gpu) tries.push("webgpu");
    tries.push("webgl", "wasm");
    for (const ep of tries) {
      try {
        session = await ort.InferenceSession.create(buf, { executionProviders: [ep] });
        backend = ep;
        await infer(new Float32Array(3 * cfg.input * cfg.input));  // warm-up, also proves the backend works
        break;
      } catch (e) { session = null; console.warn(ep, "unavailable:", e.message); }
    }
    if (!session) throw Error("no backend could run the model");
    $("status").textContent = `Ready · ${backend === "wasm" ? "CPU (WebAssembly)" : backend.toUpperCase()}`;
    $("pick").disabled = $("camera").disabled = false;
  } catch (e) {
    $("status").textContent = "Model failed to load";
    $("hint").textContent = "Could not load the model: " + e.message;
  }
}

// ONNX Runtime allows one run at a time per session: queue every inference behind the previous one.
let queue = Promise.resolve();
function infer(data) {
  const S = cfg.input;
  const job = queue.then(async () => {
    const out = await session.run({ [session.inputNames[0]]: new ort.Tensor("float32", data, [1, 3, S, S]) });
    return Array.from(out[session.outputNames[0]].data);
  });
  queue = job.catch(() => {});  // a failed run must not block later ones
  return job;
}

// Same preprocessing as the server and training/check_onnx.py: pad to square (black), resize to 224, RGB 0-1, NCHW.
function toTensor(source, w, h) {
  const S = cfg.input, side = Math.max(w, h);
  const sq = document.createElement("canvas"); sq.width = sq.height = side;
  const c1 = sq.getContext("2d"); c1.fillStyle = "#000"; c1.fillRect(0, 0, side, side);
  c1.drawImage(source, (side - w) / 2, (side - h) / 2, w, h);
  const c = document.createElement("canvas"); c.width = c.height = S;
  const ctx = c.getContext("2d"); ctx.imageSmoothingEnabled = true; ctx.imageSmoothingQuality = "high";
  ctx.drawImage(sq, 0, 0, S, S);
  const px = ctx.getImageData(0, 0, S, S).data, n = S * S, t = new Float32Array(3 * n);
  for (let i = 0; i < n; i++) { t[i] = px[4 * i] / 255; t[i + n] = px[4 * i + 1] / 255; t[i + 2 * n] = px[4 * i + 2] / 255; }
  return t;
}

async function scoreImage(bitmap, w, h, previewUrl, name) {
  const card = document.createElement("div"); card.className = "res";
  card.innerHTML = `<div class="verdict wait"><b>Analysing on this device…</b></div><img alt="${esc(name)}" src="${previewUrl}"><div class="body"></div>`;
  $("results").prepend(card);
  const t0 = performance.now();
  let probs;
  try {
    probs = await infer(toTensor(bitmap, w, h));
  } catch (e) {
    card.querySelector(".verdict").innerHTML = `<b>Could not analyse this image</b>${esc(e.message)}`;
    return;
  }
  const ms = Math.round(performance.now() - t0);
  const s = Object.fromEntries(cfg.classes.map((k, i) => [k, probs[i]]));
  const thr = cfg.threshold, mel = s.mel, flagged = mel >= thr;
  const top = Object.entries(s).sort((a, b) => b[1] - a[1])[0][0];
  const v = card.querySelector(".verdict");
  v.className = "verdict " + (flagged ? "red" : "green");
  v.innerHTML = `<b>${flagged ? "Flagged: looks like melanoma" : top === "normal" ? "Not flagged: looks like normal skin" : "Not flagged"}</b>${flagged ? "Research model score above its melanoma threshold. Not a diagnosis." : "Below the melanoma threshold. This is not an all-clear."}`;
  const pos = (x) => Math.max(0, Math.min(100, 100 * x));
  card.querySelector(".body").innerHTML = `
    <div class="muted">${esc(name)} · ${ms} ms on ${backend === "wasm" ? "CPU" : backend.toUpperCase()}</div>
    <div>Melanoma score <b>${mel.toFixed(3)}</b> ${flagged ? "≥" : "<"} threshold ${thr.toFixed(3)}</div>
    <div class="gauge"><div class="f" style="width:${pos(mel)}%;background:${flagged ? "var(--red)" : "var(--green)"}"></div><div class="t" style="left:${pos(thr)}%"><span>threshold</span></div></div>
    <div class="scores">${cfg.classes.map((k) => `<span>${LABEL[k]} ${s[k].toFixed(3)}</span>`).join("")}</div>`;
}

$("pick").onclick = () => $("file").click();
$("file").onchange = async (e) => {
  const files = [...e.target.files];
  e.target.value = "";  // free the picker at once; files are already captured
  for (const f of files) {
    if (!["image/jpeg", "image/png", "image/webp"].includes(f.type) || f.size > 20 * 1024 * 1024) continue;
    const bmp = await createImageBitmap(f);
    await scoreImage(bmp, bmp.width, bmp.height, URL.createObjectURL(f), f.name);
    bmp.close();
  }
};

async function openCamera() {
  try {
    stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: "environment", width: { ideal: 1920 } }, audio: false });
    $("video").srcObject = stream; await $("video").play();
    $("camwrap").hidden = false;
  } catch (e) { alert("Camera unavailable (" + e.name + "). Choose an image instead."); }
}
function closeCamera() { if (stream) stream.getTracks().forEach((t) => t.stop()); stream = null; $("camwrap").hidden = true; }
$("camera").onclick = openCamera;
$("cancel").onclick = closeCamera;
$("snap").onclick = async () => {
  const v = $("video"), side = Math.min(v.videoWidth, v.videoHeight);
  if (!side) return;
  const crop = Math.round(side * 0.62);  // the guide circle
  const c = document.createElement("canvas"); c.width = c.height = Math.min(crop, 768);
  c.getContext("2d").drawImage(v, (v.videoWidth - crop) / 2, (v.videoHeight - crop) / 2, crop, crop, 0, 0, c.width, c.height);
  closeCamera();
  await scoreImage(c, c.width, c.height, c.toDataURL("image/jpeg", 0.85), "Camera photo");
};

// Safety gate: shown once per browser session before any use.
(() => {
  let ok = false;
  try { ok = sessionStorage.getItem("skinsense-ack") === "1"; } catch (e) { /* storage optional */ }
  if (ok) return;
  const g = $("gate");
  $("gate-ok").onchange = () => { $("gate-go").disabled = !$("gate-ok").checked; };
  $("gate-go").onclick = () => { try { sessionStorage.setItem("skinsense-ack", "1"); } catch (e) { /* ignore */ } g.close(); };
  g.addEventListener("cancel", (e) => e.preventDefault());  // cannot be dismissed without confirming
  g.showModal();
})();

load();
