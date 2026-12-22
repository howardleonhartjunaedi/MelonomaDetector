"use strict";
// SkinSense classic pages on Vercel: the same pages as the laptop server (website/scan.html, upload.html, index.html),
// but the server API is answered here, in the browser, by the ONNX model (run 6). No image leaves the device.
// Needs ort.all.min.js loaded first.
(() => {
  const realFetch = window.fetch.bind(window);
  let cfg, session, backend;
  const ready = (async () => {
    cfg = await (await realFetch("/model/model.json", { cache: "no-cache" })).json();
    ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.22.0/dist/";
    const buf = await (await realFetch("/model/" + cfg.model)).arrayBuffer();
    const digest = await crypto.subtle.digest("SHA-256", buf);
    const hex = [...new Uint8Array(digest)].map((b) => b.toString(16).padStart(2, "0")).join("");
    if (hex !== cfg.sha256) throw Error("model integrity check failed");
    const tries = navigator.gpu ? ["webgpu", "wasm"] : ["wasm"];  // WebGL cannot run this model (Split op)
    for (const ep of tries) {
      try {
        session = await ort.InferenceSession.create(buf, { executionProviders: [ep] });
        backend = ep;
        await infer(new Float32Array(3 * cfg.input * cfg.input));
        break;
      } catch (e) { session = null; console.warn(ep, "unavailable:", e.message); }
    }
    if (!session) throw Error("no backend could run the model");
    console.info("SkinSense model ready on", backend);
  })();
  ready.catch((e) => console.error("SkinSense model failed:", e.message));

  let queue = Promise.resolve();
  function infer(data) {
    const S = cfg.input;
    const job = queue.then(async () => {
      const out = await session.run({ [session.inputNames[0]]: new ort.Tensor("float32", data, [1, 3, S, S]) });
      return Array.from(out[session.outputNames[0]].data);
    });
    queue = job.catch(() => {});
    return job;
  }

  // Same preprocessing as the server: pad to a black square, resize to 224, RGB 0-1, NCHW.
  async function score(blob) {
    const bmp = await createImageBitmap(blob);
    const w = bmp.width, h = bmp.height, S = cfg.input, side = Math.max(w, h);
    const sq = document.createElement("canvas"); sq.width = sq.height = side;
    const c1 = sq.getContext("2d"); c1.fillStyle = "#000"; c1.fillRect(0, 0, side, side);
    c1.drawImage(bmp, (side - w) / 2, (side - h) / 2, w, h); bmp.close();
    const c = document.createElement("canvas"); c.width = c.height = S;
    const ctx = c.getContext("2d"); ctx.imageSmoothingEnabled = true; ctx.imageSmoothingQuality = "high";
    ctx.drawImage(sq, 0, 0, S, S);
    const px = ctx.getImageData(0, 0, S, S).data, n = S * S, t = new Float32Array(3 * n);
    for (let i = 0; i < n; i++) { t[i] = px[4 * i] / 255; t[i + n] = px[4 * i + 1] / 255; t[i + 2 * n] = px[4 * i + 2] / 255; }
    const probs = await infer(t);
    return Object.fromEntries(cfg.classes.map((k, i) => [k, probs[i]]));
  }

  function info() {
    return {
      run: cfg.run, classes: Object.fromEntries(cfg.classes.map((k, i) => [String(i), k])),
      threshold: cfg.threshold, imgsz: cfg.input, tta: false, backend,
      endpoint: "dermoscopy research model (running on this device)",
      val_auroc: 0.8863, val_sensitivity: 0.9593, val_specificity: 0.6195,
    };
  }
  const json = (obj, status = 200) => new Response(JSON.stringify(obj), { status, headers: { "Content-Type": "application/json" } });

  window.fetch = async (input, init = {}) => {
    const url = new URL(typeof input === "string" ? input : input.url, location.href);
    if (url.origin === location.origin && url.pathname.startsWith("/api/research/")) {
      try {
        await ready;
        if (url.pathname === "/api/research/score" && (init.method || "GET").toUpperCase() === "POST") {
          return json({ scores: await score(init.body), model: info() });
        }
        if (url.pathname === "/api/research/info") return json(info());
        if (url.pathname === "/api/research/samples") return json([]);  // dataset images are not published here
        return json({ error: "Not available in the online version." }, 404);
      } catch (e) {
        return json({ error: "Could not analyse this image (" + e.message + ")" }, 400);
      }
    }
    return realFetch(input, init);
  };

  // Safety gate: shown once per browser session before any use (same wording as the main page).
  function gate() {
    try { if (sessionStorage.getItem("skinsense-ack") === "1") return; } catch (e) { /* storage optional */ }
    const d = document.createElement("dialog");
    d.style.cssText = "max-width:420px;border:0;border-radius:18px;padding:22px;font:15px/1.5 system-ui,sans-serif";
    d.innerHTML = `<h2 style="margin:0 0 8px">Before you start</h2>
      <p>This is a <b>research demo</b> of an experimental model. It <b>cannot diagnose or rule out melanoma</b>, and a result is not an all-clear.
      If a spot is new, changing, unusual, bleeding or not healing, see a doctor.</p>
      <p>Photos are analysed on this device and never uploaded.</p>
      <label style="display:flex;gap:8px;align-items:flex-start;margin:12px 0"><input type="checkbox" id="gate-ok"> I understand this is a research demo, not a medical tool.</label>
      <button id="gate-go" disabled style="width:100%;padding:12px;border:0;border-radius:12px;font-weight:600">Continue</button>`;
    document.body.append(d);
    d.querySelector("#gate-ok").onchange = (e) => { d.querySelector("#gate-go").disabled = !e.target.checked; };
    d.querySelector("#gate-go").onclick = () => { try { sessionStorage.setItem("skinsense-ack", "1"); } catch (e) { /* ignore */ } d.close(); d.remove(); };
    d.addEventListener("cancel", (e) => e.preventDefault());
    d.showModal();
  }
  if (document.body) gate(); else document.addEventListener("DOMContentLoaded", gate);
})();
