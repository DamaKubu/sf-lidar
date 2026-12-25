// Final video: films Door Zone Dash frame by frame. The page's clock is replaced from here (the game's repo is not touched),
// so every frame is exactly 1/fps of game time. usage: node fv_game.mjs <gameDir> <outDir> <scratchDir> <shot> [scale|still:t,t]
import { spawn } from "node:child_process";
import { createServer } from "node:http";
import { readFile, mkdir, rm, writeFile } from "node:fs/promises";
import { join, extname, normalize } from "node:path";
import { SHOTS } from "./fv_game_shots.mjs";

const [gameDir, outDir, scratch, shotName, option] = process.argv.slice(2);
const FPS = 30;
const TYPES = { ".html": "text/html", ".js": "text/javascript", ".json": "application/json", ".png": "image/png" };
const DOT_LINE = "uMinPx, uMaxPx) * glow;";   // for filming only: road dots drawn larger than the rest, so the road has no holes
const ROAD_DOTS = " if (position.y < 0.12) { gl_PointSize = clamp(uSize * uSizeK * 1.6 * uScale / max(0.1, -mvPosition.z), uMinPx, uMaxPx * 2.6) * glow; }";
const PROFILE = join(scratch, `chrome-${shotName}-${process.pid}`);
const CLOCK = `(() => {
  const nativeNow = performance.now.bind(performance), nativeRaf = requestAnimationFrame.bind(window), nativeSet = setTimeout.bind(window), nativeClear = clearTimeout.bind(window);
  const V = window.__clock = { on: false, t: 0, raf: [], timers: [], id: 1e6 };
  performance.now = () => V.on ? V.t : nativeNow();
  window.requestAnimationFrame = (f) => { V.raf.push(f);  return V.raf.length; };
  V.pump = (t) => { const q = V.raf; V.raf = []; for (const f of q) { f(t); } };
  const port = new MessageChannel(), soon = []; port.port1.onmessage = () => { const q = soon.splice(0); for (const f of q) { f(); } };
  window.setTimeout = (f, ms, ...a) => { if (!ms) { soon.push(() => f(...a)); port.port2.postMessage(0); return 0; } if (!V.on || ms < 2) { return nativeSet(f, ms, ...a); } V.timers.push({ id: ++V.id, at: V.t + ms, f: () => f(...a) }); return V.id; };
  window.clearTimeout = (id) => { V.timers = V.timers.filter((x) => x.id !== id); nativeClear(id); };
  V.start = () => { V.t = nativeNow(); V.on = true; last = V.t; };
  V.step = (ms) => {
    V.t += ms;
    const due = V.timers.filter((x) => x.at <= V.t); V.timers = V.timers.filter((x) => x.at > V.t);
    for (const x of due) { x.f(); }
    V.pump(V.t);
    for (const a of document.getAnimations()) { if (a.__from === undefined) { a.__from = V.t; a.pause(); } a.currentTime = V.t - a.__from; }
  };
})();`;

const server = createServer(async (req, res) => {
  const path = normalize(decodeURIComponent(new URL(req.url, "http://x").pathname)).replace(/^(\.\.)+/, "");
  try {
    let body = await readFile(join(gameDir, path === "/" ? "index.html" : path));
    if (path.endsWith("render.js")) { body = body.toString().replace(DOT_LINE, DOT_LINE + ROAD_DOTS); }
    res.writeHead(200, { "Content-Type": TYPES[extname(path)] || "application/octet-stream" }); res.end(body);
  } catch { res.writeHead(404); res.end(); }
});
await new Promise((r) => server.listen(0, "127.0.0.1", r));
const url = `http://127.0.0.1:${server.address().port}/index.html`;
const chrome = spawn("google-chrome", ["--headless=new", "--use-angle=vulkan", "--use-vulkan", "--enable-features=Vulkan,VulkanFromANGLE,DefaultANGLEVulkan",
  "--ignore-gpu-blocklist", "--disable-vulkan-surface", "--password-store=basic", `--user-data-dir=${PROFILE}`, "--remote-debugging-port=0",
  "--window-size=1920,1080", "--hide-scrollbars", "--disable-background-timer-throttling", "--disable-renderer-backgrounding", "--disable-backgrounding-occluded-windows", "--mute-audio", "--no-first-run", "about:blank"], { stdio: ["ignore", "ignore", "pipe"] });
const ws = await new Promise((resolve, reject) => {
  let text = "";
  chrome.stderr.on("data", (d) => { text += d; const m = text.match(/DevTools listening on (ws:\/\/\S+)/); if (m) { resolve(m[1]); } });
  setTimeout(() => reject(new Error("chrome did not start: " + text)), 20000);
});
const port = new URL(ws).port;
const page = (await (await fetch(`http://127.0.0.1:${port}/json`)).json()).find((p) => p.type === "page");
const socket = new WebSocket(page.webSocketDebuggerUrl);
await new Promise((r) => socket.addEventListener("open", r));
let next = 0; const waiting = new Map();
socket.addEventListener("message", (e) => {
  const m = JSON.parse(e.data);
  if (m.id) { waiting.get(m.id)(m); waiting.delete(m.id); }
  if (m.method === "Runtime.exceptionThrown") { console.log("PAGE ERROR", JSON.stringify(m.params.exceptionDetails).slice(0, 400)); }
});
const send = (method, params = {}) => new Promise((r) => { const id = ++next; waiting.set(id, r); socket.send(JSON.stringify({ id, method, params })); });
const run = async (code) => {
  const r = await send("Runtime.evaluate", { expression: code, awaitPromise: true, returnByValue: true });
  if (r.result.exceptionDetails) { throw new Error(JSON.stringify(r.result.exceptionDetails).slice(0, 600)); }
  return r.result.result.value;
};
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

let code = 0;
try {
  const shot = SHOTS[shotName];
  await send("Page.enable"); await send("Runtime.enable");
  await send("Emulation.setDeviceMetricsOverride", { width: 1920, height: 1080, deviceScaleFactor: 1, mobile: false });
  await send("Page.addScriptToEvaluateOnNewDocument", { source: CLOCK + `localStorage.setItem("dash-quality",'"high"');localStorage.setItem("dash-playlog-on","false");localStorage.setItem("dash-ghost-on","false");localStorage.setItem("dash-walknote","true");` });
  await send("Page.navigate", { url });
  for (let k = 0; k < 100; k++) { await sleep(200); if (await run(`typeof mode !== "undefined" && !!P && typeof LAYERS !== "undefined" && !document.getElementById("play").disabled`)) { break; } }
  await run(`{ const s = document.createElement("style"); s.textContent = ${JSON.stringify(".gear,.hint,.note,.loading{display:none!important}" + (shot.css || ""))}; document.head.append(s); }`);
  console.log("booted"); await run(shot.setup); console.log("set up");
  for (let k = 0; k < 150; k++) { await sleep(250); await run("tendDots(), 0"); if (k % 8 === 7) { console.log("dots", await run("JSON.stringify([dotsLoading, segs.map((q) => !!q.d.dots)])")); } if (await run(shot.ready || "segs.slice(0, 2).every((q) => q.d.dots)")) { break; } if (k === 149) { console.log("dots not ready"); } }
  console.log("dots ready"); await run("__clock.start()");
  await run(`window.__shot = { t: 0, n: 0 }; window.__each = ${shot.each || "() => {}"}; window.__begin = ${shot.begin || "() => {}"}; window.__rate = ${shot.rate || "() => 1"}; __begin();`);
  const stills = option && option.startsWith("still:") ? option.slice(6).split(",").map(Number) : null;
  const total = Math.round(shot.seconds * FPS);
  await mkdir(outDir, { recursive: true });
  let encoder = null;
  if (!stills) {
    encoder = spawn("ffmpeg", ["-y", "-v", "error", "-f", "image2pipe", "-framerate", String(FPS), "-c:v", "mjpeg", "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", "14", "-pix_fmt", "yuv420p", join(outDir, `game_${shotName}.mp4`)], { stdio: ["pipe", "inherit", "inherit"] });
  }
  for (let f = 0; f < total; f++) {
    await run(`__shot.t = ${f / FPS}; __shot.n = ${f}; __each(__shot.t, ${1 / FPS}); __clock.step(${1000 / FPS} * __rate(__shot.t));`);
    if (f % 5 === 0) { await sleep(5); }
    if (stills && !stills.some((t) => Math.round(t * FPS) === f)) { continue; }
    let image = null;
    for (let k = 0; k < 6; k++) { image = Buffer.from((await send("Page.captureScreenshot", { format: "jpeg", quality: 97 })).result.data, "base64"); if (image.length > 45000) { break; } console.log("blank picture, again", f); await sleep(40); }
    if (stills) { await writeFile(join(outDir, `game_${shotName}_${(f / FPS).toFixed(1)}.jpg`), image); console.log((f / FPS).toFixed(1), await run("JSON.stringify([mode, P.s.toFixed(1), P.x.toFixed(2), P.v.toFixed(1), P.lane, P.hurts.length, segs.map(q=>q.S|0)])")); }
    else if (!encoder.stdin.write(image)) { await new Promise((r) => encoder.stdin.once("drain", r)); }
  }
  if (encoder) { encoder.stdin.end(); await new Promise((r) => encoder.on("close", r)); }
  console.log(shotName, "done", total, "frames");
} catch (e) { console.error(e); code = 1; }
await send("Browser.close").catch(() => {});
await new Promise((r) => { chrome.on("exit", r); setTimeout(() => { chrome.kill("SIGKILL"); r(); }, 4000); });
await rm(PROFILE, { recursive: true, force: true, maxRetries: 5, retryDelay: 300 });
server.close(); process.exit(code);
