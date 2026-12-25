// Final video, hook: draws the game's rider, passing car and opening door alone (colour with alpha, and depth) for the path in
// a json file; fv_shots.py lays them into the Rev8 scan. usage: node fv_hook_layer.mjs <gameDir> <plan.json> <outDir> <scratchDir> [frame,frame]
import { spawn } from "node:child_process";
import { createServer } from "node:http";
import { readFile, mkdir, rm, writeFile } from "node:fs/promises";
import { join, extname, normalize } from "node:path";

const [gameDir, planFile, outDir, scratch, only] = process.argv.slice(2);
const TYPES = { ".html": "text/html", ".js": "text/javascript", ".json": "application/json", ".png": "image/png" };
const PROFILE = join(scratch, `chrome-hook-${process.pid}`);
const plan = JSON.parse(await readFile(planFile));
const server = createServer(async (req, res) => {
  const path = normalize(decodeURIComponent(new URL(req.url, "http://x").pathname)).replace(/^(\.\.)+/, "");
  try {
    const body = await readFile(join(gameDir, path === "/" ? "index.html" : path));
    res.writeHead(200, { "Content-Type": TYPES[extname(path)] || "application/octet-stream" }); res.end(body);
  } catch { res.writeHead(404); res.end(); }
});
await new Promise((r) => server.listen(0, "127.0.0.1", r));
const chrome = spawn("google-chrome", ["--headless=new", "--use-angle=vulkan", "--use-vulkan", "--enable-features=Vulkan,VulkanFromANGLE,DefaultANGLEVulkan",
  "--ignore-gpu-blocklist", "--disable-vulkan-surface", "--password-store=basic", `--user-data-dir=${PROFILE}`, "--remote-debugging-port=0", "--mute-audio", "--no-first-run", "about:blank"], { stdio: ["ignore", "ignore", "pipe"] });
const ws = await new Promise((resolve, reject) => {
  let text = "";
  chrome.stderr.on("data", (d) => { text += d; const m = text.match(/DevTools listening on (ws:\/\/\S+)/); if (m) { resolve(m[1]); } });
  setTimeout(() => reject(new Error("chrome did not start: " + text)), 20000);
});
const page = (await (await fetch(`http://127.0.0.1:${new URL(ws).port}/json`)).json()).find((p) => p.type === "page");
const socket = new WebSocket(page.webSocketDebuggerUrl);
await new Promise((r) => socket.addEventListener("open", r));
let next = 0; const waiting = new Map();
socket.addEventListener("message", (e) => { const m = JSON.parse(e.data); if (m.id) { waiting.get(m.id)(m); waiting.delete(m.id); } });
const send = (method, params = {}) => new Promise((r) => { const id = ++next; waiting.set(id, r); socket.send(JSON.stringify({ id, method, params })); });
const run = async (code) => {
  const r = await send("Runtime.evaluate", { expression: code, awaitPromise: true, returnByValue: true });
  if (r.result.exceptionDetails) { throw new Error(JSON.stringify(r.result.exceptionDetails).slice(0, 600)); }
  return r.result.result.value;
};

const SETUP = `(() => {
  mode = "off"; window.requestAnimationFrame = () => 0;
  const R = new THREE.WebGLRenderer({ antialias: true, alpha: true, preserveDrawingBuffer: true }); R.setPixelRatio(1); R.setSize(1920, 1080); R.setClearColor(0, 0);
  const D = new THREE.WebGLRenderer({ antialias: false, alpha: true, preserveDrawingBuffer: true }); D.setPixelRatio(1); D.setSize(1920, 1080); D.setClearColor(0, 0);
  const S = new THREE.Scene(), C = new THREE.PerspectiveCamera(50, 16 / 9, 0.5, 300);
  S.add(new THREE.HemisphereLight(0xdfeaff, 0x9a9184, 0.8)); const sunny = new THREE.DirectionalLight(0xfff4e0, 0.75); sunny.position.set(-6, 10, 3); S.add(sunny); S.add(sunny.target);
  const man = makeRider(), auto = makeVehicle("sedan", 0x2f4f7a), gate = doorMesh(0xa3a8ac); S.add(man, auto, gate);
  const flat = new THREE.ShaderMaterial({ side: THREE.DoubleSide, vertexShader: "varying float d; void main() { vec4 p = modelViewMatrix * vec4(position, 1.0); d = -p.z; gl_Position = projectionMatrix * p; }",
    fragmentShader: "varying float d; void main() { float v = clamp(d / 64.0, 0.0, 0.9999) * 255.0; gl_FragColor = vec4(floor(v) / 255.0, fract(v), 0.0, 1.0); }" });
  const put = (o, q) => { o.visible = !!q; if (!q) { return; } o.position.set(q.at[0], q.at[2], -q.at[1]); o.rotation.order = "YXZ"; o.rotation.set(q.pitch || 0, q.yaw, q.lean || 0); };
  window.hookFrame = (f) => {
    C.position.set(f.eye[0], f.eye[2], -f.eye[1]); C.up.set(0, 1, 0); C.lookAt(f.target[0], f.target[2], -f.target[1]);
    C.fov = 2 * Math.atan(Math.tan(f.fov * Math.PI / 360) * 9 / 16) * 180 / Math.PI; C.updateProjectionMatrix();
    put(man, f.rider); put(auto, f.car); put(gate, f.door);
    sunny.target.position.copy(man.position); sunny.position.copy(man.position).add(new THREE.Vector3(-5, 11, 4));
    const u = man.userData; for (const w of u.wheels) { w.rotation.x = -f.rider.spin; } poseLegs(u, -f.rider.crank, false);
    if (f.car) { for (const w of auto.userData.wheels) { w.rotation.x = -f.car.spin; } }
    gate.rotation.y = f.door.yaw - f.door.open; gate.userData.edge.visible = true;
    S.overrideMaterial = null; R.render(S, C); S.overrideMaterial = flat; D.render(S, C);
    return [R.domElement.toDataURL("image/png"), D.domElement.toDataURL("image/png")];
  };
})()`;
let code = 0;
try {
  await send("Page.enable"); await send("Runtime.enable");
  await send("Page.navigate", { url: `http://127.0.0.1:${server.address().port}/index.html` });
  for (let k = 0; k < 100; k++) { await new Promise((r) => setTimeout(r, 200)); if (await run(`typeof makeRider === "function" && typeof mode !== "undefined" && typeof doorMesh === "function"`)) { break; } }
  await run(SETUP);
  await mkdir(outDir, { recursive: true });
  const wanted = only ? only.split(",").map(Number) : plan.map((_, k) => k);
  for (const k of wanted) {
    const [colour, depth] = await run(`hookFrame(${JSON.stringify(plan[k])})`);
    const name = String(k).padStart(4, "0");
    await writeFile(join(outDir, `c${name}.png`), Buffer.from(colour.split(",")[1], "base64"));
    await writeFile(join(outDir, `d${name}.png`), Buffer.from(depth.split(",")[1], "base64"));
  }
  console.log("done", wanted.length, "frames");
} catch (e) { console.error(e); code = 1; }
await send("Browser.close").catch(() => {});
await new Promise((r) => { chrome.on("exit", r); setTimeout(() => { chrome.kill("SIGKILL"); r(); }, 4000); });
await rm(PROFILE, { recursive: true, force: true, maxRetries: 5, retryDelay: 300 });
server.close(); process.exit(code);
