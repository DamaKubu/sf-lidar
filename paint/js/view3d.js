const ALLEY_CELLS_S_M = 180;
const SUN_TEX_ROWS = 32;
const DOT_WORLD_SIZE = 0.06;
const TAP_MOVE_PX = 8;
const TAP_MS = 450;
const FLY_MS = 800;
const BACKGROUND = 0xece7df;
const SPOT_VIEW_HEIGHT = 1.9;
const SPOT_VIEW_PITCH = 0.1;
const SPOT_VIEW_DIST = 5.3;
const WIDE_ASPECT = 0.75;
const OVERVIEW_TALL = { s: 62, yaw: 0.05, pitch: 0.8, dist: 80 };
const OVERVIEW_WIDE = { s: 78, yaw: 1.5, pitch: 0.8, dist: 210 };

const DOT_VERTEX = `
attribute vec4 aInfo;
uniform sampler2D uSun;
uniform sampler2D uPaint;
uniform float uSunOn;
uniform float uSel;
uniform float uS0;
uniform float uLen;
uniform float uHasPaint;
uniform float uSize;
varying vec3 vColor;

vec3 ramp(float t) {
  vec3 cool = vec3(0.50, 0.58, 0.74);
  vec3 mild = vec3(0.92, 0.86, 0.66);
  vec3 hot = vec3(0.93, 0.52, 0.26);
  return mix(mix(cool, mild, smoothstep(0.0, 0.5, t)), hot, smoothstep(0.5, 1.0, t));
}

void main() {
  float shade = aInfo.x / 255.0;
  float kind = aInfo.y;
  float wid = aInfo.z;
  float s = -position.z;
  float z = position.y;
  vec3 col = vec3(0.70, 0.64, 0.57) * shade;
  if (kind < 0.5) {
    col = vec3(0.60, 0.59, 0.57) * shade;
  }
  if (kind > 0.5 && kind < 1.5) {
    col = vec3(0.90, 0.87, 0.82) * shade;
    if (uSunOn > 0.5 && z > 0.0 && z < 4.0) {
      float wallRow = step(0.0, position.x) * 16.0;
      vec2 suv = vec2(s / ${ALLEY_CELLS_S_M.toFixed(1)}, (wallRow + z / 0.25) / ${SUN_TEX_ROWS.toFixed(1)});
      float t = texture2D(uSun, suv).r;
      col = mix(col, ramp(t) * shade, 0.75);
    }
    if (uHasPaint > 0.5 && abs(wid - uSel) < 0.5) {
      float u = (s - uS0) / uLen;
      if (u >= 0.0 && u <= 1.0 && z >= 0.0 && z < 4.0) {
        vec4 p = texture2D(uPaint, vec2(u, z / 4.0));
        col = mix(col, p.rgb * (0.72 + 0.28 * shade), p.a);
      }
    }
  }
  vColor = col;
  vec4 mv = modelViewMatrix * vec4(position, 1.0);
  gl_PointSize = clamp(uSize / -mv.z, 1.0, 6.0);
  gl_Position = projectionMatrix * mv;
}
`;

const DOT_FRAGMENT = `
varying vec3 vColor;
void main() {
  gl_FragColor = vec4(vColor, 1.0);
}
`;

class AlleyView {
  constructor(canvas, onPick) {
    this.canvas = canvas;
    this.onPick = onPick;
    this.renderer = new THREE.WebGLRenderer({ canvas: canvas, antialias: false, powerPreference: "high-performance" });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    this.renderer.setClearColor(BACKGROUND);
    this.scene = new THREE.Scene();
    this.camera = new THREE.PerspectiveCamera(58, 1, 0.1, 600);
    this.target = new THREE.Vector3(0.2, 2, -OVERVIEW_TALL.s);
    this.yaw = OVERVIEW_TALL.yaw;
    this.pitch = OVERVIEW_TALL.pitch;
    this.dist = OVERVIEW_TALL.dist;
    this.fly = null;
    this.dirty = true;
    this.frames = 0;
    this.pointers = new Map();
    this.gesture = null;
    this.paintCanvas = document.createElement("canvas");
    this.paintCanvas.width = 4;
    this.paintCanvas.height = 4;
    this.paintTexture = new THREE.CanvasTexture(this.paintCanvas);
    this.paintTexture.magFilter = THREE.NearestFilter;
    this.paintTexture.minFilter = THREE.LinearFilter;
    this.uniforms = {
      uSun: { value: this.buildSunTexture() },
      uPaint: { value: this.paintTexture },
      uSunOn: { value: 1 },
      uSel: { value: -1 },
      uS0: { value: 0 },
      uLen: { value: 1 },
      uHasPaint: { value: 0 },
      uSize: { value: 100 },
    };
    this.buildDots();
    this.marker = this.buildMarker();
    this.scene.add(this.marker);
    this.resize();
    window.addEventListener("resize", () => this.resize());
    this.bindPointer();
    this.overview();
    this.fly.t0 = -FLY_MS;
    this.loop = this.loop.bind(this);
    requestAnimationFrame(this.loop);
  }

  buildSunTexture() {
    const cols = Alley.meta.cell_cols;
    const rows = Alley.meta.cell_rows;
    const data = new Uint8Array(cols * SUN_TEX_ROWS * 4);
    for (let w = 0; w < 2; w++) {
      for (let r = 0; r < rows; r++) {
        for (let c = 0; c < cols; c++) {
          const s = (c + 0.5) * Alley.meta.cell_m;
          const z = (r + 0.5) * Alley.meta.cell_m;
          const dose = effectiveDose(cellValue(w, "uv", s, z), cellValue(w, "sky_view", s, z));
          const o = ((w * rows + r) * cols + c) * 4;
          data[o] = Math.min(255, Math.round(255 * dose / REFERENCE_DOSE));
          data[o + 3] = 255;
        }
      }
    }
    const tex = new THREE.DataTexture(data, cols, SUN_TEX_ROWS, THREE.RGBAFormat);
    tex.magFilter = THREE.LinearFilter;
    tex.minFilter = THREE.LinearFilter;
    tex.needsUpdate = true;
    return tex;
  }

  buildDots() {
    const geo = new THREE.BufferGeometry();
    geo.setAttribute("position", new THREE.BufferAttribute(Alley.dots.position, 3));
    geo.setAttribute("aInfo", new THREE.BufferAttribute(Alley.dots.info, 4, false));
    const mat = new THREE.ShaderMaterial({ uniforms: this.uniforms, vertexShader: DOT_VERTEX, fragmentShader: DOT_FRAGMENT });
    this.dots = new THREE.Points(geo, mat);
    this.dots.frustumCulled = false;
    this.scene.add(this.dots);
  }

  buildMarker() {
    const geo = new THREE.RingGeometry(0.22, 0.32, 32);
    const mat = new THREE.MeshBasicMaterial({ color: 0x3d6f8e, side: THREE.DoubleSide, depthTest: false });
    const mesh = new THREE.Mesh(geo, mat);
    mesh.renderOrder = 2;
    mesh.visible = false;
    return mesh;
  }

  setSunMap(on) {
    this.uniforms.uSunOn.value = on ? 1 : 0;
    this.dirty = true;
  }

  setPaint(segId, place, overlay) {
    if (this.paintCanvas.width !== overlay.width || this.paintCanvas.height !== overlay.height) {
      this.paintCanvas.width = overlay.width;
      this.paintCanvas.height = overlay.height;
      this.paintTexture.dispose();
      this.paintTexture = new THREE.CanvasTexture(this.paintCanvas);
      this.paintTexture.magFilter = THREE.NearestFilter;
      this.paintTexture.minFilter = THREE.LinearFilter;
      this.uniforms.uPaint.value = this.paintTexture;
    }
    this.paintCanvas.getContext("2d", { willReadFrequently: true }).putImageData(overlay, 0, 0);
    this.paintTexture.needsUpdate = true;
    this.uniforms.uSel.value = segId;
    this.uniforms.uS0.value = place.s0;
    this.uniforms.uLen.value = place.len;
    this.uniforms.uHasPaint.value = 1;
    this.dirty = true;
  }

  showSpot(spot) {
    const e = this.wallE(spot.wallIndex);
    const facing = spot.wallIndex === 0 ? 1 : -1;
    this.marker.position.set(e + facing * 0.05, spot.z, -spot.s);
    this.marker.rotation.set(0, facing * Math.PI / 2, 0);
    this.marker.visible = true;
    this.flyTo(new THREE.Vector3(e, SPOT_VIEW_HEIGHT, -spot.s), facing * Math.PI / 2, SPOT_VIEW_PITCH, SPOT_VIEW_DIST);
  }

  overview() {
    let o = OVERVIEW_TALL;
    if (this.canvas.clientWidth > WIDE_ASPECT * this.canvas.clientHeight) {
      o = OVERVIEW_WIDE;
    }
    this.flyTo(new THREE.Vector3(0.2, 2, -o.s), o.yaw, o.pitch, o.dist);
  }

  flyTo(target, yaw, pitch, dist) {
    this.fly = {
      t0: performance.now(),
      from: { target: this.target.clone(), yaw: this.yaw, pitch: this.pitch, dist: this.dist },
      to: { target: target, yaw: yaw, pitch: pitch, dist: dist },
    };
    this.dirty = true;
  }

  wallE(wallIndex) {
    if (wallIndex === 0) {
      return Alley.meta.west_plane_e_m;
    }
    return Alley.meta.east_plane_e_m;
  }

  resize() {
    const w = this.canvas.clientWidth;
    const h = this.canvas.clientHeight;
    if (w === 0 || h === 0) {
      return;
    }
    this.renderer.setSize(w, h, false);
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
    const projScale = h * this.renderer.getPixelRatio() / (2 * Math.tan(this.camera.fov * Math.PI / 360));
    this.uniforms.uSize.value = DOT_WORLD_SIZE * projScale;
    this.dirty = true;
  }

  loop(now) {
    requestAnimationFrame(this.loop);
    if (this.fly) {
      this.stepFly(now);
    }
    if (!this.dirty) {
      return;
    }
    this.dirty = false;
    this.placeCamera();
    this.renderer.render(this.scene, this.camera);
    this.frames += 1;
  }

  stepFly(now) {
    let t = (now - this.fly.t0) / FLY_MS;
    if (t >= 1) {
      t = 1;
    }
    const k = t * t * (3 - 2 * t);
    const a = this.fly.from;
    const b = this.fly.to;
    this.target.lerpVectors(a.target, b.target, k);
    this.yaw = a.yaw + shortAngle(b.yaw - a.yaw) * k;
    this.pitch = a.pitch + (b.pitch - a.pitch) * k;
    this.dist = a.dist + (b.dist - a.dist) * k;
    this.dirty = true;
    if (t === 1) {
      this.fly = null;
    }
  }

  placeCamera() {
    const cp = Math.cos(this.pitch);
    this.camera.position.set(
      this.target.x + this.dist * cp * Math.sin(this.yaw),
      this.target.y + this.dist * Math.sin(this.pitch),
      this.target.z + this.dist * cp * Math.cos(this.yaw)
    );
    this.camera.lookAt(this.target);
  }

  bindPointer() {
    const el = this.canvas;
    el.addEventListener("pointerdown", (e) => this.pointerDown(e));
    el.addEventListener("pointermove", (e) => this.pointerMove(e));
    el.addEventListener("pointerup", (e) => this.pointerUp(e));
    el.addEventListener("pointercancel", (e) => this.pointerUp(e));
    el.addEventListener("wheel", (e) => this.wheel(e), { passive: false });
    el.addEventListener("contextmenu", (e) => e.preventDefault());
  }

  pointerDown(e) {
    this.canvas.setPointerCapture(e.pointerId);
    this.pointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
    this.fly = null;
    if (this.pointers.size === 1) {
      this.gesture = { x: e.clientX, y: e.clientY, t: performance.now(), moved: false, pan: e.button === 2 || e.shiftKey };
    }
    if (this.pointers.size === 2) {
      this.gesture = { moved: true, pinch: this.pinchState() };
    }
  }

  pointerMove(e) {
    const prev = this.pointers.get(e.pointerId);
    if (!prev || !this.gesture) {
      return;
    }
    const dx = e.clientX - prev.x;
    const dy = e.clientY - prev.y;
    this.pointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
    if (this.pointers.size === 2) {
      const now = this.pinchState();
      const before = this.gesture.pinch;
      this.dist = clampDist(this.dist * before.span / Math.max(1, now.span));
      this.pan(now.x - before.x, now.y - before.y);
      this.gesture.pinch = now;
      this.dirty = true;
      return;
    }
    if (Math.hypot(e.clientX - this.gesture.x, e.clientY - this.gesture.y) > TAP_MOVE_PX) {
      this.gesture.moved = true;
    }
    if (this.gesture.pan) {
      this.pan(dx, dy);
    }
    if (!this.gesture.pan) {
      this.yaw -= dx * 0.006;
      this.pitch = Math.min(1.45, Math.max(0.02, this.pitch + dy * 0.005));
    }
    this.dirty = true;
  }

  pointerUp(e) {
    this.pointers.delete(e.pointerId);
    if (!this.gesture) {
      return;
    }
    const tap = !this.gesture.moved && performance.now() - this.gesture.t < TAP_MS;
    if (tap && this.pointers.size === 0) {
      this.pick(e.clientX, e.clientY);
    }
    if (this.pointers.size === 0) {
      this.gesture = null;
    }
  }

  wheel(e) {
    e.preventDefault();
    this.fly = null;
    this.dist = clampDist(this.dist * Math.exp(e.deltaY * 0.0012));
    this.dirty = true;
  }

  pinchState() {
    const pts = Array.from(this.pointers.values());
    return {
      x: (pts[0].x + pts[1].x) / 2,
      y: (pts[0].y + pts[1].y) / 2,
      span: Math.hypot(pts[0].x - pts[1].x, pts[0].y - pts[1].y),
    };
  }

  pan(dx, dy) {
    const scale = this.dist * 0.0016;
    const right = new THREE.Vector3(Math.cos(this.yaw), 0, -Math.sin(this.yaw));
    const forward = new THREE.Vector3(-Math.sin(this.yaw), 0, -Math.cos(this.yaw));
    this.target.addScaledVector(right, -dx * scale);
    this.target.addScaledVector(forward, dy * scale);
  }

  pick(clientX, clientY) {
    const rect = this.canvas.getBoundingClientRect();
    const ndc = new THREE.Vector2((clientX - rect.left) / rect.width * 2 - 1, -((clientY - rect.top) / rect.height) * 2 + 1);
    this.placeCamera();
    const ray = new THREE.Raycaster();
    ray.setFromCamera(ndc, this.camera);
    let best = null;
    for (let w = 0; w < 2; w++) {
      const e = this.wallE(w);
      const o = ray.ray.origin;
      const d = ray.ray.direction;
      if (Math.abs(d.x) < 1e-6) {
        continue;
      }
      const t = (e - o.x) / d.x;
      if (t <= 0) {
        continue;
      }
      const s = -(o.z + d.z * t);
      const z = o.y + d.y * t;
      if (z < 0 || z > PAINT_HEIGHT_M || !segmentAt(w, s)) {
        continue;
      }
      if (!best || t < best.t) {
        best = { t: t, wallIndex: w, s: s, z: z };
      }
    }
    if (best) {
      this.onPick(best.wallIndex, best.s, best.z);
    }
  }
}

function shortAngle(a) {
  let out = a;
  while (out > Math.PI) {
    out -= 2 * Math.PI;
  }
  while (out < -Math.PI) {
    out += 2 * Math.PI;
  }
  return out;
}

function clampDist(d) {
  return Math.min(220, Math.max(2.5, d));
}
