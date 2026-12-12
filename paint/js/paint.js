const PAINT_RES_M = 0.02;
const MAX_WINDOW_M = 8;
const UNDO_LIMIT = 30;
const STAMP_SCALE = 3;
const MAX_CANVAS_CSS_HEIGHT = 240;
const LUT_CACHE_SIZE = 8;
const lutCache = new Map();

class PaintCanvas {
  constructor(canvas, onChange) {
    this.canvas = canvas;
    this.ctx = canvas.getContext("2d");
    this.onChange = onChange;
    this.place = null;
    this.w = 0;
    this.h = 0;
    this.map = null;
    this.undoStack = [];
    this.tool = "brush";
    this.size = 8;
    this.colour = 9;
    this.years = 0;
    this.drawing = false;
    this.last = null;
    this.image = null;
    this.overlay = null;
    this.bindPointer();
  }

  setPlace(place, savedMap) {
    this.place = place;
    this.w = Math.max(8, Math.round(place.len / PAINT_RES_M));
    this.h = Math.round(PAINT_HEIGHT_M / PAINT_RES_M);
    this.map = new Uint8Array(this.w * this.h);
    if (savedMap && savedMap.length === this.map.length) {
      this.map.set(savedMap);
    }
    this.undoStack = [];
    this.canvas.width = this.w;
    this.canvas.height = this.h;
    this.image = this.ctx.createImageData(this.w, this.h);
    this.overlay = new ImageData(this.w, this.h);
    this.fitCss();
    this.render(this.years);
  }

  fitCss() {
    const wrap = this.canvas.parentElement;
    const full = wrap.clientWidth;
    const byHeight = MAX_CANVAS_CSS_HEIGHT * this.w / this.h;
    const width = Math.min(full, byHeight);
    this.canvas.style.width = width + "px";
    this.canvas.style.height = width * this.h / this.w + "px";
    this.canvas.style.margin = "0 auto";
  }

  render(years) {
    this.years = years;
    if (!this.place) {
      return;
    }
    renderAged(this.map, this.w, this.h, this.place, years, this.image, this.overlay);
    this.ctx.putImageData(this.image, 0, 0);
  }

  undo() {
    if (this.undoStack.length === 0) {
      return;
    }
    this.map = this.undoStack.pop();
    this.changed();
  }

  clear() {
    this.pushUndo();
    this.map.fill(0);
    this.changed();
  }

  isEmpty() {
    for (let i = 0; i < this.map.length; i++) {
      if (this.map[i] !== 0) {
        return false;
      }
    }
    return true;
  }

  bindPointer() {
    this.canvas.addEventListener("pointerdown", (e) => this.down(e));
    this.canvas.addEventListener("pointermove", (e) => this.move(e));
    this.canvas.addEventListener("pointerup", () => this.up());
    this.canvas.addEventListener("pointercancel", () => this.up());
  }

  down(e) {
    if (!this.place) {
      return;
    }
    e.preventDefault();
    this.canvas.setPointerCapture(e.pointerId);
    const p = this.toMap(e);
    this.pushUndo();
    if (this.tool === "fill") {
      this.fill(p.x, p.y);
      this.changed();
      return;
    }
    if (this.tool === "star" || this.tool === "heart") {
      this.stamp(p.x, p.y);
      this.changed();
      return;
    }
    this.drawing = true;
    this.last = p;
    this.dab(p.x, p.y);
    this.changed();
  }

  move(e) {
    if (!this.drawing) {
      return;
    }
    const p = this.toMap(e);
    const dx = p.x - this.last.x;
    const dy = p.y - this.last.y;
    const dist = Math.hypot(dx, dy);
    const step = Math.max(1, this.size / 3);
    const n = Math.ceil(dist / step);
    for (let i = 1; i <= n; i++) {
      this.dab(this.last.x + dx * i / n, this.last.y + dy * i / n);
    }
    this.last = p;
    this.changed();
  }

  up() {
    this.drawing = false;
  }

  toMap(e) {
    const rect = this.canvas.getBoundingClientRect();
    return {
      x: (e.clientX - rect.left) / rect.width * this.w,
      y: (e.clientY - rect.top) / rect.height * this.h,
    };
  }

  dab(cx, cy) {
    const r = this.size / 2;
    this.paintWhere(cx, cy, r, (dx, dy) => dx * dx + dy * dy <= r * r);
  }

  stamp(cx, cy) {
    const r = this.size * STAMP_SCALE;
    if (this.tool === "star") {
      this.paintWhere(cx, cy, r, (dx, dy) => insideStar(dx / r, dy / r));
    }
    if (this.tool === "heart") {
      this.paintWhere(cx, cy, r, (dx, dy) => insideHeart(dx / r, dy / r));
    }
  }

  paintWhere(cx, cy, r, test) {
    const x0 = Math.max(0, Math.floor(cx - r));
    const x1 = Math.min(this.w - 1, Math.ceil(cx + r));
    const y0 = Math.max(0, Math.floor(cy - r));
    const y1 = Math.min(this.h - 1, Math.ceil(cy + r));
    for (let y = y0; y <= y1; y++) {
      for (let x = x0; x <= x1; x++) {
        if (test(x + 0.5 - cx, y + 0.5 - cy)) {
          this.map[y * this.w + x] = this.colour;
        }
      }
    }
  }

  fill(fx, fy) {
    const x = Math.floor(fx);
    const y = Math.floor(fy);
    if (x < 0 || y < 0 || x >= this.w || y >= this.h) {
      return;
    }
    const from = this.map[y * this.w + x];
    if (from === this.colour) {
      return;
    }
    const stack = [y * this.w + x];
    while (stack.length > 0) {
      const i = stack.pop();
      if (this.map[i] !== from) {
        continue;
      }
      this.map[i] = this.colour;
      const px = i % this.w;
      if (px > 0) {
        stack.push(i - 1);
      }
      if (px < this.w - 1) {
        stack.push(i + 1);
      }
      if (i >= this.w) {
        stack.push(i - this.w);
      }
      if (i < this.map.length - this.w) {
        stack.push(i + this.w);
      }
    }
  }

  pushUndo() {
    this.undoStack.push(this.map.slice());
    if (this.undoStack.length > UNDO_LIMIT) {
      this.undoStack.shift();
    }
  }

  changed() {
    this.onChange();
  }
}

function insideStar(x, y) {
  const angle = Math.atan2(x, -y);
  const radius = Math.hypot(x, y);
  const sector = Math.PI / 5;
  const a = Math.abs(((angle % (2 * sector)) + 2 * sector) % (2 * sector) - sector);
  const inner = 0.42;
  const tip = 1;
  const t = a / sector;
  const edge = (tip * inner) / (inner * (1 - t) + tip * t);
  return radius <= edge;
}

function insideHeart(x, y) {
  const hx = x * 1.15;
  const hy = -y * 1.15 + 0.25;
  const q = hx * hx + hy * hy - 1;
  return q * q * q - hx * hx * hy * hy * hy <= 0;
}

function renderAged(map, w, h, place, years, image, overlay) {
  const cellM = Alley.meta.cell_m;
  const rows = Alley.meta.cell_rows;
  const kinds = PIGMENTS.length + 1;
  const firstCol = Math.floor(place.s0 / cellM);
  const colOf = new Int32Array(w);
  for (let x = 0; x < w; x++) {
    const s = place.s0 + (x + 0.5) / w * place.len;
    colOf[x] = Math.floor(s / cellM) - firstCol;
  }
  const lut = agedLut(place, firstCol, colOf[w - 1] + 1, years);
  const img = image.data;
  const ov = overlay.data;
  for (let y = 0; y < h; y++) {
    const z = PAINT_HEIGHT_M - (y + 0.5) / h * PAINT_HEIGHT_M;
    const row = Math.min(rows - 1, Math.max(0, Math.floor(z / cellM)));
    for (let x = 0; x < w; x++) {
      const i = y * w + x;
      const k = map[i];
      const o = ((colOf[x] * rows + row) * kinds + k) * 3;
      const p = i * 4;
      img[p] = lut[o];
      img[p + 1] = lut[o + 1];
      img[p + 2] = lut[o + 2];
      img[p + 3] = 255;
      ov[p] = lut[o];
      ov[p + 1] = lut[o + 1];
      ov[p + 2] = lut[o + 2];
      ov[p + 3] = k === 0 ? 0 : 255;
    }
  }
}

function agedLut(place, firstCol, localCols, years) {
  const key = place.wallIndex + "|" + firstCol + "|" + localCols + "|" + years;
  const hit = lutCache.get(key);
  if (hit) {
    return hit;
  }
  const cellM = Alley.meta.cell_m;
  const rows = Alley.meta.cell_rows;
  const kinds = PIGMENTS.length + 1;
  const lut = new Uint8ClampedArray(localCols * rows * kinds * 3);
  const rgb = [0, 0, 0];
  for (let c = 0; c < localCols; c++) {
    const s = (firstCol + c + 0.5) * cellM;
    for (let r = 0; r < rows; r++) {
      const z = (r + 0.5) * cellM;
      const spot = spotAt(place.wallIndex, s, z);
      const doseRel = spot.dose / REFERENCE_DOSE;
      for (let k = 0; k < kinds; k++) {
        agedColour(rgb, k, doseRel, spot.sky, z, years);
        const o = ((c * rows + r) * kinds + k) * 3;
        lut[o] = rgb[0];
        lut[o + 1] = rgb[1];
        lut[o + 2] = rgb[2];
      }
    }
  }
  if (lutCache.size >= LUT_CACHE_SIZE) {
    lutCache.delete(lutCache.keys().next().value);
  }
  lutCache.set(key, lut);
  return lut;
}
