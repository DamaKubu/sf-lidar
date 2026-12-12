const DATA_DIR = "data/";
const DIFFUSE_UV_PER_SKY_VIEW = 300;
const MIN_LIST_LENGTH_M = 1.5;
const MIN_MEASURED_SHARE = 0.15;
const PAINT_HEIGHT_M = 4;

const Alley = {
  meta: null,
  cells: null,
  segments: [],
  ranked: [],
  dots: null,
};

async function loadAlley() {
  const metaRes = await fetch(DATA_DIR + "walls.json");
  if (!metaRes.ok) {
    throw new Error("walls.json: HTTP " + metaRes.status);
  }
  Alley.meta = await metaRes.json();
  const cellRes = await fetch(DATA_DIR + "cells.bin");
  if (!cellRes.ok) {
    throw new Error("cells.bin: HTTP " + cellRes.status);
  }
  Alley.cells = new Uint16Array(await cellRes.arrayBuffer());
  Alley.segments = Alley.meta.segments;
  for (const seg of Alley.segments) {
    seg.length = seg.end_m - seg.start_m;
    seg.wallIndex = seg.wall === "west" ? 0 : 1;
    seg.dose = 0;
    if (seg.uv !== undefined) {
      seg.dose = effectiveDose(seg.uv, seg.sky_view);
    }
  }
  Alley.ranked = Alley.segments.filter(isListable).sort(byDoseDescending);
  Alley.dots = await loadDots(DATA_DIR + "dots.png", Alley.meta.points);
}

function isListable(seg) {
  if (seg.uv === undefined) {
    return false;
  }
  if (seg.length < MIN_LIST_LENGTH_M) {
    return false;
  }
  return seg.measured_share >= MIN_MEASURED_SHARE;
}

function byDoseDescending(a, b) {
  return b.dose - a.dose;
}

function effectiveDose(uvDirect, skyView) {
  return uvDirect + DIFFUSE_UV_PER_SKY_VIEW * skyView;
}

function segmentById(id) {
  for (const seg of Alley.segments) {
    if (seg.id === id) {
      return seg;
    }
  }
  return null;
}

function segmentAt(wallIndex, s) {
  for (const seg of Alley.segments) {
    if (seg.wallIndex === wallIndex && s >= seg.start_m && s < seg.end_m) {
      return seg;
    }
  }
  return null;
}

function cellValue(wallIndex, field, s, z) {
  const m = Alley.meta;
  const cols = m.cell_cols;
  const rows = m.cell_rows;
  let col = Math.floor((s - m.cell_s0) / m.cell_m);
  let row = Math.floor(z / m.cell_m);
  col = Math.min(cols - 1, Math.max(0, col));
  row = Math.min(rows - 1, Math.max(0, row));
  const fieldIndex = m.cell_fields.indexOf(field);
  const offset = ((wallIndex * m.cell_fields.length + fieldIndex) * rows + row) * cols + col;
  return Alley.cells[offset] / m.cell_scale[fieldIndex];
}

function spotAt(wallIndex, s, z) {
  const spot = {
    wallIndex: wallIndex,
    s: s,
    z: z,
    hours: cellValue(wallIndex, "sun_hours", s, z),
    uv: cellValue(wallIndex, "uv", s, z),
    sky: cellValue(wallIndex, "sky_view", s, z),
    uvSeason: [],
    hoursSeason: [],
  };
  for (const name of ["winter", "spring", "summer", "autumn"]) {
    spot.uvSeason.push(cellValue(wallIndex, "uv_" + name, s, z));
    spot.hoursSeason.push(cellValue(wallIndex, "hours_" + name, s, z));
  }
  spot.dose = effectiveDose(spot.uv, spot.sky);
  return spot;
}

async function loadDots(url, n) {
  const res = await fetch(url);
  if (!res.ok) {
    throw new Error(url + ": HTTP " + res.status);
  }
  const blob = await res.blob();
  const img = await createImageBitmap(blob, { premultiplyAlpha: "none", colorSpaceConversion: "none" });
  const canvas = document.createElement("canvas");
  canvas.width = img.width;
  canvas.height = img.height;
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  ctx.drawImage(img, 0, 0);
  const px = ctx.getImageData(0, 0, img.width, img.height).data;
  img.close();
  const bytes = new Uint8Array(9 * n);
  let j = 0;
  for (let k = 0; j < bytes.length; k += 4) {
    bytes[j] = px[k];
    j += 1;
    if (j < bytes.length) {
      bytes[j] = px[k + 1];
      j += 1;
    }
    if (j < bytes.length) {
      bytes[j] = px[k + 2];
      j += 1;
    }
  }
  const cm = new Int16Array(bytes.buffer, 0, 3 * n);
  const position = new Float32Array(3 * n);
  const info = new Uint8Array(4 * n);
  for (let i = 0; i < n; i++) {
    position[3 * i] = cm[n + i] / 100;
    position[3 * i + 1] = cm[2 * n + i] / 100;
    position[3 * i + 2] = -cm[i] / 100;
    info[4 * i] = bytes[6 * n + i];
    info[4 * i + 1] = bytes[7 * n + i];
    info[4 * i + 2] = bytes[8 * n + i];
  }
  return { n: n, position: position, info: info, bytes: blob.size };
}
