const STORAGE_PREFIX = "balmy-paint:v1:seg:";
const SAVE_DELAY_MS = 600;
const START_COLOUR = 9;
const SEASON_NAMES = ["Win", "Spr", "Sum", "Aut"];

const state = {
  view: null,
  paint: null,
  seg: null,
  spot: null,
  place: null,
  other: null,
  otherPlace: null,
  years: 0,
  saveTimer: 0,
  renderQueued: false,
};

const t0 = performance.now();

window.toy = {
  ready: false,
  loadMs: 0,
  error: null,
  state: state,
};

start().catch((err) => {
  window.toy.error = String(err);
  document.getElementById("loading").textContent = "The alley did not load: " + err.message;
  console.error(err);
});

async function start() {
  await loadAlley();
  state.view = new AlleyView(document.getElementById("gl"), pickFromView);
  state.paint = new PaintCanvas(document.getElementById("paint"), paintChanged);
  state.paint.colour = START_COLOUR;
  buildPalette();
  buildList();
  bindControls();
  document.getElementById("loading").style.display = "none";
  selectSegment(Alley.ranked[0], null, false);
  window.toy.loadMs = performance.now() - t0;
  window.toy.ready = true;
  window.toy.selectSegment = (id) => selectSegment(segmentById(id), null, true);
  window.toy.setYear = setYear;
  window.toy.frames = () => state.view.frames;
}

function buildPalette() {
  const box = document.getElementById("palette");
  PIGMENTS.forEach((p, i) => {
    const b = document.createElement("button");
    b.type = "button";
    b.className = "swatch";
    b.title = p.name + " (" + p.code + ")";
    b.setAttribute("aria-label", p.name);
    b.style.background = "rgb(" + p.rgb.join(",") + ")";
    b.dataset.colour = String(i + 1);
    if (i + 1 === START_COLOUR) {
      b.classList.add("on");
    }
    b.addEventListener("click", () => {
      state.paint.colour = i + 1;
      markOn(box.querySelectorAll(".swatch"), b);
      updatePaintNote();
    });
    box.appendChild(b);
  });
  updatePaintNote();
}

function buildList() {
  const sel = document.getElementById("segList");
  const first = document.createElement("option");
  first.value = "";
  first.textContent = "All wall segments, sunniest first…";
  sel.appendChild(first);
  for (const seg of Alley.ranked) {
    const o = document.createElement("option");
    o.value = String(seg.id);
    o.textContent = segmentLabel(seg) + " · " + Math.round(seg.sun_hours) + " h sun";
    sel.appendChild(o);
  }
  sel.addEventListener("change", () => {
    if (sel.value !== "") {
      selectSegment(segmentById(Number(sel.value)), null, true);
    }
  });
}

function bindControls() {
  document.querySelectorAll("[data-pick]").forEach((b) => {
    b.addEventListener("click", () => selectSegment(pickByKind(b.dataset.pick), null, true));
  });
  const tools = document.querySelectorAll("[data-tool]");
  tools.forEach((b) => {
    b.addEventListener("click", () => {
      state.paint.tool = b.dataset.tool;
      markOn(tools, b);
    });
  });
  const sizes = document.querySelectorAll("[data-size]");
  sizes.forEach((b) => {
    b.addEventListener("click", () => {
      state.paint.size = Number(b.dataset.size);
      markOn(sizes, b);
    });
  });
  document.getElementById("undo").addEventListener("click", () => state.paint.undo());
  document.getElementById("clear").addEventListener("click", () => state.paint.clear());
  document.getElementById("year").addEventListener("input", (e) => setYear(Number(e.target.value)));
  const sunToggle = document.getElementById("sunToggle");
  sunToggle.addEventListener("click", () => {
    sunToggle.classList.toggle("on");
    state.view.setSunMap(sunToggle.classList.contains("on"));
  });
  document.getElementById("resetView").addEventListener("click", () => state.view.overview());
  window.addEventListener("resize", () => {
    state.paint.fitCss();
  });
}

function pickByKind(kind) {
  const list = Alley.ranked;
  if (kind === "sunniest") {
    return list[0];
  }
  if (kind === "shadiest") {
    return list[list.length - 1];
  }
  if (kind === "typical") {
    return list[Math.floor(list.length / 2)];
  }
  return list[Math.floor(Math.random() * list.length)];
}

function pickFromView(wallIndex, s, z) {
  const seg = segmentAt(wallIndex, s);
  if (seg) {
    selectSegment(seg, { s: s, z: z }, true);
  }
}

function selectSegment(seg, at, fly) {
  if (!seg) {
    return;
  }
  saveNow();
  let s = (seg.start_m + seg.end_m) / 2;
  let z = 1.5;
  if (at) {
    s = at.s;
    z = at.z;
  }
  state.seg = seg;
  state.spot = spotAt(seg.wallIndex, s, z);
  const saved = loadSaved(seg.id);
  if (saved) {
    state.place = { wallIndex: seg.wallIndex, s0: saved.s0, len: saved.len };
  }
  if (!saved) {
    state.place = windowAround(seg, s);
  }
  state.other = comparisonFor(seg);
  state.otherPlace = stretchedPlace(state.other, state.place.len);
  let savedMap = null;
  if (saved) {
    savedMap = saved.map;
  }
  state.paint.setPlace(state.place, savedMap);
  document.getElementById("segList").value = String(seg.id);
  if (fly) {
    state.view.showSpot(state.spot);
  }
  if (!fly) {
    state.view.marker.visible = false;
  }
  showSpotInfo();
  renderAll();
}

function windowAround(seg, s) {
  const len = Math.min(seg.length, MAX_WINDOW_M);
  let s0 = s - len / 2;
  s0 = Math.max(seg.start_m, Math.min(seg.end_m - len, s0));
  return { wallIndex: seg.wallIndex, s0: s0, len: len };
}

function stretchedPlace(seg, len) {
  const used = Math.min(seg.length, len);
  return { wallIndex: seg.wallIndex, s0: seg.start_m + (seg.length - used) / 2, len: used };
}

function comparisonFor(seg) {
  const shadiest = Alley.ranked[Alley.ranked.length - 1];
  if (seg.id === shadiest.id) {
    return Alley.ranked[0];
  }
  return shadiest;
}

function setYear(y) {
  state.years = y;
  document.getElementById("year").value = String(y);
  document.getElementById("yearOut").textContent = String(y);
  renderAll();
}

function paintChanged() {
  scheduleSave();
  if (state.renderQueued) {
    return;
  }
  state.renderQueued = true;
  requestAnimationFrame(() => {
    state.renderQueued = false;
    renderAll();
  });
}

function renderAll() {
  state.paint.render(state.years);
  state.view.setPaint(state.seg.id, state.place, state.paint.overlay);
  renderComparison();
  updateFadeNote();
}

function renderComparison() {
  const here = document.getElementById("cmpHere");
  const there = document.getElementById("cmpThere");
  drawAgedInto(here, state.place);
  drawAgedInto(there, state.otherPlace);
  document.getElementById("capHere").textContent = "This wall, " + segmentLabel(state.seg) + ": " + Math.round(state.seg.sun_hours) + " h sun, UV " + Math.round(state.seg.uv) + " a year";
  let otherTitle = "Shadiest wall";
  if (state.other.id === Alley.ranked[0].id) {
    otherTitle = "Sunniest wall";
  }
  document.getElementById("capThere").textContent = otherTitle + ", " + segmentLabel(state.other) + ": " + Math.round(state.other.sun_hours) + " h sun, UV " + Math.round(state.other.uv) + " a year";
}

function drawAgedInto(canvas, place) {
  const w = state.paint.w;
  const h = state.paint.h;
  if (canvas.width !== w || canvas.height !== h) {
    canvas.width = w;
    canvas.height = h;
  }
  const ctx = canvas.getContext("2d");
  const image = ctx.createImageData(w, h);
  const overlay = new ImageData(w, h);
  renderAged(state.paint.map, w, h, place, state.years, image, overlay);
  ctx.putImageData(image, 0, 0);
}

function showSpotInfo() {
  const seg = state.seg;
  const spot = state.spot;
  const box = document.getElementById("spot");
  const maxHours = Math.max(1, Math.max.apply(null, spot.hoursSeason));
  let bars = "";
  spot.hoursSeason.forEach((h, i) => {
    const px = Math.round(22 * h / maxHours);
    bars += "<div><span style=\"height:" + px + "px\"></span>" + SEASON_NAMES[i] + " " + Math.round(h) + "</div>";
  });
  box.innerHTML =
    "<b>" + segmentLabel(seg) + "</b>, faces " + compass(seg.facing_azimuth_deg) + ", " + seg.length.toFixed(1) + " m long<br>" +
    "This spot (" + spot.z.toFixed(1) + " m up): <b>" + Math.round(spot.hours) + " h</b> of direct sun a year, UV dose <b>" + Math.round(spot.uv) + "</b>, sky view " + spot.sky.toFixed(2) + "<br>" +
    "Whole segment: " + Math.round(seg.sun_hours) + " h, UV " + Math.round(seg.uv) + ". Hours of sun by season:" +
    "<div class=\"seasons\">" + bars + "</div>";
}

function updateFadeNote() {
  const used = usedPigments();
  const box = document.getElementById("fadeNote");
  if (used.length === 0) {
    box.textContent = "Paint something, then move the years.";
    return;
  }
  const hereRel = state.seg.dose / REFERENCE_DOSE;
  const thereRel = state.other.dose / REFERENCE_DOSE;
  const parts = [];
  for (const bws of distinctBws(used)) {
    const names = [];
    for (const k of used) {
      if (PIGMENTS[k - 1].bws === bws) {
        names.push(PIGMENTS[k - 1].name.toLowerCase());
      }
    }
    const sample = { bws: bws };
    const here = Math.round(100 * pigmentLoss(sample, hereRel, state.years));
    const there = Math.round(100 * pigmentLoss(sample, thereRel, state.years));
    parts.push(capitalise(names.join(", ")) + " (Blue Wool " + bws + "): " + here + "% faded here, " + there + "% there");
  }
  box.textContent = "After " + state.years + " years. " + parts.join(". ") + ".";
}

function distinctBws(used) {
  const out = [];
  for (const k of used) {
    const bws = PIGMENTS[k - 1].bws;
    if (out.indexOf(bws) < 0) {
      out.push(bws);
    }
  }
  return out.sort((a, b) => a - b);
}

function capitalise(text) {
  return text.charAt(0).toUpperCase() + text.slice(1);
}

function usedPigments() {
  const seen = new Set();
  const map = state.paint.map;
  for (let i = 0; i < map.length; i++) {
    if (map[i] !== 0) {
      seen.add(map[i]);
    }
  }
  return Array.from(seen).sort((a, b) => a - b);
}

function updatePaintNote() {
  const p = PIGMENTS[state.paint.colour - 1];
  document.getElementById("paintNote").textContent = p.name + " (" + p.code + "), lightfastness Blue Wool " + p.bws + " of 8.";
}

function segmentLabel(seg) {
  const side = seg.wall === "west" ? "West" : "East";
  return side + " " + seg.kind + " " + seg.name.replace(/^[WE]-plain-/, "") + " (" + seg.start_m.toFixed(1) + "–" + seg.end_m.toFixed(1) + " m)";
}

function compass(az) {
  const names = ["north", "north-east", "east", "south-east", "south", "south-west", "west", "north-west"];
  return names[Math.round(az / 45) % 8];
}

function markOn(list, on) {
  list.forEach((b) => b.classList.remove("on"));
  on.classList.add("on");
}

function scheduleSave() {
  clearTimeout(state.saveTimer);
  state.saveTimer = setTimeout(saveNow, SAVE_DELAY_MS);
}

function saveNow() {
  clearTimeout(state.saveTimer);
  if (!state.seg || !state.paint.map) {
    return;
  }
  const key = STORAGE_PREFIX + state.seg.id;
  try {
    if (state.paint.isEmpty()) {
      localStorage.removeItem(key);
      return;
    }
    const record = { s0: state.place.s0, len: state.place.len, map: encodeMap(state.paint.map) };
    localStorage.setItem(key, JSON.stringify(record));
  } catch (err) {
    console.warn("painting not saved", err);
  }
}

function loadSaved(id) {
  try {
    const text = localStorage.getItem(STORAGE_PREFIX + id);
    if (!text) {
      return null;
    }
    const record = JSON.parse(text);
    return { s0: record.s0, len: record.len, map: decodeMap(record.map) };
  } catch (err) {
    return null;
  }
}

function encodeMap(map) {
  let out = "";
  let i = 0;
  while (i < map.length) {
    let run = 1;
    while (i + run < map.length && map[i + run] === map[i] && run < 4000) {
      run += 1;
    }
    out += map[i].toString(36) + run.toString(36) + ".";
    i += run;
  }
  return out;
}

function decodeMap(text) {
  const parts = text.split(".");
  const values = [];
  for (const part of parts) {
    if (part.length < 2) {
      continue;
    }
    const value = parseInt(part[0], 36);
    const run = parseInt(part.slice(1), 36);
    for (let k = 0; k < run; k++) {
      values.push(value);
    }
  }
  return Uint8Array.from(values);
}
