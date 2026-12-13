// freeride: Version B · Free ride: steer anywhere on your side of the street, pedal, brake and lean; a person you jump must be cleared, head and all
"use strict";

// The bike: the bars set a lean, the lean turns the bike (yaw rate g·tan(lean)/speed, so the faster you go the wider the
// turn), the heading carries you across the street. Let go and the bike straightens up along the street by itself.
// The lanes are only markings: where you are across the street decides which band you are in (sidewalk, door zone
// within 1 m of the parked cars, the middle, the centre line), and the traffic, the doors and the debrief read that.
const FREE_V_MAX = 9, FREE_V_START = 6, FREE_PEDAL = 2.6, FREE_BRAKE = 7, FREE_COAST = 0.25;   // m/s; m/s² pedalling, braking, rolling to a stop
const FREE_CAST = 0.8, FREE_SLING = 0.7;   // a leg in a cast pedals weaker; one arm in a sling leans less
const FREE_LEAN_MAX = 0.7, FREE_LEAN_RATE = 8, FREE_TURN_MAX = 1.6, FREE_YAW_MAX = 0.75, FREE_STRAIGHTEN = 1.8, FREE_G = 9.81, FREE_DEAD = 0.05;
const FREE_STEER_RATE = 9, FREE_WALL_DAMP = 8;   // how fast keys and fingers move the bars; how fast a wall turns the heading along it
const FREE_LEFT = 0.7, FREE_WALK_MAX = 3.0, FREE_ZONE = 1.0, FREE_BACK_HIT = 0.6, FREE_CORNER = 0.25, FREE_BUMP_GAP = 0.4;   // over the centre line; in from the kerb; the door zone band; riding into a parked car's back (more than a corner of it); seconds between bump sounds
const FREE_HEAD_CLEAR = 0.1, FREE_HEAD_BAND = 0.35, FREE_REACT = 2.2;   // clear a person's head by this much; this far below the top of the head your wheel clips it; seconds they rub it
const FREE_SHOUTS = ["OI!", "MY HEAD!", "HEY!", "OW OW!"], FREE_SENSE_HEAD = -8;
const FREE_CAM_TURN = 3, FREE_CAM_LOOK = 14, FREE_CAM_ROLL = 0.12, FREE_CHASE_SIDE = 0.9;
const FREE_DRAG_PX = 90, FREE_DRAG_TOP = 0.5, FREE_SWIPE_UP = 40, FREE_SWIPE_MS = 400, FREE_TILT_FULL = 25;   // full steer per drag; drags steer below this share of the screen; a swipe up this far, this quick, jumps; degrees of tilt for full steer
const FREE_RECORDS = "dash-free-records", FREE_TILT_KEY = "dash-free-tilt";
const FREE_TOUCH = PHONE || matchMedia("(pointer: coarse)").matches;
const FREE_KEYS = { ArrowLeft: "left", KeyA: "left", ArrowRight: "right", KeyD: "right", ArrowUp: "pedal", KeyW: "pedal", ArrowDown: "brake", KeyS: "brake" };
const FREE_HINT_KEYS = "← → steer · ↑ pedal · ↓ brake · space jump", FREE_HINT_TOUCH = "drag to steer · hold BRAKE · swipe up or JUMP";

let freeRide = false;   // set by the start card's Free ride row, kept through Retry and Next level, cleared when the menu shows
const freeIn = { left: false, right: false, pedal: false, brake: false, brakeBtn: false, drag: 0, tilt: 0, tiltOn: store.get(FREE_TILT_KEY, false), tiltZero: null, steer: 0, touch: null, pilot: null, pilotV: FREE_V_MAX };
HIT_NAMES.head = "someone's head";
WORDS.head = ["BONK!", "OOPS!", "SORRY!"];
SENSE_EVENT.head = FREE_SENSE_HEAD;
STRIP_MARKS.head = ["H", "#ff9f5e"];
rider.rotation.order = "YXZ";
fp.rotation.order = "YXZ";

function freeOn() {
  return run !== null && run.free === true;
}
function freeSeedKey(key) {
  if (freeRide && key) {
    return "free:" + key;
  }
  return key;
}
function freeStart() {
  P.v = FREE_V_START; P.yaw = 0; P.leanF = 0; P.camYaw = 0; P.freeWalk = false; P.freeBeside = false; P.freeBumpT = 0;
  P.x = laneX(1, P.s); P.lane = P.prevLane = 1;
  cam.x = P.x; cam.lx = P.x;
  freeIn.brakeBtn = false; freeIn.drag = 0; freeIn.steer = 0; freeIn.tiltZero = null; freeIn.touch = null;   // keys still held stay held
  popText("FREE RIDE", 2600, FREE_TOUCH ? FREE_HINT_TOUCH : FREE_HINT_KEYS);
}

// ---------------------------------------------------------------- the bike each step
function freeMove(dt) {   // speed, lean, heading and where you are; true if it ended the attempt
  const riding = P.onCar !== null && !P.onCar.shrug;
  const steer = freeSteer(dt);
  let a = -FREE_COAST;
  if (!P.air && freePedalling()) {
    a += FREE_PEDAL * (hurt("leg") ? FREE_CAST : 1);
  }
  if (!P.air && freeBraking()) {
    a -= FREE_BRAKE;
  }
  P.v = Math.max(0, Math.min(FREE_V_MAX, P.v + a * dt));
  const limit = FREE_LEAN_MAX * (hurt("arm") ? FREE_SLING : 1);
  let target = steer * limit;
  if (Math.abs(steer) < FREE_DEAD) {
    target = Math.max(-limit, Math.min(limit, -P.yaw * FREE_STRAIGHTEN));
  }
  if (riding) {
    target = 0;
  }
  P.leanF += (target - P.leanF) * smooth(dt, FREE_LEAN_RATE);
  if (!P.air && !riding) {
    const turn = FREE_G * Math.tan(P.leanF) / Math.max(1, P.v) * Math.min(1, P.v);
    P.yaw += Math.max(-FREE_TURN_MAX, Math.min(FREE_TURN_MAX, turn)) * dt;
    P.yaw = Math.max(-FREE_YAW_MAX, Math.min(FREE_YAW_MAX, P.yaw));
  }
  if (riding) {
    P.yaw *= Math.exp(-dt * FREE_LEAN_RATE);
    P.x += (P.onCar.x - P.x) * smooth(dt, 10);
  }
  const ds = P.v * Math.cos(P.yaw) * dt;
  P.s += ds; P.dist += ds;
  P.x -= P.v * Math.sin(P.yaw) * dt;
  P.freeBumpT = Math.max(0, P.freeBumpT - dt);
  freeWalls(dt);
  if (P.dead) {
    return true;
  }
  freeKerb();
  P.lane = freeLaneOf(P.x, P.s);
  return false;
}
function freeSteer(dt) {   // -1 full right to 1 full left: keys, a finger dragged on the lower screen, the phone's tilt, or the test pilot
  let want = (freeIn.left ? 1 : 0) - (freeIn.right ? 1 : 0) + freeIn.drag;
  if (freeIn.tiltOn) {
    want += freeIn.tilt;
  }
  if (freeIn.pilot !== null) {
    want = freePilot(freeIn.pilot);
  }
  want = Math.max(-1, Math.min(1, want));
  freeIn.steer += (want - freeIn.steer) * smooth(dt, FREE_STEER_RATE);
  return freeIn.steer;
}
function freePedalling() {
  if (freeIn.pilot !== null) {
    return P.v < freeIn.pilotV;
  }
  return freeIn.pedal || (FREE_TOUCH && !freeIn.brakeBtn);   // on a phone the bike pedals by itself until you brake
}
function freeBraking() {
  return freeIn.brake || freeIn.brakeBtn;
}
function freeWalls(dt) {   // the centre line, the building side of the sidewalk, and the scanned parked cars
  const minX = laneX(2, P.s) - FREE_LEFT, maxX = kerbRightAt(P.s) + FREE_WALK_MAX;
  if (P.x < minX) {
    P.x = minX;
    if (P.yaw > 0) { P.yaw *= Math.exp(-dt * FREE_WALL_DAMP); }
  }
  if (P.x > maxX) {
    P.x = maxX;
    if (P.yaw < 0) { P.yaw *= Math.exp(-dt * FREE_WALL_DAMP); }
  }
  const car = freeParkedCar();
  const beside = P.freeBeside;
  P.freeBeside = car !== null;
  if (car === null || P.y >= KERB_OVER) {
    return;
  }
  const into = P.x - (car.inner - BIKE_HALF);
  if (P.s - car.s0 < FREE_BACK_HIT && into > FREE_CORNER && !beside && P.hurtT <= 0) {   // square into its back, not just its corner
    crash({ kind: "car", lane: 0, s: car.s0, len: car.len, h: car.h });
    return;
  }
  const mid = (car.inner + car.outer) / 2;
  let side = 1;
  if (P.x < mid) {
    side = -1;
  }
  freeSideBump(side > 0 ? car.outer : car.inner, 0, side);
}
function freeParkedCar() {   // the scanned parked car on the right you are in (off the kerb side, from its inner edge to the kerb), or null
  for (const g of segs) {
    for (const c of g.d.level.cars) {
      if (c.side !== "right" || P.s <= g.S + c.s0 || P.s - 1.2 >= g.S + c.s1) {
        continue;
      }
      const outer = Math.min(c.outer, kerbRightAt(P.s));
      if (P.x > c.inner - BIKE_HALF && P.x < outer + BIKE_HALF) {
        return { s0: g.S + c.s0, len: c.s1 - c.s0, h: c.h, inner: c.inner, outer };
      }
    }
  }
  return null;
}
function freeSideBump(edge, reach, side) {   // brushed something side-on: back out to its side, the heading turned along it
  if (side === undefined) {
    side = P.x >= edge ? 1 : -1;
  }
  P.x = edge + side * (reach + BIKE_HALF + 0.02);
  if (-Math.sin(P.yaw) * side < 0) {
    P.yaw *= 0.3;
  }
  if (P.freeBumpT <= 0) {
    P.freeBumpT = FREE_BUMP_GAP; shake = Math.max(shake, 0.2); sfx("bonk");
  }
}
function freeKerb() {   // a little hop up the kerb or down off it, wherever you cross it
  const walk = P.x > kerbRightAt(P.s);
  if (walk === P.freeWalk) {
    return;
  }
  P.freeWalk = walk;
  if (!P.air) {
    P.vy = walk ? KERB_UP_V : KERB_DOWN_V; P.air = true; P.coyote = 0; P.takeoffY = P.y;
  }
  if (!walk) {
    return;
  }
  sfx("swish");
  for (const o of objs) {
    if (o.kind === "person" && o.onWalk === 1 && Math.abs(o.s - P.s) < 4) { o.dodged = true; o.dodge = 1.1; o.dx = 1.1; }   // nobody gets landed on
  }
  if (!walkNoted) { walkNoted = true; store.set("dash-walknote", true); popText("SIDEWALK", 2600, "illegal in SF: 3 s free, then it costs coins"); }
}
function freeLaneOf(x, s) {   // which band of the street you are in: the sidewalk, the door zone (any part of you within 1 m of the parked cars), the middle, the centre line
  if (x > kerbRightAt(s)) {
    return SIDEWALK;
  }
  if (x > laneX(0, s) + 0.85 - FREE_ZONE - BIKE_HALF) {
    return 0;
  }
  if (x > (laneX(1, s) + laneX(2, s)) / 2) {
    return 1;
  }
  return 2;
}
function freeLean() {   // the rider and bike lean as the bike does
  P.lean = P.leanF;
}

// ---------------------------------------------------------------- people: clear them, or clip their head
function freeOverPerson(o) {   // over or into a person in a free ride: true if handled here (cleared, or their head clipped), false for the usual crash
  const top = o.mesh.position.y + o.h;
  if (P.y >= top + FREE_HEAD_CLEAR || o.clipped) {
    return true;
  }
  if (P.y < top - FREE_HEAD_BAND || P.hurtT > 0) {
    return false;
  }
  freeClipHead(o, top);
  return true;
}
function freeClipHead(o, top) {   // your wheel caught their head: they stagger, rub it and shout; you lose street sense and take a light crash
  o.clipped = true; o.react = FREE_REACT; o.wait = Math.max(o.wait, FREE_REACT);
  const props = new THREE.Group();
  props.position.y = o.h + 0.3;
  const bang = sprite("!", "#ffd23f");
  bang.scale.set(1.3, 0.4, 1); bang.position.y = 0.25; props.add(bang);
  for (let k = 0; k < 3; k++) {
    const star = sprite("★", "#ffe066");
    const a = k * Math.PI * 2 / 3;
    star.scale.set(0.8, 0.25, 1); star.position.set(Math.cos(a) * 0.3, 0, Math.sin(a) * 0.3); props.add(star);
  }
  o.mesh.add(props); o.props = props;
  const w = sprite(pick(FREE_SHOUTS), "#ffb36b");
  w.position.set(o.x, top + 0.9, -(o.s + o.len / 2)); scene.add(w); fx.push({ m: w, word: true, t: 0, life: 1.3 });
  markEvent("head");
  crash({ kind: "head", lane: o.lane, s: o.s, len: o.len, h: o.h });
}
function freeReact(o, dt) {   // from updatePerson: the stagger and the hand rubbing the head
  o.react = Math.max(0, o.react - dt);
  const k = o.react / FREE_REACT, t = FREE_REACT - o.react, u = o.mesh.userData;
  o.mesh.rotation.z = Math.sin(t * 13) * 0.2 * k;
  u.armR.rotation.x = -2.8 + Math.sin(t * 20) * 0.25;
  u.armR.rotation.z = 0.35;
  o.props.rotation.y += dt * 5;
  if (o.react > 0) {
    return;
  }
  o.mesh.rotation.z = 0; u.armR.rotation.z = 0; u.armR.rotation.x = 0;
  o.mesh.remove(o.props); dropSprites(o.props);
}

// ---------------------------------------------------------------- the camera: behind you along your heading
function freeCamera(dt, s, x, y) {
  P.camYaw += (P.yaw - P.camYaw) * smooth(dt, FREE_CAM_TURN);
  const sn = Math.sin(P.camYaw), cs = Math.cos(P.camYaw), back = CAM_BACK + cam.roof * ROOF_BACK;
  let side = 0;
  if (camMode === "chase") {
    side = FREE_CHASE_SIDE;
  }
  cam.x += (x + sn * back + cs * side - cam.x) * smooth(dt, 10);
  cam.y += (3.5 + y * 0.6 + cam.roof * ROOF_LIFT - cam.y) * smooth(dt, 4);
  cam.ly += (0.9 + y * 0.5 - cam.ly) * smooth(dt, 4);
  cam.lx = x - sn * FREE_CAM_LOOK;
  camera.position.set(cam.x, cam.y, -s + cs * back - sn * side);
  if (shake > 0) { camera.position.x += (rand() - 0.5) * shake; camera.position.y += (rand() - 0.5) * shake; shake = Math.max(0, shake - dt * 2); }
  camera.lookAt(cam.lx, cam.ly, -s - cs * FREE_CAM_LOOK);
  camera.rotateZ(P.lean * FREE_CAM_ROLL);
  if (hurt("head")) { camera.rotateZ(Math.sin(runT * 1.7) * 0.025); }
  const fov = (camera.aspect < 1 ? 82 : 68) + (P.v - FREE_V_START) * 0.6;
  camera.fov += (fov - camera.fov) * Math.min(1, dt * 2); camera.updateProjectionMatrix();
  groundPlane.position.z = -s;
}
function freeLook() {   // POV: look where the bike is heading
  return -Math.sin(P.yaw) * 12;
}

// ---------------------------------------------------------------- input: keys, a finger, the tilt, the two buttons
function freeKey(e) {   // from the keydown handler: steering, pedal and brake keys held, space jumps; true if it was one of them
  if (!freeOn() || (mode !== "ride" && mode !== "paused")) {
    return false;
  }
  if (e.code === "Space") {
    e.preventDefault();
    if (mode === "ride" && !e.repeat) { input.jump = 1; }
    return true;
  }
  const what = FREE_KEYS[e.code];
  if (what === undefined) {
    return false;
  }
  e.preventDefault();
  freeIn[what] = true;
  return true;
}
addEventListener("keyup", (e) => {
  const what = FREE_KEYS[e.code];
  if (what !== undefined) {
    freeIn[what] = false;
  }
});
addEventListener("blur", () => {
  freeIn.left = false; freeIn.right = false; freeIn.pedal = false; freeIn.brake = false; freeIn.brakeBtn = false; freeIn.drag = 0;
});
addEventListener("pointerdown", (e) => {
  if (!freeOn() || mode !== "ride" || (e.target.closest && e.target.closest("button, a, .settings"))) {
    return;
  }
  freeIn.touch = { id: e.pointerId, x0: e.clientX, y0: e.clientY, t0: performance.now(), steer: e.clientY > innerHeight * FREE_DRAG_TOP, jumped: false };
});
addEventListener("pointermove", (e) => {
  const t = freeIn.touch;
  if (t === null || t.id !== e.pointerId || !freeOn() || mode !== "ride") {
    return;
  }
  const dx = e.clientX - t.x0, dy = e.clientY - t.y0;
  if (!t.jumped && dy < -FREE_SWIPE_UP && -dy > Math.abs(dx) * 1.2 && performance.now() - t.t0 < FREE_SWIPE_MS) {
    t.jumped = true; input.jump = 1;
  }
  if (!t.steer) {
    return;
  }
  if (dx > FREE_DRAG_PX) {
    t.x0 = e.clientX - FREE_DRAG_PX;
  }
  if (dx < -FREE_DRAG_PX) {
    t.x0 = e.clientX + FREE_DRAG_PX;
  }
  freeIn.drag = -(e.clientX - t.x0) / FREE_DRAG_PX;
});
for (const type of ["pointerup", "pointercancel"]) {
  addEventListener(type, (e) => {
    if (freeIn.touch !== null && freeIn.touch.id === e.pointerId) {
      freeIn.touch = null; freeIn.drag = 0;
    }
  });
}
function freeHoldBrake(on) {
  freeIn.brakeBtn = on;
  $("freeBrake").classList.toggle("on", on);
}
$("freeBrake").addEventListener("pointerdown", (e) => { e.preventDefault(); $("freeBrake").setPointerCapture(e.pointerId); freeHoldBrake(true); });
for (const type of ["pointerup", "pointercancel", "lostpointercapture"]) {
  $("freeBrake").addEventListener(type, () => freeHoldBrake(false));
}
$("freeJump").addEventListener("pointerdown", (e) => {
  e.preventDefault();
  if (mode === "ride") { input.jump = 1; }
});
function freePadTick() {   // the brake and jump buttons show on a touch screen while you ride free
  const want = FREE_TOUCH && freeOn() && mode === "ride";
  if ($("freePad").hidden === want) {
    $("freePad").hidden = !want;
  }
  requestAnimationFrame(freePadTick);
}
requestAnimationFrame(freePadTick);
addEventListener("deviceorientation", (e) => {
  if (!freeIn.tiltOn || e.gamma === null) {
    return;
  }
  const turned = screen.orientation ? screen.orientation.angle : 0;
  let v = e.gamma;
  if (turned === 90) { v = e.beta; }
  if (turned === 270) { v = -e.beta; }
  if (freeIn.tiltZero === null) {
    freeIn.tiltZero = v;
  }
  freeIn.tilt = Math.max(-1, Math.min(1, -(v - freeIn.tiltZero) / FREE_TILT_FULL));
});
function setTilt(on) {   // Settings: tilt steering for the free ride (iPhones ask first)
  if (on && typeof DeviceOrientationEvent !== "undefined" && typeof DeviceOrientationEvent.requestPermission === "function") {
    DeviceOrientationEvent.requestPermission().then((answer) => applyTilt(answer === "granted")).catch(() => applyTilt(false));
    return;
  }
  applyTilt(on);
}
function applyTilt(on) {
  freeIn.tiltOn = on; freeIn.tiltZero = null; freeIn.tilt = 0;
  store.set(FREE_TILT_KEY, on);
  $("tiltOn").classList.toggle("on", on); $("tiltOff").classList.toggle("on", !on);
}
$("tiltOn").onclick = () => setTilt(true);
$("tiltOff").onclick = () => setTilt(false);
applyTilt(freeIn.tiltOn);

// ---------------------------------------------------------------- the start card row and its records
function fillFree(el) {   // Version B: the five Rev8 streets and Endless, all open, with their own records
  el.textContent = "";
  const label = document.createElement("span");
  label.textContent = "Version B · Free ride"; el.append(label);
  const recs = store.get(FREE_RECORDS, {});
  for (let i = 0; i < levelList("rev8").length; i++) {
    const rec = recs[levelKey("rev8", i)], b = document.createElement("button");
    b.type = "button"; b.textContent = String(i + 1);
    if (rec && rec.stars > 0) {
      b.textContent += " " + "★".repeat(rec.stars);
    }
    b.title = REV8_SHORT[REV8_ORDER[i]];
    b.onclick = () => startFree("level", ["rev8", i]);
    el.append(b);
  }
  const endless = document.createElement("button");
  endless.type = "button"; endless.textContent = "Endless";
  endless.onclick = () => startFree("endless");
  el.append(endless);
}
function startFree(kind, arg) {
  freeRide = true;
  start(kind, arg);
}

// ---------------------------------------------------------------- test hooks: #free (steer, brake, pedal, jump, kerb, door zone, roofs, a car from behind), #freehead (a person: walked into, cleared, clipped)
function freePilot(tx) {   // tests only: steer towards a line across the street
  const yawWant = Math.max(-0.35, Math.min(0.35, (P.x - tx) * 0.3));
  return Math.max(-1, Math.min(1, (yawWant - P.yaw) * 4));
}
function freeTick(n, each) {   // n steps of 1/30 s, four physics steps each
  for (let k = 0; k < n && mode === "ride"; k++) {
    if (each) { each(k); }
    for (let j = 0; j < 4 && mode === "ride"; j++) { update(1 / 120); }
    updateFx(1 / 30); updateCamera(1 / 30);
  }
}
function freeQuiet() {
  for (const o of objs) { scene.remove(o.mesh); }
  objs.length = 0; nextPat = P.s + 400; nextPasser = 999; nextWalker = 999;
}
function freeTest(hash) {
  freeRide = true;
  if (hash === "#freehead") {
    freeTestHead();
    return;
  }
  const out = [];
  startFree("level", ["rev8", 0]); freeQuiet(); P.v = FREE_V_MAX;
  let peak = 0, lean = 0;
  const x0 = P.x;
  freeIn.right = true;
  freeTick(30, () => { peak = Math.max(peak, Math.abs(FREE_G * Math.tan(P.leanF) / P.v)); lean = Math.max(lean, Math.abs(P.lean)); });
  freeIn.right = false;
  const r9 = P.v / peak, moved = P.x - x0;
  freeTick(60);
  out.push(`steer9 radius=${r9.toFixed(1)}m lean=${lean.toFixed(2)} right=${moved.toFixed(2)}m straightAfter=${P.yaw.toFixed(3)}`);
  freeIn.brake = true;
  let t = 0;
  freeTick(60, () => { if (P.v > 4) { t += 1 / 30; } });
  freeIn.brake = false;
  out.push(`brake 9→4 in ${t.toFixed(2)}s, stopped=${P.v === 0}`);
  freeIn.pedal = true;
  freeTick(40);
  peak = 0;
  freeIn.left = true;
  freeTick(30, () => { peak = Math.max(peak, Math.abs(FREE_G * Math.tan(P.leanF) / Math.max(1, P.v))); });
  freeIn.left = false;
  out.push(`pedal 0→${P.v.toFixed(1)}m/s in 1.3s; steer at ${P.v.toFixed(1)} radius=${(P.v / peak).toFixed(1)}m`);
  freeIn.pedal = false; freeIn.pilot = laneX(1, P.s);
  freeTick(40);
  let top = 0;
  input.jump = 1;
  freeTick(30, () => { top = Math.max(top, P.y); });
  out.push(`jump top=${top.toFixed(2)}m`);
  let walk = 0, walkY = 0, up = false;
  startFree("level", ["rev8", 1]); freeQuiet(); P.v = 5; freeIn.pilotV = 5;
  freeTick(300, () => {
    up = P.s > 10 && P.s < 30;   // Gough St: a gap in the parked cars, and nothing on the sidewalk, from about 20 m to 45 m in
    freeIn.pilot = up ? kerbRightAt(P.s) + 1 : laneX(1, P.s);
    if (P.lane === SIDEWALK && !P.air) { walk++; walkY = P.y; }
  });

  freeIn.pilotV = FREE_V_MAX;
  out.push(`kerb sidewalkTicks=${walk} y=${walkY.toFixed(2)} hurts=${P.hurts.length} hit=${P.hitBy || "none"} s=${P.s.toFixed(0)} x=${P.x.toFixed(2)} kerb=${kerbRightAt(P.s).toFixed(2)}`);
  freeIn.pilot = null;
  startFree("level", ["rev8", 3]); freeQuiet(); P.v = FREE_V_MAX; nextPasser = runT + 1;
  let doors = 0, zone = 0;
  const seen = new Set();
  freeTick(240, (k) => {
    freeIn.pilot = laneX(0, P.s) + 0.1;
    if (P.lane === 0) { zone++; }
    for (const o of objs) { if (o.kind === "door" && !seen.has(o)) { seen.add(o); doors++; } }
    const d = objs.find((o) => o.kind === "door" && o.s - P.s > 0 && o.s - P.s < 1.5 + P.v * 0.16);
    if (d && !P.air) { input.jump = 1; }
  });
  freeIn.pilot = null;
  const zt = run.time[0][0] + run.time[1][0] + run.time[2][0];
  out.push(`doorzone ticksInBand=${zone}/240 bandSeconds=${zt.toFixed(1)} doorsOpened=${doors} hurts=${P.hurts.length} mode=${mode} sense=${streetSense(run)}`);
  startFree("level", ["rev8", 0]); freeQuiet(); P.v = FREE_V_MAX;
  addJamVehicle(false, P.s + 20); addJamVehicle(true, P.s + 26.5); addJamVehicle(false, P.s + 37.5);
  freeIn.pilot = laneX(1, P.s + 20);
  let maxY = 0, onTruck = 0;
  freeTick(150, () => {
    const o = objs.find((q) => q.lane === 1 && q.s + q.len > P.s && q.s < P.s + 14 && !(P.y >= q.h - 0.3));
    if (o && !P.air && o.s - P.s < 1.5 + P.v * (o.kind === "truck" ? 0.15 : 0.18)) { input.jump = 1; }
    maxY = Math.max(maxY, P.y);
    if (P.y > 3) { onTruck++; }
  });
  out.push(`roof mode=${mode} maxY=${maxY.toFixed(2)} ticksOnTruck=${onTruck} hurts=${P.hurts.length}`);
  startFree("level", ["rev8", 0]); freeQuiet(); P.v = FREE_V_MAX;
  freeTick(30, () => { freeIn.pilot = laneX(2, P.s) - 0.3; });   // on the centre line
  const mesh = makeVehicle("sedan", 0x2f4f7a);
  scene.add(mesh); passers.push({ s: P.s - 12, v: P.v + 8, mesh, honked: false });
  let rode = 0;
  freeTick(200, () => {
    freeIn.pilot = laneX(2, P.s) - 0.3;
    const c = passers[0];
    if (c && !P.air && !P.onCar && P.s - 1.2 - c.s < (c.v - P.v) * 0.25 && P.s - 1.2 - c.s > 0) { input.jump = 1; }
    if (P.onCar) { rode++; }
  });
  freeIn.pilot = null;
  out.push(`surf ticksOnCar=${rode} coins=${P.coins} mode=${mode}`);
  console.log("BOT free " + out.join(" | "));
  if (hash === "#freeturn") {   // a frame to look at: leaning into a right turn on Jackson St
    startFree("level", ["rev8", 3]); P.v = FREE_V_MAX; freeIn.right = true; freeTick(14); freeIn.right = false; mode = "pause";
  }
}
function freeTestHead() {   // walked into, cleared, then clipped: what each costs
  const out = [];
  const meet = (lead) => {   // a person standing in your way 25 m ahead; jump when they are lead seconds away (null: don't)
    startFree("level", ["rev8", 0]); freeQuiet(); P.v = FREE_V_MAX; freeIn.pilot = P.x;
    const o = addPerson({ s: P.s + 25, x: P.x, vs: 0 });
    const coins = P.coins;
    let jumped = false;
    freeTick(90, () => {
      if (lead !== null && !jumped && o.s - P.s < P.v * lead) { jumped = true; input.jump = 1; }
    });
    freeIn.pilot = null;
    const ev = run.events.map((e) => e.k).join(",") || "none";
    return { o, text: `hurts=${P.hurts.length} events=${ev} coins=${P.coins - coins} personDown=${o.dead === true} clipped=${o.clipped === true} sense×${P.sense}` };
  };
  out.push("ground " + meet(null).text);
  out.push("clean " + meet(0.27).text);
  const clip = meet(0.2);
  out.push("clip " + clip.text + ` reacting=${clip.o.react > 0} rubbing=${clip.o.mesh.userData.armR.rotation.x < -2}`);
  console.log("BOT freehead " + out.join(" | "));
  startFree("level", ["rev8", 0]); freeQuiet(); P.v = FREE_V_MAX; freeIn.pilot = P.x;   // a frame to look at: the head just clipped
  const o = addPerson({ s: P.s + 16, x: P.x, vs: 0 });
  let jumped = false;
  freeTick(70, () => {
    if (!jumped && o.s - P.s < P.v * 0.2) { jumped = true; input.jump = 1; }
    if (o.react > 0 && o.react < FREE_REACT - 0.25 && rider.visible) { mode = "pause"; }
  });
  freeIn.pilot = null;
}
