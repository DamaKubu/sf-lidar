// Final video: what each game shot does. Runs inside the page, on the game's own functions; nothing here is saved to the game.
const HIDE = ".topbar,.status,.event,.where,.pop,.titlecard{display:none!important}";
const KIT = `
  window.E = (t, a, b) => { const x = Math.max(0, Math.min(1, (t - a) / (b - a))); return x * x * x * (x * (6 * x - 15) + 10); };
  window.bare = () => { for (const o of objs) { scene.remove(o.mesh); } objs = []; coins = []; for (const c of passers) { scene.remove(c.mesh); } passers = []; nextPat = 1e9; nextPasser = 1e9; nextOncoming = 1e9; };
  window.look = { back: 5.2, up: 2.1, side: 0, ahead: 12, lift: 1.0, fov: 62, x: null };
  updateCamera = (dt) => {
    showBody(true); fp.visible = false;
    const k = window.look, s = P.s;
    if (k.x === null) { k.x = P.x; k.y = P.y; }
    k.x += (P.x - k.x) * Math.min(1, dt * 5); k.y += (P.y - k.y) * Math.min(1, dt * 5);
    DOT_SHARED.uClear.value = k.back - 1.2; 
    camera.position.set(k.x * 0.92 + k.side, k.up + k.y * 0.6, -(s - k.back));
    camera.lookAt(k.x * 0.96 + (k.aim || 0), k.lift + k.y * 0.5, -(s + k.ahead));
    camera.fov = k.fov; camera.updateProjectionMatrix(); updateDotScale();
    groundPlane.position.z = -s;
  };
  window.dot = { size: 0.13, low: 2.4, high: 34 };
  updateDotScale = () => { DOT_SHARED.uScale.value = renderer.domElement.height / (2 * Math.tan(camera.fov * Math.PI / 360)); DOT_SHARED.uSize.value = dot.size; DOT_SHARED.uMinPx.value = dot.low; DOT_SHARED.uMaxPx.value = dot.high; };
  window.auto = () => {
    if (mode !== "ride" || P.air) { return; }
    const v = P.v, on = objs.find((o) => o.platform && !o.dead && o.lane === P.lane && P.y > 1 && P.s >= o.s && P.s < o.s + o.len + 0.5);
    if (on && on.s + on.len - P.s < v * 0.1 && objs.some((o) => o !== on && o.platform && o.lane === P.lane && o.s > on.s && o.s - P.s < 12)) { input.jump = 1; return; }
    const next = objs.filter((o) => !o.dead && o.lane === P.lane && o.kind !== "person" && o.s > P.s && o.h > P.y + 0.15 && !(o.kind === "door" && !o.open && !o.cracked)).sort((a, b) => a.s - b.s)[0];
    if (next && next.s - P.s < v * 0.3) { input.jump = 1; }
  };
  window.pace = (kmh) => { Object.defineProperty(P, "v", { get: () => kmh / 3.6, set: () => {}, configurable: true }); };
  window.car = (ahead, kmh) => { const v = kmh / 3.6; passers.push({ s: P.s + ahead, v, v0: v, mesh: addCarMesh(), honked: true }); };
  window.fine = () => { look.x = null; dot.size = 0.1; dot.low = 1.6; dot.high = 26; };
  window.passer = (behind, faster) => { const v = P.v + faster; passers.push({ s: P.s - behind, v, v0: v, mesh: addCarMesh(), honked: true }); };
`;
const enter = (level) => `start("level", ["rev8", ${level}]); ${KIT} bare();`;

export const SHOTS = {
  // the hook is now drawn by fv_shots.py on the Rev8 scan. Road-level takes: the rider at an easy pace, cars at speeds inside the
  // range measured on that street (median to 85th percentile, km/h: Embarcadero 24-42, Gough 25-29, Jackson 13-22)
  play_fog: {
    seconds: 3.2, css: HIDE, setup: enter(1),
    begin: `() => { bare(); P.s = 34; setLaneNow(0); pace(14); car(-7, 27); car(26, 25); car(52, 26); fine(); }`,
    each: `(t) => { look.up = 1.9; look.back = 5.0; look.side = -0.9; look.aim = 0.2; }`,
  },
  play_bay: {
    seconds: 3.2, css: HIDE, setup: enter(0),
    begin: `() => { bare(); P.s = 60; setLaneNow(0); pace(15); car(-8, 33); car(20, 26); car(46, 28); fine(); }`,
    each: `(t) => { look.up = 1.9; look.back = 5.0; look.side = -0.9; look.aim = 0.2; }`,
  },
  play_night: {
    seconds: 3.2, css: HIDE, setup: enter(3),
    begin: `() => { bare(); P.s = 66; setLaneNow(0); pace(10); car(-6.5, 21); car(22, 14); car(40, 14); fine(); }`,
    each: `(t) => { look.up = 1.85; look.back = 4.8; look.side = -0.7; look.aim = 0.1; }`,
  },
  ride: {
    seconds: 3.4, css: HIDE, setup: enter(3),
    begin: `() => { bare(); P.s = 92; setLaneNow(0); pace(14); car(-9, 21); car(30, 14); fine(); for (let k = 0; k < 10; k++) { addCoin(0, P.s + 8 + k * 2.6, 0.9); } }`,
    each: `(t) => { look.back = 5.0 + 2.6 * E(t, 0, 3.6); look.up = 1.8 + 1.8 * E(t, 0, 3.6); look.side = -0.6; }`,
  },
  finale: {
    seconds: 7.0, css: HIDE + "#finale{display:none!important}", setup: enter(4) + ` startFinale();`, ready: `segs.length > 4 && segs.every((q) => q.d.dots)`,
    // the finale's own dots and pass-class band, seen straight down, one named row per street
    begin: `() => {
      finaleCaption = () => ""; finale.t = 16.4;
      const rows = [[0, 0], [1, 2], [3, 4]].map(([a, b]) => [segs[a].S, segs[b].S + segs[b].len]);
      const left = 100, scale = 1720 / Math.max(...rows.map(([a, b]) => b - a)), high = 122, tops = [252, 434, 616], up = 100, ortho = new THREE.OrthographicCamera(-1, 1, 1, -1, 1, 300);
      const own = renderer.render.bind(renderer);
      renderer.render = (what, cam) => {
        renderer.setScissorTest(false); renderer.setViewport(0, 0, 1920, 1080); renderer.setClearColor(0x080b12, 1); renderer.clear();
        const back = what.background; what.background = null; renderer.autoClear = false; renderer.setScissorTest(true);
        DOT_SHARED.uScale.value = up * scale; DOT_SHARED.uSize.value = 0.24; DOT_SHARED.uMinPx.value = 1.6; DOT_SHARED.uMaxPx.value = 6; DOT_SHARED.uClear.value = 0;
        rows.forEach(([a, b], k) => {
          const mid = (a + b) / 2, wide = (b - a) * scale; let x = 0; for (let j = 0; j <= 20; j++) { x += laneX(1, a + (b - a) * j / 20) / 21; }
          ortho.left = -(b - a) / 2; ortho.right = (b - a) / 2; ortho.top = high / 2 / scale; ortho.bottom = -ortho.top; ortho.updateProjectionMatrix();
          ortho.position.set(x - (k === 0 ? 3 : 0.5), up, -mid); ortho.up.set(-1, 0, 0); ortho.lookAt(ortho.position.x, 0, -mid); ortho.updateMatrixWorld();
          const y = 1080 - tops[k] - high, shown = wide * E(__shot.t, -0.45 + 0.45 * k, 0.4 + 0.45 * k);
          if (shown < 1) { return; }
          renderer.setViewport(left, y, wide, high); renderer.setScissor(left, y, shown, high); own(what, ortho);
        });
        what.background = back; renderer.autoClear = true; renderer.setScissorTest(false);
      };
    }`,
    each: `(t) => { finale.t = 16.4; for (const m of finale.group.children) { m.material.uniforms.uGlow.value = 0.6; } }`,
  },
};
