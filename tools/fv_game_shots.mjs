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
  window.passer = (behind, faster) => { const v = P.v + faster; passers.push({ s: P.s - behind, v, v0: v, mesh: addCarMesh(), honked: true }); };
`;
const enter = (level) => `start("level", ["rev8", ${level}]); ${KIT} bare();`;

export const SHOTS = {
  hook: {
    seconds: 12.6, css: HIDE, setup: enter(3),
    rate: `(t) => 0.62 - 0.27 * E(t, 1.2, 2.0) + 0.27 * E(t, 3.6, 4.8)`,
    begin: `() => {
      bare(); setLaneNow(0); P.s = 14; runT = 0;
      const hinges = segs.flatMap((q) => q.hinges).filter((h) => Math.abs(h.x - 0.85 - laneX(0, h.s)) < 1.3).sort((a, b) => a.s - b.s);
      window.h1 = hinges.find((h) => h.s > 52); window.h2 = hinges.find((h) => h.s > h1.s + 34);
      P.s = h1.s - 15; setLaneNow(0);
      place("door", 0, h1.s, h1); objs[objs.length - 1].rider = null;
      if (h2) { place("door", 0, h2.s, h2); }
      coins = []; passer(26, 5); look.x = null;
    }`,
    each: `(t) => {
      const E0 = window.E;
      if (!__shot.a && h1.s - P.s < 9) { __shot.a = true; moveLane(1); }
      if (!__shot.b && P.s - h1.s > 7) { __shot.b = true; moveLane(-1); }
      if (h2 && !__shot.c && h2.s - P.s < 6) { __shot.c = true; moveLane(1); }
      if (h2 && !__shot.d && P.s - h2.s > 8) { __shot.d = true; moveLane(-1); }
      if (!__shot.e && t > 6.0) { __shot.e = true; passer(16, 5); }
      look.back = 5.2 + 0.4 * E0(t, 3, 6) + 4.5 * E0(t, 8.0, 12.4);
      look.up = 1.75 + 0.5 * E0(t, 3, 6) + 5.2 * E0(t, 8.0, 12.4);
      look.side = -1.9 + 1.9 * E0(t, 3.4, 6.4); look.aim = -0.3 + 0.3 * E0(t, 3.4, 6.4);
      look.lift = 1.0; look.ahead = 12 + 10 * E0(t, 8, 12.4);
      coins = coins.filter((c) => (scene.remove(c.mesh), false));
    }`,
  },
  play_fog: {
    seconds: 3.2, css: HIDE, setup: enter(1), rate: `() => 0.85`,
    begin: `() => { bare(); P.s = 20; setLaneNow(0); stage("roofs"); P.s += 13; setLaneNow(0); nextPasser = 1e9; nextPat = 1e9; look.x = null; }`,
    each: `(t) => { if (!__shot.a && t > 0.1) { __shot.a = true; moveLane(1); } auto(); look.up = 2.5; look.back = 6.0; look.side = -1.4; look.aim = 0.5; look.fov = 64; }`,
  },
  play_bay: {
    seconds: 3.2, css: HIDE, setup: enter(0), rate: `() => 0.85`,
    begin: `() => { bare(); P.s = 40; stage("doors"); P.s += 9; nextPasser = 1e9; nextPat = 1e9; passer(20, 5); look.x = null; }`,
    each: `(t) => { auto(); look.up = 2.0; look.back = 5.4; look.side = 0.9; look.aim = -0.2; }`,
  },
  play_night: {
    seconds: 3.2, css: HIDE, setup: enter(4), rate: `() => 0.8`,
    begin: `() => { bare(); P.s = 26; stage("doors"); P.s += 10; nextPasser = 1e9; nextPat = 1e9; passer(14, 5); passer(34, 6); look.x = null; }`,
    each: `(t) => { auto(); look.up = 1.9; look.back = 5.0; look.side = -0.8; look.aim = 0.3; }`,
  },
  ride: {
    seconds: 3.4, css: HIDE, setup: enter(3), rate: `() => 0.7`,
    begin: `() => { bare(); P.s = 60; setLaneNow(0); passer(12, 5); look.x = null; for (let k = 0; k < 10; k++) { addCoin(0, P.s + 8 + k * 2.6, 0.9); } }`,
    each: `(t) => { look.back = 5.0 + 3.0 * E(t, 0, 3.6); look.up = 1.8 + 2.4 * E(t, 0, 3.6); }`,
  },
  finale: {
    seconds: 7.0, css: HIDE + "#finale{display:none!important}", setup: enter(4) + ` startFinale();`, ready: `segs.length > 4 && segs.every((q) => q.d.dots)`,
    rate: `() => 1.25`,
    begin: `() => { const own = finaleCaption; finaleCaption = () => ""; finale.t = 9.3; }`,
    each: `(t) => { dot.size = 0.17; updateDotScale(); }`,
  },
};
