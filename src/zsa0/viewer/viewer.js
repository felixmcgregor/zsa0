// Zooscape replay viewer. Inlined into template.html by build.py together with the replay data;
// no libraries, no network. "Frame" = index of a recorded tick line; "tick" = its tick number.
(function () {
  "use strict";

  // ------------------------------------------------------------------------------------ data

  const D = JSON.parse(document.getElementById("replay-data").textContent);
  const W = D.w, H = D.h, N = D.n;
  const LAST = N - 1;

  const TICK_MS = 200; // 1x is the competition's tick length
  const SPEEDS = [1, 2, 4, 8, 16, 32];
  const KEYFRAME_EVERY = 64;
  const SPARK_FRAMES = 100;
  const GAIN_FRAMES = 20;
  const CAPTURE_SHOWN_FRAMES = 10;
  const THUMB = 14; // width of the slider thumb in viewer.css
  const TOP_H = 12, LANE_H = 14, AXIS_H = 14;

  const WALL = 1, PELLET = 2, KEEPER_SPAWN = 3, CAGE = 4;
  const CELL_NAMES = ["empty", "wall", "pellet", "zookeeper spawn", "cage", "power pellet",
    "chameleon cloak", "scavenger", "big moose juice"];
  // Power-up types of the engine: 0 PowerPellet, 1 ChameleonCloak, 2 Scavenger, 3 BigMooseJuice.
  const POWER = [
    { letter: "P", name: "Power pellet" },
    { letter: "C", name: "Chameleon cloak" },
    { letter: "S", name: "Scavenger" },
    { letter: "J", name: "Big moose juice" },
  ];
  const CLOAK = 1, SCAVENGER = 2;
  const CELL_TO_POWER = { 5: 0, 6: 1, 7: 2, 8: 3 };
  const ACTION_NAMES = ["idle", "up", "down", "left", "right", "use item"];
  const ORDINALS = ["1st", "2nd", "3rd", "4th"];

  const NULLS = new Array(N).fill(null);

  // The four encodings written by build.py's encode_column.
  function decodeColumn(enc) {
    const out = new Array(N).fill(null);
    const kind = enc[0], data = enc[2];
    let i = enc[1];
    if (kind === "v") {
      for (let k = 0; k < data.length; k++) out[i++] = data[k];
    } else if (kind === "r") {
      for (let k = 0; k < data.length; k += 2) {
        for (let c = data[k + 1]; c > 0; c--) out[i++] = data[k];
      }
    } else if (kind === "d") {
      let v = data[0];
      out[i++] = v;
      for (let k = 1; k < data.length; k++) { v += data[k]; out[i++] = v; }
    } else if (kind === "q") {
      let v = data[0];
      out[i++] = v;
      for (let k = 1; k < data.length; k += 2) {
        for (let c = data[k + 1]; c > 0; c--) { v += data[k]; out[i++] = v; }
      }
    } else {
      throw new Error("unknown column encoding " + kind);
    }
    return out;
  }

  // Columns that are null in every frame are not in the file at all.
  function decodeAll(columns, alwaysPresent) {
    const out = {};
    for (const key of Object.keys(columns)) out[key] = decodeColumn(columns[key]);
    for (const key of alwaysPresent || []) if (!out[key]) out[key] = NULLS;
    return out;
  }

  const ticks = decodeColumn(D.ticks);
  // held: power-up type or null. at/ak/av: type, ticks left and value of the active power-up.
  // effect/effect_value: the power-up whose effect the engine applied in that frame (see build.py).
  const animals = D.animals.map(function (a) {
    return decodeAll(a, ["held", "at", "ak", "av", "effect", "effect_value"]);
  });
  const keepers = D.zookeepers.map(function (z) { return decodeAll(z); });
  const globals = decodeAll(D.globals);
  const notes = D.notes ? D.notes.map(function (c) { return c ? decodeColumn(c) : NULLS; }) : null;
  const NA = animals.length;

  const header = D.header || {};
  const players = animals.map(function (_, i) {
    const p = Array.isArray(header.players) ? header.players[i] : null;
    return {
      name: p && p.name != null ? String(p.name) : "animal " + i,
      kind: p && p.kind != null ? String(p.kind) : "",
    };
  });

  const events = D.events.map(function (e) { return { f: e[0], kind: e[1], who: e[2], a: e[3], b: e[4] }; });
  const captureEvents = events.filter(function (e) { return e.kind === "cap"; });
  const eventFrames = Array.from(new Set(events.map(function (e) { return e.f; }))).sort(function (a, b) { return a - b; });

  // Cell grids: the first grid plus per-frame changes. Keyframes make any frame reachable by
  // replaying at most KEYFRAME_EVERY change lists; stepping forward replays exactly one.
  function applyChanges(grid, f) {
    const d = D.deltas[f - 1];
    for (let k = 0; k < d.length; k++) grid[d[k] >> 4] = d[k] & 15;
  }
  const keyframes = [];
  (function () {
    const g = new Uint8Array(W * H);
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) g[y * W + x] = parseInt(D.base[y][x], 16);
    }
    keyframes.push(g.slice());
    for (let f = 1; f < N; f++) {
      applyChanges(g, f);
      if (f % KEYFRAME_EVERY === 0) keyframes.push(g.slice());
    }
  })();
  const grid = keyframes[0].slice();
  let gridFrame = 0;
  function gridAt(f) {
    if (f < gridFrame || f - gridFrame > KEYFRAME_EVERY) {
      const k = Math.floor(f / KEYFRAME_EVERY);
      grid.set(keyframes[k]);
      gridFrame = k * KEYFRAME_EVERY;
    }
    while (gridFrame < f) applyChanges(grid, ++gridFrame);
    return grid;
  }

  const cageOwner = new Map();
  animals.forEach(function (a, i) { cageOwner.set(a.spawn_y[0] * W + a.spawn_x[0], i); });

  // Nearest frame for a tick number (ticks ascend).
  function frameOfTick(tick) {
    let lo = 0, hi = LAST;
    while (lo < hi) {
      const mid = (lo + hi) >> 1;
      if (ticks[mid] < tick) lo = mid + 1; else hi = mid;
    }
    if (lo > 0 && Math.abs(ticks[lo - 1] - tick) <= Math.abs(ticks[lo] - tick)) lo--;
    return lo;
  }

  // ----------------------------------------------------------------------------------- state

  let frame = 0;       // the frame whose state is shown
  let pos = 0;         // playback position; frame <= pos < frame + 1 while playing
  let playing = false;
  let speed = 1;
  let lastTime = 0;
  let chartMode = "score";
  let theme = "auto";
  let hoverCell = -1;
  let chartHover = -1;
  let C = {};          // colours read from the CSS custom properties

  // ------------------------------------------------------------------------------- utilities

  function $(id) { return document.getElementById(id); }

  // Names, kinds and notes come from replay files: they only ever enter the DOM as text.
  function el(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text != null) node.textContent = text;
    return node;
  }

  // One shared formatter: toLocaleString builds a new one per call, which showed up in profiles.
  const NUMBER = new Intl.NumberFormat("en-US", { maximumFractionDigits: 0 });
  function fmt(n) { return NUMBER.format(Math.round(n)); }
  function signed(n) { return (n > 0 ? "+" : n < 0 ? "\u2212" : "") + fmt(Math.abs(n)); }
  function clamp(v, lo, hi) { return v < lo ? lo : v > hi ? hi : v; }
  function animalColour(i) { return C.animal[i] || C.ink2; }
  function powerName(type) { return POWER[type] ? POWER[type].name : "power-up " + type; }

  function animalMark(i, extra) {
    return el("span", "mark disc" + (i < 4 ? " a" + i : "") + (extra ? " " + extra : ""), String(i));
  }
  function powerMark(type) { return el("span", "mark tile", POWER[type] ? POWER[type].letter : "?"); }

  function readColours() {
    const style = getComputedStyle(document.documentElement);
    function v(name) { return style.getPropertyValue(name).trim(); }
    C = {
      surface: v("--surface"), ink: v("--ink"), ink2: v("--ink2"), hair: v("--hair"), axis: v("--axis"),
      floor: v("--floor"), wall: v("--wall"), pellet: v("--pellet"),
      power: v("--power"), onPower: v("--on-power"), keeper: v("--keeper"), onKeeper: v("--on-keeper"),
      critical: v("--critical"), animal: [v("--a0"), v("--a1"), v("--a2"), v("--a3")],
    };
  }

  function roundRect(ctx, x, y, w, h, r) {
    ctx.beginPath();
    if (ctx.roundRect) ctx.roundRect(x, y, w, h, r); else ctx.rect(x, y, w, h);
  }

  // A canvas sized to its CSS box, drawn in CSS pixels.
  function fitCanvas(canvas, cssHeight) {
    const dpr = window.devicePixelRatio || 1;
    const w = Math.max(1, canvas.clientWidth), h = cssHeight || Math.max(1, canvas.clientHeight);
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
    if (cssHeight) canvas.style.height = cssHeight + "px";
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return { ctx: ctx, w: w, h: h, dpr: dpr };
  }

  const FONT = 'system-ui, -apple-system, "Segoe UI", sans-serif';

  // --------------------------------------------------------------------------------- tooltip

  const tip = $("tip");
  function showTip(clientX, clientY, nodes) {
    tip.replaceChildren.apply(tip, nodes);
    tip.hidden = false;
    const box = tip.getBoundingClientRect();
    let x = clientX + 14, y = clientY + 14;
    if (x + box.width > window.innerWidth - 4) x = clientX - box.width - 10;
    if (y + box.height > window.innerHeight - 4) y = clientY - box.height - 10;
    tip.style.left = Math.max(4, x) + "px";
    tip.style.top = Math.max(4, y) + "px";
  }
  function hideTip() { tip.hidden = true; }

  function tipRow(mark, value, label) {
    const row = el("div", "row");
    if (mark) row.append(mark);
    if (value != null) row.append(el("b", null, value));
    if (label != null) row.append(el("span", "quiet", label));
    return row;
  }

  // ----------------------------------------------------------------------------------- board

  const board = $("board");
  const bctx = board.getContext("2d");
  let cpx = 12; // device pixels per cell; drawing in whole device pixels keeps the grid crisp
  // The cells (walls, pellets, power-ups, cages) of frame `layerFrame`, painted off screen. Moving
  // to the next frame repaints only the cells that changed, so a frame costs a few dozen cell
  // paints instead of a whole map's worth.
  const cellLayer = document.createElement("canvas");
  const lctx = cellLayer.getContext("2d");
  let layerFrame = -1;
  const wallLayer = document.createElement("canvas");

  function cellPixelsThatFit() {
    const app = $("app"), wrap = $("board-wrap");
    const narrow = window.innerWidth < 900;
    app.classList.toggle("narrow", narrow);
    const room = narrow ? wrap.clientWidth : Math.min(wrap.clientHeight, window.innerWidth * 0.6);
    return Math.max(4, Math.floor(room * (window.devicePixelRatio || 1) / Math.max(W, H)));
  }

  function sizeBoard() {
    const dpr = window.devicePixelRatio || 1;
    cpx = cellPixelsThatFit();
    board.width = cpx * W;
    board.height = cpx * H;
    board.style.width = (cpx * W / dpr) + "px";
    board.style.height = (cpx * H / dpr) + "px";
    cellLayer.width = board.width;
    cellLayer.height = board.height;
    // Resizing a canvas resets its context, the font included.
    bctx.zsFont = lctx.zsFont = null;
    layerFrame = -1;
    paintWallLayer();
  }

  function boardFont(scale) { return "700 " + Math.max(6, Math.round(cpx * scale)) + "px " + FONT; }

  function drawLetter(ctx, text, cx, cy, colour, scale) {
    // Setting ctx.font parses the font string every time; skip it when nothing changed.
    const font = boardFont(scale || 0.74);
    if (ctx.zsFont !== font) { ctx.font = font; ctx.zsFont = font; }
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillStyle = colour;
    ctx.fillText(text, cx, cy + cpx * 0.05);
  }

  function pelletDot() { return Math.max(2, Math.round(cpx * 0.26)); }

  // One cell: its floor, then its contents. Everything stays inside the cell's square, so a cell
  // can be repainted on its own.
  function paintCell(ctx, i, c) {
    const s = cpx, px = (i % W) * s, py = Math.floor(i / W) * s;
    ctx.fillStyle = c === WALL ? C.wall : C.floor;
    ctx.fillRect(px, py, s, s);
    if (c === WALL || c === 0) return;
    if (c === PELLET) {
      const dot = pelletDot(), inset = (s - dot) >> 1;
      ctx.fillStyle = C.pellet;
      ctx.fillRect(px + inset, py + inset, dot, dot);
    } else if (c === CAGE || c === KEEPER_SPAWN) {
      const lw = Math.max(1, Math.round(s * 0.14));
      ctx.strokeStyle = c === CAGE ? (cageOwner.has(i) ? animalColour(cageOwner.get(i)) : C.ink2) : C.keeper;
      ctx.lineWidth = lw;
      roundRect(ctx, px + lw / 2 + 1, py + lw / 2 + 1, s - lw - 2, s - lw - 2, s * 0.18);
      ctx.stroke();
    } else {
      const type = CELL_TO_POWER[c];
      ctx.fillStyle = type != null ? C.power : C.ink2;
      roundRect(ctx, px + 1, py + 1, s - 2, s - 2, s * 0.2);
      ctx.fill();
      drawLetter(ctx, type != null ? POWER[type].letter : "?", px + s / 2, py + s / 2, C.onPower, 0.72);
    }
  }

  // Floor and the walls of the first frame, painted once per size and theme.
  function paintWallLayer() {
    wallLayer.width = cellLayer.width;
    wallLayer.height = cellLayer.height;
    const ctx = wallLayer.getContext("2d"), g = keyframes[0], s = cpx, walls = new Path2D();
    ctx.fillStyle = C.floor;
    ctx.fillRect(0, 0, wallLayer.width, wallLayer.height);
    for (let y = 0, i = 0; y < H; y++) {
      for (let x = 0; x < W; x++, i++) if (g[i] === WALL) walls.rect(x * s, y * s, s, s);
    }
    ctx.fillStyle = C.wall;
    ctx.fill(walls);
  }

  // The whole map: the wall layer, pellets as one path, the rarer cells one by one. A cell that
  // became or stopped being a wall since the first frame is repainted on its own.
  function paintAllCells(g) {
    const ctx = lctx, s = cpx, dot = pelletDot(), inset = (s - dot) >> 1, first = keyframes[0];
    ctx.drawImage(wallLayer, 0, 0);
    const pellets = new Path2D(), special = [];
    for (let y = 0, i = 0; y < H; y++) {
      for (let x = 0; x < W; x++, i++) {
        const c = g[i];
        if ((c === WALL) !== (first[i] === WALL)) special.push(i);
        else if (c === PELLET) pellets.rect(x * s + inset, y * s + inset, dot, dot);
        else if (c > PELLET) special.push(i);
      }
    }
    ctx.fillStyle = C.pellet;
    ctx.fill(pellets);
    for (const i of special) paintCell(ctx, i, g[i]);
  }

  const STEPS_REPAINTED = 32; // further than this, or backwards, the whole map is repainted
  function syncCellLayer(f) {
    if (layerFrame >= 0 && f >= layerFrame && f - layerFrame <= STEPS_REPAINTED) {
      for (let k = layerFrame + 1; k <= f; k++) {
        const d = D.deltas[k - 1];
        for (let j = 0; j < d.length; j++) paintCell(lctx, d[j] >> 4, d[j] & 15);
      }
    } else {
      paintAllCells(gridAt(f));
    }
    layerFrame = f;
  }

  // Position of a mover between this frame and the next. Only single steps are animated;
  // wrap-arounds and the jump back to the cage happen at once, as they do in the engine.
  function between(xs, ys, f, t) {
    const x = xs[f], y = ys[f];
    if (t > 0 && f < LAST && xs[f + 1] != null) {
      const dx = xs[f + 1] - x, dy = ys[f + 1] - y;
      if (Math.abs(dx) + Math.abs(dy) === 1) return [x + dx * t, y + dy * t];
    }
    return [x, y];
  }

  function drawBoard() {
    const ctx = bctx, s = cpx, f = frame;
    const t = playing ? clamp(pos - f, 0, 1) : 0;
    const ring = Math.max(1, Math.round(s * 0.13));
    syncCellLayer(f);
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.globalAlpha = 1;
    ctx.setLineDash([]);
    ctx.drawImage(cellLayer, 0, 0);

    // Scavenger reach: the engine scores every pellet in this box (clipped at the map edge,
    // no wrap-around) in each frame the power-up is in effect. A light wash over the cells.
    for (let i = 0; i < NA; i++) {
      const a = animals[i];
      if (a.effect[f] !== SCAVENGER) continue;
      const reach = a.effect_value[f] != null ? a.effect_value[f] : 5;
      const x0 = Math.max(0, a.x[f] - reach), x1 = Math.min(W - 1, a.x[f] + reach);
      const y0 = Math.max(0, a.y[f] - reach), y1 = Math.min(H - 1, a.y[f] + reach);
      const lw = Math.max(1, Math.round(s * 0.12));
      ctx.fillStyle = animalColour(i);
      ctx.globalAlpha = 0.14;
      ctx.fillRect(x0 * s, y0 * s, (x1 - x0 + 1) * s, (y1 - y0 + 1) * s);
      ctx.globalAlpha = 1;
      ctx.strokeStyle = animalColour(i);
      ctx.lineWidth = lw;
      ctx.strokeRect(x0 * s + lw / 2, y0 * s + lw / 2, (x1 - x0 + 1) * s - lw, (y1 - y0 + 1) * s - lw);
    }

    // Movers that share a cell are nudged apart so that none hides another.
    const sharing = new Map();
    function slot(x, y) {
      const key = y * W + x, n = sharing.get(key) || 0;
      sharing.set(key, n + 1);
      return n;
    }
    const movers = [];
    for (let k = 0; k < keepers.length; k++) {
      const z = keepers[k];
      if (z.x[f] == null) continue;
      movers.push({ keeper: k, at: between(z.x, z.y, f, t), slot: slot(z.x[f], z.y[f]), key: z.y[f] * W + z.x[f] });
    }
    for (let i = 0; i < NA; i++) {
      const a = animals[i];
      movers.push({ animal: i, at: between(a.x, a.y, f, t), slot: slot(a.x[f], a.y[f]), key: a.y[f] * W + a.x[f] });
    }
    for (const m of movers) {
      const n = sharing.get(m.key);
      m.cx = (m.at[0] + 0.5 + (n > 1 ? (m.slot - (n - 1) / 2) * (n === 2 ? 0.64 : 0.45) : 0)) * s;
      m.cy = (m.at[1] + 0.5) * s;
    }

    // Zookeeper targets (only in replays that carry the engine's hidden state).
    ctx.lineWidth = Math.max(1, s * 0.1);
    ctx.strokeStyle = C.keeper;
    ctx.globalAlpha = 0.55;
    ctx.setLineDash([s * 0.45, s * 0.35]);
    for (const m of movers) {
      if (m.keeper == null || !keepers[m.keeper].target) continue;
      const target = keepers[m.keeper].target[f];
      const prey = target == null ? null : movers.find(function (o) { return o.animal === target; });
      if (!prey) continue;
      ctx.beginPath();
      ctx.moveTo(m.cx, m.cy);
      ctx.lineTo(prey.cx, prey.cy);
      ctx.stroke();
    }
    ctx.setLineDash([]);
    ctx.globalAlpha = 1;

    // Recent captures: a cross where the animal stood, fading over the following frames.
    for (const e of captureEvents) {
      const age = f - e.f;
      if (age < 0 || age >= CAPTURE_SHOWN_FRAMES) continue;
      const cx = (e.a + 0.5) * s, cy = (e.b + 0.5) * s, arm = s * 0.62;
      ctx.globalAlpha = 1 - age / CAPTURE_SHOWN_FRAMES;
      ctx.lineCap = "round";
      for (const pass of [[C.floor, s * 0.42], [C.critical, s * 0.24]]) {
        ctx.strokeStyle = pass[0];
        ctx.lineWidth = Math.max(2, pass[1]);
        ctx.beginPath();
        ctx.moveTo(cx - arm, cy - arm); ctx.lineTo(cx + arm, cy + arm);
        ctx.moveTo(cx + arm, cy - arm); ctx.lineTo(cx - arm, cy + arm);
        ctx.stroke();
      }
      ctx.lineCap = "butt";
      ctx.globalAlpha = 1;
    }

    for (const m of movers) {
      if (m.keeper != null) {
        const half = s * 0.5;
        ctx.fillStyle = C.floor;
        roundRect(ctx, m.cx - half - ring, m.cy - half - ring, s + 2 * ring, s + 2 * ring, s * 0.3);
        ctx.fill();
        ctx.fillStyle = C.keeper;
        roundRect(ctx, m.cx - half, m.cy - half, s, s, s * 0.2);
        ctx.fill();
        drawLetter(ctx, "Z", m.cx, m.cy, C.onKeeper);
        continue;
      }
      const i = m.animal, a = animals[i], colour = animalColour(i), r = s * 0.5;
      const effect = a.effect[f];
      if (effect != null) { // a ring in the power-up colour while an effect is in force
        ctx.fillStyle = C.power;
        ctx.beginPath(); ctx.arc(m.cx, m.cy, r + 2 * ring + Math.max(1, s * 0.1), 0, 6.2832); ctx.fill();
      }
      ctx.fillStyle = C.floor;
      ctx.beginPath(); ctx.arc(m.cx, m.cy, r + ring, 0, 6.2832); ctx.fill();
      if (effect === CLOAK) { // cloaked: hollow and dashed
        const lw = Math.max(1.5, s * 0.14);
        ctx.strokeStyle = colour;
        ctx.lineWidth = lw;
        ctx.setLineDash([s * 0.3, s * 0.22]);
        ctx.beginPath(); ctx.arc(m.cx, m.cy, r - lw / 2, 0, 6.2832); ctx.stroke();
        ctx.setLineDash([]);
        drawLetter(ctx, String(i), m.cx, m.cy, C.ink);
      } else {
        ctx.fillStyle = colour;
        ctx.beginPath(); ctx.arc(m.cx, m.cy, r, 0, 6.2832); ctx.fill();
        drawLetter(ctx, String(i), m.cx, m.cy, "#ffffff");
      }
      if (a.held[f] != null) { // a dot in the power-up colour while it carries one
        const hx = m.cx + r * 0.8, hy = m.cy - r * 0.8, hr = Math.max(2, s * 0.2);
        ctx.fillStyle = C.floor;
        ctx.beginPath(); ctx.arc(hx, hy, hr + Math.max(1, ring * 0.6), 0, 6.2832); ctx.fill();
        ctx.fillStyle = C.power;
        ctx.beginPath(); ctx.arc(hx, hy, hr, 0, 6.2832); ctx.fill();
      }
    }

    if (hoverCell >= 0) {
      ctx.strokeStyle = C.ink;
      ctx.lineWidth = Math.max(1, Math.round(s * 0.08));
      ctx.strokeRect((hoverCell % W) * s + 0.5, Math.floor(hoverCell / W) * s + 0.5, s - 1, s - 1);
    }
  }

  function describeAnimal(i, f) {
    const a = animals[i], out = [];
    out.push(tipRow(animalMark(i), fmt(a.score[f]), players[i].name));
    const bits = [];
    if (a.dir && a.dir[f] != null) bits.push("heading " + (ACTION_NAMES[a.dir[f]] || a.dir[f]));
    if (a.queue && a.queue[f] != null) {
      bits.push(a.queue[f] === "" ? "queue empty"
        : "queue " + a.queue[f].split("").map(function (c) { return ACTION_NAMES[+c] || c; }).join(", "));
    }
    if (a.streak_mult && a.streak_mult[f] != null) {
      bits.push("streak \u00d7" + +a.streak_mult[f].toFixed(2)
        + (a.streak_missed && a.streak_missed[f] ? " (" + a.streak_missed[f] + " missed)" : ""));
    }
    if (a.viable && a.viable[f] != null) bits.push(a.viable[f] ? "can be chased" : "cannot be chased");
    if (a.distance && a.distance[f] != null) bits.push(fmt(a.distance[f]) + " steps walked");
    if (a.held[f] != null) bits.push("holding " + powerName(a.held[f]).toLowerCase());
    if (a.effect[f] != null) bits.push(powerName(a.effect[f]).toLowerCase() + " in effect");
    if (bits.length) out.push(el("div", "sub", bits.join(" \u00b7 ")));
    return out;
  }

  function describeKeeper(k, f) {
    const z = keepers[k];
    let text = "zookeeper " + k;
    if (z.target) {
      text += z.target[f] == null ? ", no target"
        : ", chasing " + z.target[f] + " " + (players[z.target[f]] ? players[z.target[f]].name : "")
          + (z.ticks_since_target && z.ticks_since_target[f] != null ? " for " + z.ticks_since_target[f] + " ticks" : "");
    }
    return tipRow(el("span", "mark keeper", "Z"), null, text);
  }

  function boardTip(event) {
    const box = board.getBoundingClientRect();
    const x = Math.floor((event.clientX - box.left) / box.width * W);
    const y = Math.floor((event.clientY - box.top) / box.height * H);
    if (x < 0 || y < 0 || x >= W || y >= H) { boardLeave(); return; }
    const cell = y * W + x, f = frame;
    if (cell !== hoverCell) { hoverCell = cell; if (!playing) drawBoard(); }
    const content = gridAt(f)[cell];
    const nodes = [tipRow(null, "(" + x + ", " + y + ")", CELL_NAMES[content] || "cell " + content)];
    if (cageOwner.has(cell)) nodes.push(el("div", "quiet", "cage of " + cageOwner.get(cell) + " " + players[cageOwner.get(cell)].name));
    for (let i = 0; i < NA; i++) {
      if (animals[i].x[f] === x && animals[i].y[f] === y) nodes.push.apply(nodes, describeAnimal(i, f));
    }
    for (let k = 0; k < keepers.length; k++) {
      if (keepers[k].x[f] === x && keepers[k].y[f] === y) nodes.push(describeKeeper(k, f));
    }
    showTip(event.clientX, event.clientY, nodes);
  }
  function boardLeave() {
    hideTip();
    if (hoverCell >= 0) { hoverCell = -1; if (!playing) drawBoard(); }
  }
  board.addEventListener("pointermove", boardTip);
  board.addEventListener("pointerleave", boardLeave);

  // ------------------------------------------------------------------------------ scoreboard

  // Sparkline scale: the 90th percentile of the per-frame gains, so that ordinary pellet eating
  // fills the height. Bigger gains (scavenger frames) are drawn cut off, with a gap as the sign.
  const gainCap = (function () {
    const gains = [];
    for (const a of animals) {
      for (let f = 1; f < N; f++) if (a.score[f] > a.score[f - 1]) gains.push(a.score[f] - a.score[f - 1]);
    }
    gains.sort(function (x, y) { return x - y; });
    return gains.length ? gains[Math.floor((gains.length - 1) * 0.9)] : 1;
  })();
  const SPARK_W = SPARK_FRAMES, SPARK_H = 24, SPARK_BASE = 18;

  const hasStreak = animals.some(function (a) { return a.streak_mult; });
  const rows = [];
  (function buildScoreboard() {
    const body = $("scores").tBodies[0];
    $("streak-head").hidden = !hasStreak;
    $("streak-col").hidden = !hasStreak;
    $("spark-head").textContent = "Per tick, last " + SPARK_FRAMES;
    $("spark-head").title = "Score gained in each of the last " + SPARK_FRAMES + " ticks. Bars are cut off at "
      + fmt(gainCap) + " (a gap marks a higher value); a mark below the line is a loss.";
    for (let i = 0; i < NA; i++) {
      const tr = el("tr");
      const name = el("td", "left name");
      name.append(el("span", null, players[i].name));
      if (players[i].kind) name.append(el("small", null, players[i].kind));
      name.title = players[i].name + (players[i].kind ? " (" + players[i].kind + ")" : "");
      const spark = el("td", "left spark");
      const canvas = el("canvas");
      canvas.style.width = SPARK_W + "px";
      canvas.style.height = SPARK_H + "px";
      canvas.title = $("spark-head").title;
      const delta = el("span", "delta");
      spark.append(canvas, delta);
      const row = {
        tr: tr, canvas: canvas, delta: delta,
        place: el("td"), score: el("td", "score"), captured: el("td"), streak: el("td"),
        held: el("td", "left"), active: el("td", "left"),
      };
      row.streak.hidden = !hasStreak;
      const first = el("td");
      first.append(animalMark(i));
      tr.append(first, name, row.place, row.score, spark, row.captured, row.streak, row.held, row.active);
      body.append(tr);
      rows.push(row);
    }
  })();

  // Only the lettered tile (the legend names it) plus, for an effect, how long it lasts.
  function setPowerCell(td, type, detail) {
    const key = type + "|" + detail;
    if (td.zsKey === key) return; // unchanged since the last frame: leave the DOM alone
    td.zsKey = key;
    if (type == null) { td.replaceChildren(el("span", "none", "\u2013")); td.title = ""; return; }
    const chip = el("span", "chip");
    chip.append(powerMark(type));
    if (detail) chip.append(el("span", null, detail));
    td.title = powerName(type) + (detail ? ", " + detail : "");
    td.replaceChildren(chip);
  }

  function drawSpark(i) {
    const a = animals[i], canvas = rows[i].canvas;
    const dpr = window.devicePixelRatio || 1;
    if (canvas.width !== Math.round(SPARK_W * dpr)) {
      canvas.width = Math.round(SPARK_W * dpr);
      canvas.height = Math.round(SPARK_H * dpr);
    }
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, SPARK_W, SPARK_H);
    ctx.fillStyle = C.axis;
    ctx.fillRect(0, SPARK_BASE, SPARK_W, 1);
    // One path per colour: a hundred separate fillRect calls per animal per frame were the
    // second-biggest cost of playback.
    const bars = new Path2D(), losses = new Path2D();
    for (let k = 0; k < SPARK_FRAMES; k++) {
      const f = frame - (SPARK_FRAMES - 1) + k;
      if (f < 1) continue;
      const gain = a.score[f] - a.score[f - 1];
      if (gain > 0) {
        const h = Math.max(1, Math.round(Math.min(gain, gainCap) / gainCap * (SPARK_BASE - 3)));
        bars.rect(k, SPARK_BASE - h, 1, h);
        if (gain > gainCap) bars.rect(k, 0, 1, 2); // off the scale: a detached cap above the bar
      } else if (gain < 0) {
        losses.rect(k - 1, SPARK_BASE + 2, 3, SPARK_H - SPARK_BASE - 2);
      }
    }
    ctx.fillStyle = animalColour(i);
    ctx.fill(bars);
    ctx.fillStyle = C.critical;
    ctx.fill(losses);
  }

  function updateScoreboard() {
    const f = frame;
    for (let i = 0; i < NA; i++) {
      const a = animals[i], row = rows[i], score = a.score[f];
      let place = 1;
      for (let j = 0; j < NA; j++) if (animals[j].score[f] > score) place++;
      row.place.textContent = ORDINALS[place - 1] || place + "th";
      row.score.textContent = fmt(score);
      row.delta.textContent = f > 0 ? signed(score - a.score[f - 1]) : "";
      row.captured.textContent = a.captured[f];
      row.tr.classList.toggle("caught", f > 0 && a.captured[f] > a.captured[f - 1]);
      if (hasStreak) {
        row.streak.textContent = a.streak_mult && a.streak_mult[f] != null ? "\u00d7" + +a.streak_mult[f].toFixed(2) : "";
      }
      setPowerCell(row.held, a.held[f], null);
      // In the frame a power-up expires the engine has already cleared it but still applied it.
      setPowerCell(row.active, a.effect[f], a.effect[f] == null ? null : a.at[f] != null ? a.ak[f] + " left" : "last tick");
      drawSpark(i);
    }
  }

  // ----------------------------------------------------------------------------------- chart

  const chart = $("chart");
  const chartLayer = document.createElement("canvas");
  const CHART_TITLES = {
    score: "Score",
    mean: "Score minus the average of all animals",
    gain: "Score gained over the last " + GAIN_FRAMES + " ticks",
  };
  const seriesCache = {};
  let geo = null; // plot geometry and scales of the current chart

  function chartSeries(mode) {
    if (seriesCache[mode]) return seriesCache[mode];
    let out;
    if (mode === "mean") {
      out = animals.map(function () { return new Array(N); });
      for (let f = 0; f < N; f++) {
        let sum = 0;
        for (let i = 0; i < NA; i++) sum += animals[i].score[f];
        for (let i = 0; i < NA; i++) out[i][f] = animals[i].score[f] - sum / NA;
      }
    } else if (mode === "gain") {
      out = animals.map(function (a) {
        return a.score.map(function (v, f) { return v - a.score[Math.max(0, f - GAIN_FRAMES)]; });
      });
    } else {
      out = animals.map(function (a) { return a.score; });
    }
    seriesCache[mode] = out;
    return out;
  }

  function niceStep(span, count) {
    const raw = span / count, mag = Math.pow(10, Math.floor(Math.log10(raw))), n = raw / mag;
    return (n <= 1 ? 1 : n <= 2 ? 2 : n <= 2.5 ? 2.5 : n <= 5 ? 5 : 10) * mag;
  }

  // One style for a whole axis: plain below 10,000, otherwise K or M.
  function axisFormat(limit) {
    function sign(v) { return v < 0 ? "\u2212" : ""; }
    if (limit >= 2e6) return function (v) { return v === 0 ? "0" : sign(v) + +(Math.abs(v) / 1e6).toFixed(2) + "M"; };
    if (limit >= 1e4) return function (v) { return v === 0 ? "0" : sign(v) + +(Math.abs(v) / 1e3).toFixed(1) + "K"; };
    return function (v) { return sign(v) + fmt(Math.abs(v)); };
  }

  function drawChartLayer() {
    const fit = fitCanvas(chart);
    chartLayer.width = chart.width;
    chartLayer.height = chart.height;
    const ctx = chartLayer.getContext("2d");
    ctx.setTransform(fit.dpr, 0, 0, fit.dpr, 0, 0);
    const series = chartSeries(chartMode);
    let lo = 0, hi = 0;
    for (const s of series) for (let f = 0; f < N; f++) { if (s[f] < lo) lo = s[f]; if (s[f] > hi) hi = s[f]; }
    if (hi - lo < 1) hi = lo + 1;
    const step = niceStep(hi - lo, 4);
    lo = Math.floor(lo / step) * step;
    hi = Math.ceil(hi / step) * step;
    const format = axisFormat(Math.max(Math.abs(lo), Math.abs(hi)));

    ctx.font = "11px " + FONT;
    let left = 0;
    for (let v = lo; v <= hi + step / 2; v += step) left = Math.max(left, ctx.measureText(format(v)).width);
    geo = { l: Math.ceil(left) + 10, r: 12, t: 8, b: 20, w: fit.w, h: fit.h, lo: lo, hi: hi, dpr: fit.dpr };
    geo.pw = Math.max(10, geo.w - geo.l - geo.r);
    geo.ph = Math.max(10, geo.h - geo.t - geo.b);
    geo.x = function (f) { return geo.l + f / Math.max(1, LAST) * geo.pw; };
    geo.y = function (v) { return geo.t + (hi - v) / (hi - lo) * geo.ph; };

    ctx.clearRect(0, 0, geo.w, geo.h);
    ctx.textBaseline = "middle";
    ctx.textAlign = "right";
    for (let v = lo; v <= hi + step / 2; v += step) {
      const y = Math.round(geo.y(v)) + 0.5;
      ctx.fillStyle = Math.abs(v) < step / 2 ? C.axis : C.hair;
      ctx.fillRect(geo.l, y - 0.5, geo.pw, 1);
      ctx.fillStyle = C.ink2;
      ctx.fillText(format(Math.abs(v) < step / 2 ? 0 : v), geo.l - 6, y);
    }
    // x axis: tick numbers
    ctx.textAlign = "center";
    ctx.textBaseline = "alphabetic";
    const tickStep = Math.max(1, Math.round(niceStep(Math.max(1, ticks[LAST] - ticks[0]), 6)));
    for (let tk = Math.ceil(ticks[0] / tickStep) * tickStep; tk <= ticks[LAST]; tk += tickStep) {
      const x = geo.x(frameOfTick(tk));
      ctx.fillStyle = C.axis;
      ctx.fillRect(Math.round(x), geo.t + geo.ph, 1, 4);
      ctx.fillStyle = C.ink2;
      ctx.fillText(String(tk), x, geo.h - 4);
    }
    ctx.lineWidth = 2;
    ctx.lineJoin = "round";
    ctx.lineCap = "round";
    for (let i = series.length - 1; i >= 0; i--) {
      ctx.strokeStyle = animalColour(i);
      ctx.beginPath();
      for (let f = 0; f < N; f++) {
        if (f === 0) ctx.moveTo(geo.x(f), geo.y(series[i][f])); else ctx.lineTo(geo.x(f), geo.y(series[i][f]));
      }
      ctx.stroke();
    }
    drawChart();
  }

  // The cached lines plus what moves: the current tick and the hovered tick.
  function drawChart() {
    if (!geo) return;
    const ctx = chart.getContext("2d");
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.clearRect(0, 0, chart.width, chart.height);
    ctx.drawImage(chartLayer, 0, 0);
    ctx.setTransform(geo.dpr, 0, 0, geo.dpr, 0, 0);
    const series = chartSeries(chartMode);
    if (chartHover >= 0 && chartHover !== frame) {
      ctx.fillStyle = C.axis;
      ctx.fillRect(Math.round(geo.x(chartHover)), geo.t, 1, geo.ph);
    }
    const x = geo.x(frame);
    ctx.fillStyle = C.ink2;
    ctx.fillRect(Math.round(x), geo.t, 1, geo.ph);
    for (let i = series.length - 1; i >= 0; i--) {
      const y = geo.y(series[i][frame]);
      ctx.fillStyle = C.surface;
      ctx.beginPath(); ctx.arc(x, y, 6, 0, 6.2832); ctx.fill();
      ctx.fillStyle = animalColour(i);
      ctx.beginPath(); ctx.arc(x, y, 4, 0, 6.2832); ctx.fill();
    }
  }

  function chartFrameAt(event) {
    const box = chart.getBoundingClientRect();
    return clamp(Math.round((event.clientX - box.left - geo.l) / geo.pw * LAST), 0, LAST);
  }
  let chartDragging = false;
  chart.addEventListener("pointerdown", function (e) {
    chartDragging = true;
    chart.setPointerCapture(e.pointerId);
    seek(chartFrameAt(e));
  });
  chart.addEventListener("pointerup", function () { chartDragging = false; });
  chart.addEventListener("pointermove", function (e) {
    if (!geo) return;
    const f = chartFrameAt(e);
    if (chartDragging) seek(f);
    chartHover = f;
    drawChart();
    const series = chartSeries(chartMode);
    const nodes = [el("div", "head", "tick " + ticks[f])];
    const order = animals.map(function (_, i) { return i; }).sort(function (p, q) { return series[q][f] - series[p][f]; });
    for (const i of order) {
      const key = el("span", "line-key");
      key.style.borderTopColor = animalColour(i);
      const value = chartMode === "score" ? fmt(series[i][f]) : signed(series[i][f]);
      nodes.push(tipRow(key, value, i + " " + players[i].name));
    }
    showTip(e.clientX, e.clientY, nodes);
  });
  chart.addEventListener("pointerleave", function () { chartHover = -1; drawChart(); hideTip(); });

  function setChartMode(mode) {
    if (!CHART_TITLES[mode]) return;
    chartMode = mode;
    $("chart-title").textContent = CHART_TITLES[mode];
    for (const b of document.querySelectorAll("[data-chart]")) {
      b.setAttribute("aria-pressed", String(b.dataset.chart === mode));
    }
    drawChartLayer();
  }
  for (const b of document.querySelectorAll("[data-chart]")) {
    b.addEventListener("click", function () { setChartMode(b.dataset.chart); writeFragment(); });
  }
  (function buildChartKeys() {
    for (let i = 0; i < NA; i++) {
      const li = el("li"), key = el("span", "line-key");
      key.style.borderTopColor = "var(--a" + i + ", var(--ink2))";
      li.append(key, el("span", null, i + " " + players[i].name));
      $("chart-keys").append(li);
    }
  })();

  // -------------------------------------------------------------------------------- timeline

  const lanes = $("lanes"), scrub = $("scrub"), playhead = $("playhead");
  const LANES_H = TOP_H + NA * LANE_H + AXIS_H;
  let laneWidth = 100;
  // Set before anything is measured: an unsized canvas is as tall as half its width, which would
  // leave the board almost no room on the first layout.
  lanes.style.height = LANES_H + "px";

  // Frame -> x inside the track; the slider thumb's centre moves between THUMB/2 and width - THUMB/2.
  function trackX(f) { return THUMB / 2 + f / Math.max(1, LAST) * (laneWidth - THUMB); }
  function trackFrame(clientX) {
    const box = lanes.getBoundingClientRect();
    return clamp(Math.round((clientX - box.left - THUMB / 2) / (laneWidth - THUMB) * LAST), 0, LAST);
  }

  function drawLanes() {
    const fit = fitCanvas(lanes, LANES_H), ctx = fit.ctx;
    laneWidth = fit.w;
    ctx.clearRect(0, 0, fit.w, fit.h);
    ctx.fillStyle = C.hair;
    for (let i = 0; i <= NA; i++) ctx.fillRect(0, TOP_H + i * LANE_H, fit.w, 1);

    ctx.font = "11px " + FONT;
    ctx.textBaseline = "alphabetic";
    const tickStep = Math.max(1, Math.round(niceStep(Math.max(1, ticks[LAST] - ticks[0]), 12)));
    for (let tk = Math.ceil(ticks[0] / tickStep) * tickStep; tk <= ticks[LAST]; tk += tickStep) {
      const x = trackX(frameOfTick(tk));
      ctx.fillStyle = C.axis;
      ctx.fillRect(Math.round(x), TOP_H + NA * LANE_H, 1, 3);
      ctx.fillStyle = C.ink2;
      ctx.textAlign = x < 12 ? "left" : x > fit.w - 16 ? "right" : "center";
      ctx.fillText(String(tk), x < 12 ? 0 : x > fit.w - 16 ? fit.w : x, fit.h - 1);
    }

    function laneY(i) { return TOP_H + i * LANE_H + LANE_H / 2 + 0.5; }
    for (const e of events) { // spans underneath
      if (e.kind !== "use") continue;
      const x0 = trackX(e.f), x1 = trackX(e.b + 1);
      ctx.fillStyle = animalColour(e.who);
      roundRect(ctx, x0, laneY(e.who) - 3, Math.max(3, x1 - x0), 6, 2);
      ctx.fill();
    }
    for (const e of events) {
      const x = trackX(e.f);
      if (e.kind === "pick") {
        ctx.fillStyle = C.surface;
        ctx.strokeStyle = animalColour(e.who);
        ctx.lineWidth = 1.5;
        ctx.beginPath(); ctx.arc(x, laneY(e.who), 3, 0, 6.2832); ctx.fill(); ctx.stroke();
      } else if (e.kind === "zk") {
        ctx.fillStyle = C.keeper;
        ctx.fillRect(Math.round(x) - 3, 2, 7, 7);
      }
    }
    ctx.lineCap = "round";
    for (const e of captureEvents) { // crosses on top
      const x = trackX(e.f), y = laneY(e.who);
      for (const pass of [[C.surface, 4], [C.critical, 2]]) {
        ctx.strokeStyle = pass[0];
        ctx.lineWidth = pass[1];
        ctx.beginPath();
        ctx.moveTo(x - 3, y - 3); ctx.lineTo(x + 3, y + 3);
        ctx.moveTo(x + 3, y - 3); ctx.lineTo(x - 3, y + 3);
        ctx.stroke();
      }
    }
    placePlayhead();
  }

  function placePlayhead() { playhead.style.left = (trackX(frame) - 0.5) + "px"; }

  function describeEvent(e) {
    const who = e.kind === "zk" ? null : e.who + " " + players[e.who].name;
    let text;
    if (e.kind === "cap") text = who + " captured";
    else if (e.kind === "use") text = who + " used " + powerName(e.a).toLowerCase() + " (" + (e.b - e.f + 1) + " ticks)";
    else if (e.kind === "pick") text = who + (e.a === 0 ? " ate a power pellet" : " picked up " + powerName(e.a).toLowerCase());
    else text = "zookeeper " + e.who + " appears";
    const mark = e.kind === "zk" ? el("span", "mark keeper", "Z") : animalMark(e.who);
    return tipRow(mark, String(ticks[e.f]), text);
  }

  let laneDragging = false;
  lanes.addEventListener("pointerdown", function (e) {
    laneDragging = true;
    lanes.setPointerCapture(e.pointerId);
    seek(trackFrame(e.clientX));
  });
  lanes.addEventListener("pointerup", function () { laneDragging = false; });
  lanes.addEventListener("pointermove", function (e) {
    const f = trackFrame(e.clientX);
    if (laneDragging) seek(f);
    const box = lanes.getBoundingClientRect(), mx = e.clientX - box.left;
    const near = events.filter(function (ev) {
      return Math.abs(trackX(ev.f) - mx) <= 4 || (ev.kind === "use" && trackX(ev.f) <= mx && mx <= trackX(ev.b + 1));
    }).slice(0, 8);
    const nodes = [el("div", "head", "tick " + ticks[f])];
    for (const ev of near) nodes.push(describeEvent(ev));
    showTip(e.clientX, e.clientY, nodes);
  });
  lanes.addEventListener("pointerleave", hideTip);
  scrub.addEventListener("input", function () { seek(+scrub.value); });

  (function buildLaneLabels() {
    for (let i = 0; i < NA; i++) {
      const mark = animalMark(i);
      mark.title = players[i].name;
      $("lane-labels").append(mark);
    }
  })();

  // ------------------------------------------------------------------- notes and engine state

  const noteNodes = [];
  if (notes) {
    $("notes-panel").hidden = false;
    for (let i = 0; i < NA; i++) {
      const pre = el("pre");
      $("notes").append(animalMark(i), pre);
      noteNodes.push(pre);
    }
  }
  function updateNotes() {
    for (let i = 0; i < noteNodes.length; i++) noteNodes[i].textContent = notes[i][frame] == null ? "\u2013" : notes[i][frame];
  }

  const hasEngineState = Object.keys(globals).length > 0 || keepers.some(function (z) { return z.target; });
  $("engine-panel").hidden = !hasEngineState;
  function updateEngine() {
    if (!hasEngineState) return;
    const f = frame, timers = el("div"), chase = el("div");
    function fact(label, column, suffix) {
      if (!column || column[f] == null) return;
      const span = el("span");
      span.append(label + " ", el("b", null, fmt(column[f])), suffix || "");
      timers.append(span);
    }
    fact("next power-up in", globals.ticks_until_powerup, " ticks");
    fact("next zookeeper in", globals.ticks_until_zookeeper, " ticks");
    fact("obstacle timer", globals.ticks_until_obstacle);
    fact("pellets waiting to respawn", globals.respawn_cells);
    fact("random numbers drawn", globals.rng_calls);
    for (let k = 0; k < keepers.length; k++) {
      const z = keepers[k];
      if (z.x[f] == null || !z.target) continue;
      const span = el("span");
      span.append(el("span", "mark keeper", "Z"), k + " at (" + z.x[f] + ", " + z.y[f] + ") ");
      if (z.target[f] == null) span.append("no target");
      else {
        span.append("chasing ", animalMark(z.target[f]));
        if (z.ticks_since_target && z.ticks_since_target[f] != null) span.append(" for ", el("b", null, String(z.ticks_since_target[f])));
      }
      chase.append(span);
    }
    $("engine").replaceChildren(timers, chase);
  }

  (function buildHeader() {
    const bits = [];
    if (header.seed != null) bits.push("seed " + header.seed);
    if (header.source) bits.push("source: " + header.source);
    bits.push(fmt(ticks[LAST] - ticks[0]) + " ticks");
    bits.push(W + "\u00d7" + H + " map");
    $("meta").textContent = bits.join(" \u00b7 ");
    if (header.settings) {
      $("settings-panel").hidden = false;
      $("settings").textContent = JSON.stringify(header.settings, null, 1);
    }
  })();

  // -------------------------------------------------------------------------------- playback

  function showFrame() {
    scrub.value = String(frame);
    if (document.activeElement !== $("tickbox")) $("tickbox").value = String(ticks[frame]);
    placePlayhead();
    updateScoreboard();
    updateNotes();
    updateEngine();
    drawChart();
    drawBoard();
  }

  function seek(f) {
    frame = clamp(Math.round(f), 0, LAST);
    pos = frame;
    showFrame();
    if (!playing) writeFragment();
  }

  function loop(now) {
    if (!playing) return;
    // Clamped both ways: the first frame's timestamp can lie before the moment Play was pressed,
    // and a long gap (hidden tab) must not skip ahead.
    pos += clamp(now - lastTime, 0, 250) * speed / TICK_MS;
    lastTime = now;
    if (pos >= LAST) {
      frame = LAST;
      pos = LAST;
      setPlaying(false);
      return;
    }
    const f = Math.floor(pos);
    if (f !== frame) { frame = f; showFrame(); } else drawBoard();
    requestAnimationFrame(loop);
  }

  function setPlaying(on) {
    if (on && frame >= LAST) { frame = 0; pos = 0; }
    playing = on;
    $("b-play").textContent = on ? "Pause" : "Play";
    if (on) {
      lastTime = performance.now();
      requestAnimationFrame(loop);
    } else {
      pos = frame;
      showFrame();
      writeFragment();
    }
  }

  function setSpeed(value) {
    if (SPEEDS.indexOf(value) < 0) return;
    speed = value;
    $("speed").value = String(value);
  }
  function stepSpeed(by) { setSpeed(SPEEDS[clamp(SPEEDS.indexOf(speed) + by, 0, SPEEDS.length - 1)]); }

  function gotoEvent(direction) {
    let target = -1;
    if (direction > 0) {
      for (const f of eventFrames) if (f > frame) { target = f; break; }
    } else {
      for (const f of eventFrames) if (f < frame) target = f;
    }
    if (target >= 0) seek(target);
  }

  for (const s of SPEEDS) {
    const option = el("option", null, s + "\u00d7");
    option.value = String(s);
    $("speed").append(option);
  }
  $("speed").addEventListener("change", function () { setSpeed(+$("speed").value); writeFragment(); });
  $("b-play").addEventListener("click", function () { setPlaying(!playing); });
  $("b-first").addEventListener("click", function () { seek(0); });
  $("b-last").addEventListener("click", function () { seek(LAST); });
  $("b-back20").addEventListener("click", function () { seek(frame - 20); });
  $("b-back1").addEventListener("click", function () { seek(frame - 1); });
  $("b-fwd1").addEventListener("click", function () { seek(frame + 1); });
  $("b-fwd20").addEventListener("click", function () { seek(frame + 20); });
  $("b-prev-event").addEventListener("click", function () { gotoEvent(-1); });
  $("b-next-event").addEventListener("click", function () { gotoEvent(1); });
  $("tickbox").addEventListener("change", function () {
    const value = Number($("tickbox").value);
    if (Number.isFinite(value)) seek(frameOfTick(value));
  });
  scrub.max = String(LAST);
  $("tickbox").min = String(ticks[0]);
  $("tickbox").max = String(ticks[LAST]);
  $("tick-total").textContent = "of " + ticks[LAST];

  document.addEventListener("keydown", function (e) {
    if (e.ctrlKey || e.metaKey || e.altKey) return;
    const target = e.target, tag = target && target.tagName;
    // Leave typing in the tick box and choosing a speed alone.
    if ((tag === "INPUT" && target.type !== "range") || tag === "SELECT" || tag === "TEXTAREA") return;
    switch (e.key) {
      case " ":
        if (tag === "BUTTON" || tag === "SUMMARY") return; // Space presses the focused button
        setPlaying(!playing);
        break;
      case "ArrowLeft": seek(frame - (e.shiftKey ? 20 : 1)); break;
      case "ArrowRight": seek(frame + (e.shiftKey ? 20 : 1)); break;
      case "ArrowUp": stepSpeed(1); writeFragment(); break;
      case "ArrowDown": stepSpeed(-1); writeFragment(); break;
      case "Home": seek(0); break;
      case "End": seek(LAST); break;
      case "n": case "N": gotoEvent(1); break;
      case "p": case "P": gotoEvent(-1); break;
      default: return;
    }
    e.preventDefault();
  });

  // ---------------------------------------------------------------- theme, fragment, layout

  function setTheme(value) {
    theme = value === "light" || value === "dark" ? value : "auto";
    if (theme === "auto") document.documentElement.removeAttribute("data-theme");
    else document.documentElement.setAttribute("data-theme", theme);
    $("theme").textContent = "Theme: " + theme;
    redrawAll();
  }
  $("theme").addEventListener("click", function () {
    setTheme(theme === "auto" ? "light" : theme === "light" ? "dark" : "auto");
    writeFragment();
  });
  window.matchMedia("(prefers-color-scheme: dark)").addEventListener("change", function () { redrawAll(); });

  // #tick=500&speed=8&play=1&theme=dark&chart=gain
  function readFragment() {
    const p = new URLSearchParams(location.hash.replace(/^#/, ""));
    if (p.has("theme")) setTheme(p.get("theme"));
    if (p.has("chart")) setChartMode(p.get("chart"));
    if (p.has("speed")) setSpeed(Number(p.get("speed")));
    if (p.has("tick") && Number.isFinite(Number(p.get("tick")))) seek(frameOfTick(Number(p.get("tick"))));
    if (p.has("play")) setPlaying(p.get("play") !== "0");
  }
  // Keeps the address bar pointing at what is on screen, so that a copied link reopens it.
  function writeFragment() {
    if (playing) return;
    const parts = ["tick=" + ticks[frame]];
    if (speed !== 1) parts.push("speed=" + speed);
    if (theme !== "auto") parts.push("theme=" + theme);
    if (chartMode !== "score") parts.push("chart=" + chartMode);
    try { history.replaceState(null, "", "#" + parts.join("&")); } catch (error) { /* not allowed here; harmless */ }
  }
  window.addEventListener("hashchange", readFragment);

  function redrawAll() {
    readColours();
    sizeBoard();
    drawChartLayer();
    drawLanes();
    showFrame();
  }
  let resizeQueued = false;
  window.addEventListener("resize", function () {
    if (resizeQueued) return;
    resizeQueued = true;
    requestAnimationFrame(function () { resizeQueued = false; redrawAll(); });
  });

  // The room for the board also changes without a window resize (a panel appearing, fonts).
  if (window.ResizeObserver) {
    new ResizeObserver(function () {
      if (cellPixelsThatFit() !== cpx) { sizeBoard(); drawBoard(); }
    }).observe($("board-wrap"));
  }

  // For scripted checks and the browser console.
  window.zsReplay = {
    frames: N,
    seek: seek,
    play: function () { setPlaying(true); },
    pause: function () { setPlaying(false); },
    // Draws a fractional position (frame 10.5 = halfway between frames 10 and 11) the way
    // playback does, without playing; for recordings such as the README animation.
    renderAt: function (p) {
      const was = playing;
      p = clamp(p, 0, LAST);
      frame = Math.floor(p);
      pos = p;
      playing = true;
      showFrame();
      playing = was;
      pos = frame;
    },
    frameOfTick: frameOfTick,
    events: events,
    status: function () {
      return { frame: frame, tick: ticks[frame], playing: playing, speed: speed, theme: theme, chart: chartMode, cellPixels: cpx };
    },
    // The decoded state of one frame in the shape of the replay file, for round-trip checks.
    dump: function (f) {
      const g = gridAt(f), cells = [];
      for (let y = 0; y < H; y++) {
        let row = "";
        for (let x = 0; x < W; x++) row += g[y * W + x].toString(16);
        cells.push(row);
      }
      const skip = { at: 1, ak: 1, av: 1, effect: 1, effect_value: 1 };
      return {
        tick: ticks[f],
        cells: cells,
        animals: animals.map(function (a) {
          const out = {};
          for (const key of Object.keys(a)) if (!skip[key]) out[key] = a[key][f];
          out.active = a.at[f] == null ? null : { type: a.at[f], ticks: a.ak[f], value: a.av[f] };
          return out;
        }),
        zookeepers: keepers.filter(function (z) { return z.x[f] != null; }).map(function (z) {
          const out = {};
          for (const key of Object.keys(z)) out[key] = z[key][f];
          return out;
        }),
        globals: Object.fromEntries(Object.keys(globals).map(function (key) { return [key, globals[key][f]]; })),
        note: notes ? notes.map(function (column) { return column[f]; }) : null,
      };
    },
  };

  redrawAll();
  readFragment();
})();
