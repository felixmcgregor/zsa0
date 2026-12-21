#!/usr/bin/env node
// Checks a page built by build.py in headless Chrome, against the replay it was built from.
//
//   node src/zsa0/viewer/selfcheck.mjs <replay file> <html file> [--shots <dir>]
//
// * round trip: every frame the page decodes (cells, animals, zookeepers, timers, notes) must
//   equal the replay file's state, and no animal or zookeeper may ever stand on a wall;
// * controls: keyboard shortcuts, transport buttons, the timeline, playback, the URL fragment;
// * no console errors or uncaught exceptions; timing of a full redraw per frame;
// * with --shots: screenshots of a few ticks, themes and window sizes to look at.
//
// Needs Node 22+ (built-in WebSocket) and Chrome (CHROME=/path/to/chrome, default google-chrome).
// No npm packages. Exit code 0 only if every check passed.

import { spawn } from "node:child_process";
import { mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { pathToFileURL } from "node:url";
import { gunzipSync } from "node:zlib";

const args = process.argv.slice(2);
const shotsAt = args.indexOf("--shots");
const shotsDir = shotsAt >= 0 ? resolve(args.splice(shotsAt, 2)[1]) : null;
if (args.length !== 2) {
  console.error("usage: node selfcheck.mjs <replay file> <html file> [--shots <dir>]");
  process.exit(2);
}
const [replayPath, htmlPath] = args.map((p) => resolve(p));
const pageUrl = pathToFileURL(htmlPath).href;

let failures = 0;
function check(ok, what, detail = "") {
  if (!ok) failures++;
  console.log(`${ok ? "ok  " : "FAIL"} ${what}${detail ? ": " + detail : ""}`);
}

// ---------------------------------------------------------------------------------- replay

function readReplay(path) {
  let bytes = readFileSync(path);
  if (bytes[0] === 0x1f && bytes[1] === 0x8b) bytes = gunzipSync(bytes);
  const states = [], notes = [];
  for (const text of bytes.toString("utf8").split("\n")) {
    if (!text.trim()) continue;
    const line = JSON.parse(text);
    if (line.type !== "tick") continue;
    states.push(line.state);
    notes.push(line.note || null);
  }
  return { states, notes };
}

const ANIMAL_KEYS = ["x", "y", "score", "captured", "spawn_x", "spawn_y", "held", "dir", "distance",
  "viable", "ticks_on_spawn", "streak_mult", "streak_missed", "power_ups_used", "last_cmd", "has_first_cmd"];
const KEEPER_KEYS = ["x", "y", "dir", "target", "ticks_since_target"];
const GLOBAL_KEYS = ["ticks_until_powerup", "ticks_until_obstacle", "ticks_until_zookeeper", "rng_calls"];

// The page stores booleans as 0/1 and a missing value as null; `undefined` (column not in the
// page because it is null everywhere) also counts as null.
function same(pageValue, fileValue) {
  if (typeof fileValue === "boolean") fileValue = fileValue ? 1 : 0;
  return (pageValue ?? null) === (fileValue ?? null);
}

function compareFrame(dump, state, note) {
  const diffs = [];
  const differ = (what, a, b) => diffs.push(`${what}: page ${JSON.stringify(a)} file ${JSON.stringify(b)}`);
  if (dump.tick !== state.tick) differ("tick", dump.tick, state.tick);
  if (dump.cells.join("\n") !== state.cells.join("\n")) differ("cells", "(grid)", "(grid)");
  if (dump.animals.length !== state.animals.length) differ("animal count", dump.animals.length, state.animals.length);
  state.animals.forEach((a, i) => {
    const d = dump.animals[i] || {};
    for (const key of ANIMAL_KEYS) if (!same(d[key], a[key])) differ(`animal ${i} ${key}`, d[key], a[key]);
    const queue = Array.isArray(a.queue) ? a.queue.join("") : null;
    if (!same(d.queue, queue)) differ(`animal ${i} queue`, d.queue, queue);
    const active = a.active || null;
    if (JSON.stringify(d.active || null) !== JSON.stringify(active && { type: active.type, ticks: active.ticks, value: active.value })) {
      differ(`animal ${i} active`, d.active, active);
    }
  });
  if (dump.zookeepers.length !== state.zookeepers.length) differ("zookeeper count", dump.zookeepers.length, state.zookeepers.length);
  state.zookeepers.forEach((z, k) => {
    const d = dump.zookeepers[k] || {};
    for (const key of KEEPER_KEYS) if (!same(d[key], z[key])) differ(`zookeeper ${k} ${key}`, d[key], z[key]);
  });
  for (const key of GLOBAL_KEYS) if (!same(dump.globals[key], state[key])) differ(key, dump.globals[key], state[key]);
  const waiting = Array.isArray(state.respawn) ? state.respawn.reduce((n, entry) => n + entry[1].length, 0) : null;
  if (!same(dump.globals.respawn_cells, waiting)) differ("respawn cells", dump.globals.respawn_cells, waiting);
  state.animals.forEach((_, i) => {
    const text = note && note[String(i)] != null ? String(note[String(i)]) : null;
    const shown = dump.note ? dump.note[i] : null;
    const expected = text !== null && text.length > 400 ? text.slice(0, 399) + "\u2026" : text;
    if (!same(shown, expected)) differ(`note ${i}`, shown, expected);
  });
  return diffs;
}

// ---------------------------------------------------------------------------------- chrome

const profile = mkdtempSync(join(tmpdir(), "zs-viewer-check-"));
const chrome = spawn(process.env.CHROME || "google-chrome", [
  "--headless=new", "--remote-debugging-port=0", `--user-data-dir=${profile}`, "--no-first-run",
  "--disable-gpu", "--hide-scrollbars", "--window-size=1500,1000", "about:blank",
], { stdio: ["ignore", "ignore", "pipe"] });

function cleanup() {
  chrome.kill();
  try { rmSync(profile, { recursive: true, force: true }); } catch { /* still in use; the OS clears tmp */ }
}

const browserWs = await new Promise((done, fail) => {
  let text = "";
  const timer = setTimeout(() => fail(new Error("Chrome did not start: " + text.slice(0, 500))), 20000);
  chrome.stderr.on("data", (chunk) => {
    text += chunk;
    const match = /DevTools listening on (ws:\/\/\S+)/.exec(text);
    if (match) { clearTimeout(timer); done(match[1]); }
  });
  chrome.on("exit", (code) => fail(new Error(`Chrome exited with code ${code}: ${text.slice(0, 500)}`)));
});

const socket = new WebSocket(browserWs);
await new Promise((done, fail) => { socket.onopen = done; socket.onerror = () => fail(new Error("no DevTools connection")); });
let nextId = 1;
const pending = new Map();
const problems = []; // console errors and uncaught exceptions of the page
socket.onmessage = (message) => {
  const data = JSON.parse(message.data);
  if (data.id && pending.has(data.id)) {
    const { done, fail } = pending.get(data.id);
    pending.delete(data.id);
    if (data.error) fail(new Error(data.error.message)); else done(data.result);
  } else if (data.method === "Runtime.exceptionThrown") {
    const d = data.params.exceptionDetails;
    problems.push("exception: " + (d.exception?.description || d.text));
  } else if (data.method === "Runtime.consoleAPICalled" && ["error", "warning", "assert"].includes(data.params.type)) {
    problems.push("console." + data.params.type + ": " + data.params.args.map((a) => a.value ?? a.description).join(" "));
  } else if (data.method === "Log.entryAdded" && data.params.entry.level === "error") {
    problems.push("log: " + data.params.entry.text);
  }
};
function send(method, params = {}, sessionId) {
  const id = nextId++;
  socket.send(JSON.stringify({ id, method, params, sessionId }));
  return new Promise((done, fail) => pending.set(id, { done, fail }));
}
const sleep = (ms) => new Promise((done) => setTimeout(done, ms));

const { targetId } = await send("Target.createTarget", { url: "about:blank" });
const { sessionId } = await send("Target.attachToTarget", { targetId, flatten: true });
const page = (method, params) => send(method, params, sessionId);
await page("Page.enable");
await page("Runtime.enable");
await page("Log.enable");

async function evaluate(expression) {
  const result = await page("Runtime.evaluate", { expression, returnByValue: true, awaitPromise: true });
  if (result.exceptionDetails) throw new Error("evaluate failed: " + (result.exceptionDetails.exception?.description || result.exceptionDetails.text));
  return result.result.value;
}
async function setViewport(width, height, scale = 1) {
  await page("Emulation.setDeviceMetricsOverride", { width, height, deviceScaleFactor: scale, mobile: false });
}
async function open(fragment = "") {
  // A different fragment alone would not reload the page, so leave it first.
  await page("Page.navigate", { url: "about:blank" });
  await page("Page.navigate", { url: pageUrl + fragment });
  for (let i = 0; i < 200; i++) {
    if (await evaluate("document.readyState === 'complete' && typeof window.zsReplay === 'object'")) return;
    await sleep(50);
  }
  throw new Error("the page did not finish loading");
}
const status = () => evaluate("zsReplay.status()");
async function key(name, { shift = false, code, text } = {}) {
  const base = { key: name, code: code || name, modifiers: shift ? 8 : 0, windowsVirtualKeyCode: KEY_CODES[name] || 0 };
  await page("Input.dispatchKeyEvent", { type: text ? "keyDown" : "rawKeyDown", ...base, text });
  await page("Input.dispatchKeyEvent", { type: "keyUp", ...base });
}
const KEY_CODES = { ArrowLeft: 37, ArrowUp: 38, ArrowRight: 39, ArrowDown: 40, Home: 36, End: 35, " ": 32, n: 78, p: 80 };
async function click(selector, at = 0.5) {
  const box = await evaluate(`(() => { const r = document.querySelector(${JSON.stringify(selector)}).getBoundingClientRect();
    return { x: r.left, y: r.top, w: r.width, h: r.height }; })()`);
  const x = box.x + box.w * at, y = box.y + box.h / 2;
  for (const type of ["mousePressed", "mouseReleased"]) {
    await page("Input.dispatchMouseEvent", { type, x, y, button: "left", clickCount: 1 });
  }
}
async function shot(name) {
  if (!shotsDir) return;
  const { data } = await page("Page.captureScreenshot", { format: "png" });
  const file = join(shotsDir, name + ".png");
  writeFileSync(file, Buffer.from(data, "base64"));
  console.log("     wrote " + file);
}

// ---------------------------------------------------------------------------------- checks

try {
  if (shotsDir) mkdirSync(shotsDir, { recursive: true });
  const { states, notes } = readReplay(replayPath);
  await setViewport(1500, 1000);
  await open();

  const frames = await evaluate("zsReplay.frames");
  check(frames === states.length, "frame count", `${frames} in the page, ${states.length} tick lines in the replay`);

  // Round trip, in batches to keep the messages small.
  let mismatched = 0, firstDiffs = [];
  for (let start = 0; start < states.length; start += 100) {
    const end = Math.min(states.length, start + 100);
    const dumps = JSON.parse(await evaluate(
      `JSON.stringify(Array.from({ length: ${end - start} }, (_, i) => zsReplay.dump(${start} + i)))`));
    dumps.forEach((dump, i) => {
      const diffs = compareFrame(dump, states[start + i], notes[start + i]);
      if (diffs.length) { mismatched++; if (firstDiffs.length < 5) firstDiffs.push(`frame ${start + i}: ${diffs[0]}`); }
    });
  }
  check(mismatched === 0, "round trip of every frame", `${states.length} frames compared, ${mismatched} differ. ${firstDiffs.join("; ")}`);

  // Decoding in a random order must give the same grids as decoding in sequence.
  const randomOrder = await evaluate(`(() => {
    const n = zsReplay.frames, seq = [];
    for (let f = 0; f < n; f++) seq.push(zsReplay.dump(f).cells.join(""));
    let bad = 0, x = 12345;
    for (let k = 0; k < 3000; k++) {
      x = (x * 1103515245 + 12345) & 0x7fffffff;
      const f = x % n;
      if (zsReplay.dump(f).cells.join("") !== seq[f]) bad++;
    }
    return bad;
  })()`);
  check(randomOrder === 0, "random-access decoding of cell grids", `3000 random frames, ${randomOrder} differ`);

  const onWalls = await evaluate(`(() => {
    let bad = 0;
    for (let f = 0; f < zsReplay.frames; f++) {
      const d = zsReplay.dump(f);
      for (const m of d.animals.concat(d.zookeepers)) {
        const row = d.cells[m.y];
        if (!row || row[m.x] === undefined || row[m.x] === "1") bad++;
      }
    }
    return bad;
  })()`);
  check(onWalls === 0, "nobody ever stands on a wall or outside the map (cells[y][x])", `${onWalls} offenders`);

  // Keyboard. Positions scale down for short replays (a scripted scenario can be 5 ticks long);
  // `at` follows the clamped position the viewer should end up on.
  const last = frames - 1;
  const clampFrame = (f) => Math.max(0, Math.min(last, f));
  let at = Math.min(100, Math.floor(last / 2));
  await evaluate(`zsReplay.seek(${at})`);
  await key("ArrowRight");
  at = clampFrame(at + 1);
  check((await status()).frame === at, "Right steps +1");
  await key("ArrowLeft"); await key("ArrowLeft");
  at = clampFrame(clampFrame(at - 1) - 1);
  check((await status()).frame === at, "Left steps -1");
  await key("ArrowRight", { shift: true });
  at = clampFrame(at + 20);
  check((await status()).frame === at, "Shift+Right jumps +20");
  await key("ArrowLeft", { shift: true });
  at = clampFrame(at - 20);
  check((await status()).frame === at, "Shift+Left jumps -20");
  await key("End");
  check((await status()).frame === frames - 1, "End goes to the last frame");
  await key("ArrowRight");
  check((await status()).frame === frames - 1, "Right at the end stays there");
  await key("Home");
  check((await status()).frame === 0, "Home goes to the first frame");
  await key("ArrowUp"); await key("ArrowUp");
  check((await status()).speed === 4, "Up twice sets 4x");
  await key("ArrowDown");
  check((await status()).speed === 2, "Down sets 2x");
  for (let i = 0; i < 9; i++) await key("ArrowUp");
  check((await status()).speed === 32, "speed stops at 32x");

  const eventFrames = await evaluate("Array.from(new Set(zsReplay.events.map(e => e.f))).sort((a, b) => a - b)");
  if (eventFrames.length >= 2) {
    await key("n", { code: "KeyN", text: "n" });
    check((await status()).frame === eventFrames[0], "N goes to the first event", `frame ${eventFrames[0]}`);
    await key("n", { code: "KeyN", text: "n" });
    await key("p", { code: "KeyP", text: "p" });
    check((await status()).frame === eventFrames[0], "N then P returns to it");
  }

  // Playback: 32x is 160 ticks per second. A short replay would be over before the checks look,
  // so it plays at 1x (5 ticks per second) for about half its length instead.
  const long = frames >= 400;
  if (!long) for (let i = 0; i < 5; i++) await key("ArrowDown");
  await evaluate("zsReplay.seek(0)");
  await key(" ", { code: "Space", text: " " });
  check((await status()).playing === true, "Space starts playback");
  await sleep(long ? 1500 : Math.min(1500, last * 100));
  await key(" ", { code: "Space", text: " " });
  const afterPlay = await status();
  check(afterPlay.playing === false, "Space pauses");
  check(!long || (afterPlay.frame > 150 && afterPlay.frame < 330), "32x playback advances about 160 ticks per second",
    `${afterPlay.frame} frames in about 1.5 s`);
  await sleep(200);
  check((await status()).frame === afterPlay.frame, "paused playback stays put");

  // Buttons, slider, tick box.
  at = Math.min(50, Math.floor(last / 2));
  await evaluate(`zsReplay.seek(${at})`);
  await click("#b-fwd20"); await click("#b-fwd1"); await click("#b-back20"); await click("#b-back1");
  at = clampFrame(clampFrame(clampFrame(clampFrame(at + 20) + 1) - 20) - 1);
  check((await status()).frame === at, "transport buttons +20 +1 -20 -1");
  await click("#b-last");
  check((await status()).frame === frames - 1, "End button");
  await click("#b-play");
  await sleep(long ? 300 : Math.min(300, last * 50));
  const replayed = await status();
  check(replayed.playing && replayed.frame < frames - 1, "Play at the end starts over", `frame ${replayed.frame}`);
  await click("#b-play");
  await click("#lanes", 0.5);
  const middle = (await status()).frame;
  check(Math.abs(middle - (frames - 1) / 2) <= frames * 0.01 + 1, "a click in the middle of the timeline seeks there", `frame ${middle}`);
  const aligned = await evaluate(`(() => {
    const head = document.getElementById("playhead").getBoundingClientRect();
    const track = document.getElementById("scrub").getBoundingClientRect();
    const s = zsReplay.status();
    const thumbCentre = track.left + 7 + s.frame / (zsReplay.frames - 1) * (track.width - 14);
    return Math.abs(head.left + head.width / 2 - thumbCentre);
  })()`);
  check(aligned < 1, "the playhead sits under the slider thumb", `${aligned.toFixed(2)} px apart`);
  await evaluate(`(() => { const s = document.getElementById("scrub"); s.value = "${Math.min(7, last)}"; s.dispatchEvent(new Event("input")); })()`);
  check((await status()).frame === Math.min(7, last), "slider input seeks");
  const someTick = states[Math.min(states.length - 1, 321)].tick;
  await evaluate(`(() => { const b = document.getElementById("tickbox"); b.value = "${someTick}"; b.dispatchEvent(new Event("change")); })()`);
  check((await status()).tick === someTick, "tick box seeks", `tick ${someTick}`);
  check((await evaluate("location.hash")).startsWith("#tick=" + someTick), "the address follows the tick", await evaluate("location.hash"));

  // Fragment.
  const lastTick = states[states.length - 1].tick;
  const wanted = states[Math.floor(states.length * 0.6)].tick;
  await open(`#tick=${wanted}&speed=8&theme=dark&chart=gain`);
  const fromFragment = await status();
  check(fromFragment.tick === wanted && fromFragment.speed === 8 && fromFragment.theme === "dark"
    && fromFragment.chart === "gain" && !fromFragment.playing, "fragment tick, speed, theme, chart", JSON.stringify(fromFragment));
  await open(`#tick=${lastTick + 999}`);
  check((await status()).tick === lastTick, "a tick past the end clamps to the last one");
  await open(`#play=1&speed=${long ? 16 : 1}`);
  await sleep(long ? 400 : Math.min(400, last * 100));
  check((await status()).playing === true, "fragment play=1 starts playback");
  await evaluate("zsReplay.pause()");

  // Cost of showing a frame (board, scoreboard, chart cursor, panels), over the whole game.
  await open();
  const timing = await evaluate(`(() => {
    const n = zsReplay.frames, t0 = performance.now();
    for (let f = 0; f < n; f++) zsReplay.seek(f);
    const forward = (performance.now() - t0) / n;
    let x = 777;
    const t1 = performance.now();
    for (let k = 0; k < 500; k++) { x = (x * 1103515245 + 12345) & 0x7fffffff; zsReplay.seek(x % n); }
    return { forward, random: (performance.now() - t1) / 500 };
  })()`);
  check(timing.forward < 6 && timing.random < 6, "showing a frame is fast enough for 32x (6.25 ms per tick)",
    `${timing.forward.toFixed(2)} ms per frame in sequence, ${timing.random.toFixed(2)} ms at random`);

  // Layout: nothing may be wider than the window, and the board must be square and visible.
  for (const [width, height] of [[1500, 1000], [1280, 720], [800, 1100]]) {
    await setViewport(width, height);
    await open(`#tick=${wanted}`);
    const layout = await evaluate(`(() => {
      const b = document.getElementById("board").getBoundingClientRect();
      return { overflow: document.documentElement.scrollWidth - window.innerWidth, w: b.width, h: b.height,
        cell: zsReplay.status().cellPixels, bottom: b.bottom, inner: window.innerHeight };
    })()`);
    // Side by side the board takes most of the height and is fully visible; stacked, the width.
    const fills = width >= 900 ? layout.h >= 0.55 * height && layout.bottom <= height : layout.w >= 0.85 * width;
    check(layout.overflow <= 0 && fills && layout.w === layout.h, `layout at ${width}x${height}`,
      `board ${layout.w}x${layout.h} px, ${layout.cell} px per cell, horizontal overflow ${layout.overflow}`);
  }

  if (shotsDir) {
    const at = (share) => states[Math.floor((states.length - 1) * share)].tick;
    await setViewport(1500, 1000);
    for (const [name, fragment] of [
      ["light-start", `#tick=${states[0].tick}`],
      ["light-quarter", `#tick=${at(0.25)}`],
      ["dark-mid-gain", `#tick=${at(0.5)}&theme=dark&chart=gain`],
      ["dark-end-mean", `#tick=${lastTick}&theme=dark&chart=mean`],
    ]) { await open(fragment); await shot(name); }
    await setViewport(1500, 1000, 2);
    await open(`#tick=${at(0.75)}`); await shot("light-2x");
    await setViewport(800, 1100);
    await open(`#tick=${at(0.4)}`); await shot("narrow");
  }

  check(problems.length === 0, "no console errors or exceptions", problems.slice(0, 5).join(" | "));
} catch (error) {
  failures++;
  console.log("FAIL the check itself broke: " + (error.stack || error));
} finally {
  socket.close();
  cleanup();
}
console.log(failures ? `${failures} check(s) FAILED` : "all checks passed");
process.exit(failures ? 1 : 0);
