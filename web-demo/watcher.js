const WIDTH = 42, HEIGHT = 42, STACK_SIZE = 5, FRAME_BYTES = WIDTH * HEIGHT;
const MAX_FRAMES = 6001, MAX_DECISIONS = 3601;
const byId = (id) => document.getElementById(id);
const select = byId('run'), play = byId('play'), stop = byId('stop'), seek = byId('seek');
const previous = byId('previous'), next = byId('next'), speed = byId('speed');
const log = byId('log'), status = byId('status'), score = byId('score'), source = byId('source');
const time = byId('time');
const native = byId('native'), nativePlaceholder = byId('native-placeholder');
let runs = [], active, frame = 0, clock = 0, last = null, playing = false, animation, generation = 0;
let loadedController, renderedDecision = -2, renderedScore = -1;
let nativeAvailable = false, mediaAnimation, playingToken = 0;

function surface(canvas) {
  const context = canvas.getContext('2d', { alpha: false });
  if (!context) throw Error('This browser cannot display the canvas replay.');
  return { canvas, context, image: context.createImageData(WIDTH, HEIGHT) };
}
const game = surface(byId('game'));
const stack = Array.from({ length: STACK_SIZE }, (_, index) => {
  const figure = document.createElement('figure'), canvas = document.createElement('canvas'), label = document.createElement('figcaption');
  canvas.width = WIDTH;
  canvas.height = HEIGHT;
  canvas.setAttribute('aria-label', `Observation t minus ${STACK_SIZE - index - 1}`);
  label.textContent = `t−${STACK_SIZE - index - 1}`;
  figure.append(canvas, label);
  byId('stack').append(figure);
  return surface(canvas);
});
function clearSurface(target) {
  target.context.fillStyle = '#111111';
  target.context.fillRect(0, 0, WIDTH, HEIGHT);
}
function displayFrame(target, frames, tick) {
  const at = tick * FRAME_BYTES, data = target.image.data;
  for (let i = 0; i < FRAME_BYTES; i++) {
    const pixel = frames[at + i];
    const j = i * 4;
    data[j] = data[j + 1] = data[j + 2] = pixel;
    data[j + 3] = 255;
  }
  target.context.putImageData(target.image, 0, 0);
}

const integer = (value, min, max) => Number.isInteger(value) && value >= min && value <= max;
const filename = (value) => typeof value === 'string' && /^[a-z0-9][a-z0-9_.-]+$/i.test(value) && !value.includes('..');
function validateRun(run) {
  if (!run || typeof run.id !== 'string' || typeof run.title !== 'string' || typeof run.source !== 'string' ||
      !integer(run.seed, 0, 0xffffffff) || !integer(run.fps, 1, 120) ||
      run.width !== WIDTH || run.height !== HEIGHT || !integer(run.frameCount, 2, MAX_FRAMES) || !filename(run.frames) ||
      (run.video !== undefined && (!filename(run.video) || !run.video.endsWith('.mp4'))) ||
      !Array.isArray(run.decisions) || !run.decisions.length || run.decisions.length > MAX_DECISIONS) {
    throw Error('Recording metadata is invalid.');
  }
  for (const [index, item] of run.decisions.entries()) {
    if (!integer(item.tick, 0, run.frameCount - 1) || (index && item.tick <= run.decisions[index - 1].tick) ||
        !integer(item.action, 0, 1) || !Number.isFinite(item.reward) || !integer(item.score, 0, MAX_FRAMES) ||
        ![0, 1, true, false].includes(item.alive) || !Array.isArray(item.stack) ||
        item.stack.length !== STACK_SIZE || item.stack.some((tick) => !integer(tick, 0, item.tick)) ||
        (item.probabilities !== undefined && (!Array.isArray(item.probabilities) || item.probabilities.length !== 2 ||
          item.probabilities.some((p) => !Number.isFinite(p) || p < 0 || p > 1) ||
          Math.abs(item.probabilities[0] + item.probabilities[1] - 1) > 0.001)) ||
        (item.value !== undefined && !Number.isFinite(item.value))) {
      throw Error('Recording telemetry is invalid.');
    }
  }
  if (run.score !== run.decisions.at(-1).score) throw Error('Recording score does not match telemetry.');
  return run;
}

async function fetchFile(file, signal) {
  const response = await fetch(new URL(`./replays/${file}`, import.meta.url), { signal, credentials: 'same-origin' });
  if (!response.ok) throw Error('Could not load the recording data.');
  return response;
}
async function loadFrames(run, signal) {
  const response = await fetchFile(run.frames, signal);
  const bytes = run.frames.endsWith('.gz')
    ? new Uint8Array(await new Response(response.body.pipeThrough(new DecompressionStream('gzip'))).arrayBuffer())
    : new Uint8Array(await response.arrayBuffer());
  if (bytes.length !== run.frameCount * FRAME_BYTES) throw Error('Recording frames are incomplete.');
  return bytes;
}

function decisionAt(decisions, tick) {
  let lo = 0, hi = decisions.length - 1, found = 0;
  while (lo <= hi) {
    const mid = (lo + hi) >> 1;
    if (decisions[mid].tick <= tick) { found = mid; lo = mid + 1; }
    else hi = mid - 1;
  }
  return found;
}

function updateControls() {
  const enabled = !!active;
  play.disabled = stop.disabled = seek.disabled = !enabled;
  previous.disabled = !enabled || frame <= 0;
  next.disabled = !enabled || frame >= active.run.frameCount - 1;
  play.textContent = playing ? 'Pause' : 'Play';
}
function paint() {
  if (!active) return;
  const { run, frames } = active, total = run.frameCount - 1;
  const index = decisionAt(run.decisions, frame);
  const current = run.decisions[index];
  seek.value = frame;
  time.textContent = `${(frame / run.fps).toFixed(1)} / ${(total / run.fps).toFixed(1)} s`;
  const completed = frame === total ? index : index - 1;
  const actualScore = completed >= 0 ? run.decisions[completed].score : 0;
  if (actualScore !== renderedScore) { score.textContent = `Score: ${actualScore}`; renderedScore = actualScore; }
  const key = index * 2 + Number(frame === total);
  if (key !== renderedDecision) {
    renderedDecision = key;
    displayFrame(game, frames, current.stack.at(-1));
    current.stack.forEach((tick, i) => displayFrame(stack[i], frames, tick));
    const first = Math.max(0, index - 7);
    function summary(item, i, done) {
      const probs = item.probabilities
        ? `  p(no_flap)=${item.probabilities[0].toFixed(3)}  p(flap)=${item.probabilities[1].toFixed(3)}` : '';
      const value = Number.isFinite(item.value) ? `  value=${item.value.toFixed(2)}` : '';
      const prefix = `step=${i + 1}  tick=${item.tick}  action=${item.action ? 'flap' : 'no_flap'}${probs}${value}`;
      return done
        ? `${prefix}  reward=${item.reward.toFixed(2)}  score=${item.score}  alive=${Number(item.alive)}`
        : prefix;
    }
    const lines = run.decisions.slice(first, index).map((item, i) => summary(item, first + i, true));
    lines.push(summary(current, index, frame === total));
    log.textContent = [`recording=${run.id}  seed=${run.seed}`, ...lines].join('\n');
    log.scrollTop = log.scrollHeight;
  }
  updateControls();
}

function pause() {
  playing = false;
  playingToken++;
  last = null;
  native.pause();
  cancelAnimationFrame(animation);
  if (mediaAnimation !== undefined) native.cancelVideoFrameCallback(mediaAnimation);
  mediaAnimation = undefined;
  updateControls();
}
function jump(tick) {
  if (!active) return;
  frame = Math.min(active.run.frameCount - 1, Math.max(0, tick));
  clock = frame;
  last = null;
  syncNative();
  paint();
}
function syncNative() {
  if (active && nativeAvailable && native.readyState >= 1) native.currentTime = frame / active.run.fps;
}
function finishPlayback() {
  pause();
  status.textContent = active?.run.terminated === true ? 'Replay finished · collision.' : 'Replay finished.';
}
function advance(now) {
  if (!playing || !active) return;
  const end = active.run.frameCount - 1;
  if (last !== null) clock += (now - last) / 1000 * active.run.fps * Number(speed.value);
  last = now;
  const nextTick = Math.min(end, Math.floor(clock));
  if (nextTick !== frame) { frame = nextTick; paint(); }
  if (frame === end) {
    finishPlayback();
  } else animation = requestAnimationFrame(advance);
}
function advanceNativeFrame(mediaTime) {
  if (!playing || !active || !nativeAvailable) return;
  const end = active.run.frameCount - 1;
  const nextTick = Math.min(end, Math.max(0, Math.round(mediaTime * active.run.fps)));
  if (nextTick !== frame) { frame = nextTick; paint(); }
  if (native.ended) {
    frame = end;
    paint();
    finishPlayback();
  } else watchNativeFrames();
}
function watchNativeFrames() {
  if (typeof native.requestVideoFrameCallback === 'function') {
    mediaAnimation = native.requestVideoFrameCallback((_now, metadata) => {
      mediaAnimation = undefined;
      advanceNativeFrame(metadata.mediaTime);
    });
  } else animation = requestAnimationFrame(() => advanceNativeFrame(native.currentTime));
}
function setNativeUnavailable() {
  if (!nativeAvailable) return;
  nativeAvailable = false;
  nativePlaceholder.hidden = false;
  nativePlaceholder.textContent = 'Native recording unavailable. The grayscale replay still works.';
  if (mediaAnimation !== undefined) native.cancelVideoFrameCallback(mediaAnimation);
  mediaAnimation = undefined;
  cancelAnimationFrame(animation);
  if (playing) {
    clock = frame;
    last = null;
    animation = requestAnimationFrame(advance);
  }
}
native.addEventListener('loadedmetadata', syncNative);
native.addEventListener('loadeddata', () => {
  if (nativeAvailable) nativePlaceholder.hidden = true;
});
native.addEventListener('error', () => { if (native.getAttribute('src')) setNativeUnavailable(); });
native.addEventListener('ended', () => {
  if (!nativeAvailable || !playing || !active) return;
  frame = active.run.frameCount - 1;
  paint();
  finishPlayback();
});
function togglePlay() {
  if (!active) return;
  if (playing) { pause(); status.textContent = 'Paused.'; return; }
  if (frame >= active.run.frameCount - 1) jump(0);
  playing = true;
  last = null;
  status.textContent = 'Playing a recording.';
  updateControls();
  if (nativeAvailable) {
    const token = ++playingToken;
    native.playbackRate = Number(speed.value);
    native.play().then(() => {
      if (token === playingToken && playing && nativeAvailable) watchNativeFrames();
    }).catch(() => { if (token === playingToken && playing) setNativeUnavailable(); });
  } else animation = requestAnimationFrame(advance);
}
async function openRun(run) {
  pause();
  const ticket = ++generation;
  loadedController?.abort();
  loadedController = new AbortController();
  active = undefined;
  nativeAvailable = false;
  native.removeAttribute('src');
  native.load();
  nativePlaceholder.hidden = false;
  nativePlaceholder.textContent = 'Loading native view…';
  updateControls();
  clearSurface(game);
  stack.forEach(clearSurface);
  log.textContent = 'Loading frames…';
  score.textContent = 'Score: —';
  source.textContent = '';
  time.textContent = '0.0 / 0.0 s';
  status.textContent = 'Loading recording…';
  try {
    const frames = await loadFrames(run, loadedController.signal);
    if (ticket !== generation) return;
    active = { run, frames };
    nativeAvailable = !!run.video;
    if (nativeAvailable) native.src = new URL(`./replays/${run.video}`, import.meta.url);
    else nativePlaceholder.textContent = 'This recording has no native color footage.';
    seek.max = run.frameCount - 1;
    renderedDecision = -2;
    renderedScore = -1;
    source.textContent = `Seed ${run.seed} · ${run.source}`;
    jump(0);
    status.textContent = 'Recording ready.';
  } catch {
    if (ticket !== generation) return;
    status.textContent = 'The recording could not load. Try switching recordings.';
    log.textContent = 'No replay data available.';
    nativePlaceholder.textContent = 'No native recording loaded.';
  }
}
play.addEventListener('click', togglePlay);
stop.addEventListener('click', () => { pause(); jump(0); status.textContent = 'Stopped. Back to the start.'; });
previous.addEventListener('click', () => { pause(); jump(frame - 1); status.textContent = 'Paused.'; });
next.addEventListener('click', () => { pause(); jump(frame + 1); status.textContent = 'Paused.'; });
seek.addEventListener('input', () => { pause(); jump(Number(seek.value)); status.textContent = 'Paused.'; });
speed.addEventListener('change', () => { last = null; native.playbackRate = Number(speed.value); });
select.addEventListener('change', () => {
  const run = runs.find((candidate) => candidate.id === select.value);
  if (run) openRun(run);
});
clearSurface(game);
stack.forEach(clearSurface);
updateControls();
try {
  const response = await fetchFile('index.json');
  const manifest = await response.json();
  if (!Array.isArray(manifest.runs) || !manifest.runs.length || manifest.runs.length > 10) throw Error('No recordings.');
  runs = manifest.runs.map(validateRun);
  if (new Set(runs.map((run) => run.id)).size !== runs.length) throw Error('Duplicate recording IDs.');
  select.replaceChildren(...runs.map((run) => new Option(run.title, run.id)));
  select.disabled = false;
  const best = runs.reduce((leader, run) => run.score > leader.score ? run : leader);
  select.value = best.id;
  await openRun(best);
} catch {
  select.replaceChildren(new Option('No recordings available'));
  status.textContent = 'No recordings are available in this build.';
  log.textContent = 'Waiting for native replay captures.';
  nativePlaceholder.textContent = 'No native recording loaded.';
}
