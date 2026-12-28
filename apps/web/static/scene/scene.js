// The 3D page: sound, camera, labels and controls. What is drawn is up to the views
// (relief.js, trajectory.js), which are loaded first and share one canvas.
"use strict";

(() => {
  // the palette of audio_core/spectrogram.py: the loudness is read back from these colours
  const COLOURS = [
    [0, 0, 4],
    [28, 16, 68],
    [79, 18, 123],
    [129, 37, 129],
    [181, 54, 122],
    [229, 80, 100],
    [251, 135, 97],
    [254, 194, 135],
    [252, 253, 191],
  ];
  const ROWS_PER_BAND = 2; // the picture is 256 px high, the spectrogram has 128 bands
  const RANGE_DB = 70; // from the darkest colour to the brightest
  const COLUMNS_PER_SECOND = 100; // of a picture that was not shrunk
  const HOME = { yaw: -0.42, pitch: 0.62, zoom: 1 };
  const SWAY = 0.3; // radians to each side while the bird sings

  const clock = (s) => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, "0")}`;
  const clamp = (v, low, high) => Math.min(Math.max(v, low), high);

  // --- from the picture to loudness ---

  function readSound(image) {
    const columns = image.naturalWidth;
    const bands = image.naturalHeight / ROWS_PER_BAND;
    const canvas = document.createElement("canvas");
    canvas.width = columns;
    canvas.height = image.naturalHeight;
    const context = canvas.getContext("2d", { willReadFrequently: true });
    context.drawImage(image, 0, 0);
    const pixels = context.getImageData(0, 0, columns, canvas.height).data;

    // red + green + blue grows with the loudness, so the sum alone tells the place in the palette
    const sums = COLOURS.map(([r, g, b]) => r + g + b);
    const loudness = new Float32Array(sums.at(-1) + 1);
    for (let sum = 0, i = 0; sum < loudness.length; sum++) {
      while (i < sums.length - 2 && sum > sums[i + 1]) i++;
      loudness[sum] = clamp((i + (sum - sums[i]) / (sums[i + 1] - sums[i])) / (sums.length - 1), 0, 1);
    }

    const values = new Float32Array(columns * bands); // the lowest band first
    for (let band = 0; band < bands; band++) {
      const row = canvas.height - 1 - band * ROWS_PER_BAND;
      for (let x = 0; x < columns; x++) {
        const p = 4 * (row * columns + x);
        const sum = pixels[p] + pixels[p + 1] + pixels[p + 2];
        values[band * columns + x] = loudness[Math.min(sum, loudness.length - 1)];
      }
    }
    const heights = values.slice();
    const ground = flattenGround(heights, columns, bands);
    const clean = heights.slice();
    smooth(heights, columns, bands, 1, columns);
    smooth(heights, columns, bands, columns, 1);
    // values: loudness as it was; clean: above the ground; heights: the same, smoothed to look at
    return { values, clean, heights, ground, columns, bands, rangeDb: RANGE_DB };
  }

  // Wind and traffic fill the low bands all the time: what a band usually holds is the ground.
  // Not above the usual level of the whole picture, or a bird that never stops would vanish.
  function flattenGround(values, columns, bands) {
    const usual = (part, share) => part.slice().sort()[Math.floor(share * (part.length - 1))];
    const grounds = new Float32Array(bands);
    const limit = usual(values.filter((_, i) => i % 7 === 0), 0.8);
    for (let band = 0; band < bands; band++) {
      const row = values.subarray(band * columns, (band + 1) * columns);
      const ground = Math.min(usual(row, 0.6), limit) + 0.06;
      grounds[band] = ground;
      for (let x = 0; x < columns; x++) {
        row[x] = Math.pow(clamp((row[x] - ground) / (1 - ground), 0, 1), 1.15);
      }
    }
    return grounds;
  }

  function smooth(values, columns, bands, stride, other) {
    const length = stride === 1 ? columns : bands;
    const lines = stride === 1 ? bands : columns;
    for (let line = 0; line < lines; line++) {
      let before = values[line * other];
      for (let i = 0; i < length; i++) {
        const at = line * other + i * stride;
        const here = values[at];
        const after = i + 1 < length ? values[at + stride] : here;
        values[at] = (before + 2 * here + after) / 4;
        before = here;
      }
    }
  }

  // --- the camera ---

  function cameraOf({ yaw, pitch, zoom }, aspect, view) {
    // a narrow screen has to step back to see the whole length
    const distance = (view.distance * Math.max(1, view.narrow / aspect)) / zoom;
    const eye = [
      distance * Math.sin(yaw) * Math.cos(pitch),
      distance * Math.sin(pitch) + view.centre,
      distance * Math.cos(yaw) * Math.cos(pitch),
    ];
    const [sy, cy, sp, cp] = [Math.sin(yaw), Math.cos(yaw), Math.sin(pitch), Math.cos(pitch)];
    const right = [cy, 0, -sy];
    const up = [-sy * sp, cp, -cy * sp];
    const back = [sy * cp, sp, cy * cp];
    const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    const f = 1 / Math.tan(0.3);
    const [near, far] = [0.1, 40];
    const a = (far + near) / (near - far);
    const b = (2 * far * near) / (near - far);
    const m = [];
    for (let i = 0; i < 3; i++) m.push((f / aspect) * right[i], f * up[i], a * back[i], -back[i]);
    m.push((-f / aspect) * dot(right, eye), -f * dot(up, eye), -a * dot(back, eye) + b, dot(back, eye));
    return new Float32Array(m);
  }

  // --- WebGL ---

  function createTools(gl, bandHz) {
    const program = (vertex, fragment) => {
      const p = gl.createProgram();
      for (const [type, source] of [[gl.VERTEX_SHADER, vertex], [gl.FRAGMENT_SHADER, fragment]]) {
        const shader = gl.createShader(type);
        gl.shaderSource(shader, source);
        gl.compileShader(shader);
        gl.attachShader(p, shader);
        if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS) && !gl.isContextLost()) {
          throw new Error(gl.getShaderInfoLog(shader));
        }
      }
      gl.linkProgram(p);
      const places = new Map();
      const at = (name) => {
        if (!places.has(name)) places.set(name, gl.getUniformLocation(p, name));
        return places.get(name);
      };
      return { p, at };
    };
    const texture = (values, width, height) => {
      const t = gl.createTexture();
      gl.bindTexture(gl.TEXTURE_2D, t);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.R16F, width, height, 0, gl.RED, gl.FLOAT, values);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
      return t;
    };
    // [["1 кГц", share of the axis], …]
    const marks = (khz) => khz.map((k) => [`${String(k).replace(".", ",")} кГц`, (bandOf(bandHz, k * 1000) + 0.5) / bandHz.length]);
    return { gl, program, texture, marks, clock, colours: COLOURS, bandHz };
  }

  // Between two bands, too: 3.5 is halfway from the third to the fourth
  function bandOf(bandHz, hz) {
    const above = clamp(bandHz.findIndex((f) => f >= hz), 1, bandHz.length - 1);
    return above - 1 + (hz - bandHz[above - 1]) / (bandHz[above] - bandHz[above - 1]);
  }

  // --- the page ---

  async function setUp(scene) {
    const stage = scene.querySelector(".stage");
    const canvas = scene.querySelector("canvas");
    const picture = scene.querySelector(".flat");
    const labels = scene.querySelector(".labels");
    const audio = scene.querySelector("audio");
    const button = scene.querySelector(".play");
    const slider = scene.querySelector(".seek");
    const now = scene.querySelector(".now");
    const total = scene.querySelector(".total");
    const failed = scene.querySelector(".playback-error");
    const full = scene.querySelector(".full");
    const calm = matchMedia("(prefers-reduced-motion: reduce)").matches;
    const bandHz = JSON.parse(scene.dataset.bandHz);
    const strip = scene.querySelector(".strip");
    const cursor = scene.querySelector(".strip .cursor");
    const readout = scene.querySelector(".readout");
    const tabs = [...scene.querySelectorAll("[data-view]")];

    let duration = Number(scene.dataset.duration) || 0;
    let gl = null;
    let views = null;
    let shown = location.hash.slice(1);
    if (!Object.hasOwn(sceneViews, shown)) shown = "relief";
    let sound = null;
    let view = { ...HOME };
    let touched = false; // the visitor has turned the scene: it stops swaying
    let swayed = 0;
    let shownAt = null;
    let lastFrame = null;
    let frame = null;

    // --- sound; works without WebGL, too ---
    const play = () => audio.play().catch((error) => {
      if (error.name !== "AbortError") failed.hidden = false;
    });
    const toggle = () => (audio.paused ? play() : audio.pause());
    const learnDuration = () => {
      if (!Number.isFinite(audio.duration)) return;
      duration = audio.duration;
      slider.max = duration;
      total.textContent = clock(duration);
      redraw();
    };
    button.addEventListener("click", toggle);
    slider.addEventListener("input", () => {
      audio.currentTime = Number(slider.value);
      redraw();
    });
    audio.addEventListener("play", () => {
      failed.hidden = true;
      button.textContent = "❚❚";
      button.setAttribute("aria-label", "Пауза");
      redraw();
    });
    audio.addEventListener("pause", () => {
      button.textContent = "▶";
      button.setAttribute("aria-label", "Слухати");
    });
    audio.addEventListener("seeked", redraw);
    audio.addEventListener("error", () => { failed.hidden = false; });
    audio.addEventListener("loadedmetadata", learnDuration);
    if (audio.error) failed.hidden = false;
    learnDuration();

    strip.addEventListener("click", (event) => {
      const box = strip.getBoundingClientRect();
      audio.currentTime = clamp((event.clientX - box.left) / box.width, 0, 1) * duration;
      redraw();
    });

    // --- drawing, only when something has changed ---
    function redraw() {
      frame ??= requestAnimationFrame(draw);
    }

    function draw(time) {
      frame = null;
      const passed = lastFrame === null ? 0 : Math.min((time - lastFrame) / 1000, 0.1);
      const at = Math.min(audio.currentTime, duration);
      slider.value = at;
      slider.setAttribute("aria-valuetext", clock(at));
      now.textContent = clock(at);
      const playing = !audio.paused && !audio.ended;
      let moving = playing;

      cursor.style.left = `${duration ? (at / duration) * 100 : 0}%`;

      if (views && duration) {
        shownAt ??= time;
        const grown = calm ? 1 : clamp((time - shownAt) / 1200, 0, 1);
        if (grown < 1) moving = true;
        if (playing && !touched && !calm) swayed += passed;
        const yaw = view.yaw + (touched ? 0 : SWAY * Math.sin(swayed * 0.35));

        const view3d = views[shown];
        const state = {
          at, duration, yaw,
          camera: cameraOf({ ...view, yaw }, canvas.width / canvas.height, view3d),
          rise: 1 - (1 - grown) ** 3,
          width: canvas.width, height: canvas.height, scale: canvas.width / stage.clientWidth,
        };
        gl.viewport(0, 0, canvas.width, canvas.height);
        gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
        view3d.paint(state);
        placeLabels(state.camera, view3d.labels(state));
        readout.textContent = view3d.readout?.(state) ?? "";
      }
      lastFrame = moving ? time : null;
      if (moving) redraw();
    }

    // --- labels are ordinary text over the canvas ---
    const pool = [];
    function placeLabels(camera, wanted) {
      while (pool.length < wanted.length) pool.push(labels.appendChild(document.createElement("span")));
      const { clientWidth, clientHeight } = stage;
      pool.forEach((label, i) => {
        label.hidden = i >= wanted.length;
        if (label.hidden) return;
        const [text, x, y, z] = wanted[i];
        const w = camera[3] * x + camera[7] * y + camera[11] * z + camera[15];
        const left = ((camera[0] * x + camera[4] * y + camera[8] * z + camera[12]) / w + 1) / 2;
        const top = (1 - (camera[1] * x + camera[5] * y + camera[9] * z + camera[13]) / w) / 2;
        if (label.textContent !== text) label.textContent = text;
        label.hidden = w <= 0;
        label.style.transform =
          `translate(${left * clientWidth}px, ${top * clientHeight}px) translate(-50%, -50%)`;
      });
    }

    // --- the picture becomes a landscape ---
    const start = () => {
      gl = canvas.getContext("webgl2", { antialias: true, alpha: false });
      if (!gl) throw new Error("no WebGL2");
      gl.clearColor(0.027, 0.024, 0.047, 1);
      const tools = createTools(gl, bandHz);
      views = Object.fromEntries(
        Object.entries(sceneViews).map(([name, create]) => [name, create(tools, sound)]),
      );
    };
    try {
      await picture.decode();
      sound = readSound(picture);
      duration ||= sound.columns / COLUMNS_PER_SECOND;
      start();
    } catch (error) {
      console.warn("3D is not available:", error);
      scene.querySelector(".no-3d").hidden = false;
      return; // the flat picture stays
    }
    scene.classList.add("ready");
    canvas.addEventListener("webglcontextlost", (event) => {
      event.preventDefault();
      views = null;
    });
    canvas.addEventListener("webglcontextrestored", () => { start(); redraw(); });

    new ResizeObserver(() => {
      const scale = Math.min(devicePixelRatio, 2);
      canvas.width = Math.max(1, Math.round(stage.clientWidth * scale));
      canvas.height = Math.max(1, Math.round(stage.clientHeight * scale));
      if (frame !== null) cancelAnimationFrame(frame);
      draw(performance.now()); // at once: a resized canvas is empty
    }).observe(stage);

    // --- which view; kept in the address, also on the way to the next bird ---
    function show(name) {
      shown = name;
      shownAt = null; // it grows again
      scene.dataset.shown = name;
      for (const tab of tabs) tab.setAttribute("aria-pressed", String(tab.dataset.view === name));
      for (const link of document.querySelectorAll(".other-birds a")) link.hash = name;
      redraw();
    }
    for (const tab of tabs) {
      tab.addEventListener("click", () => {
        history.replaceState(null, "", `#${tab.dataset.view}`);
        show(tab.dataset.view);
      });
    }
    show(shown);

    // --- turning and zooming ---
    function turn(dx, dy) {
      if (!touched) {
        view.yaw += SWAY * Math.sin(swayed * 0.35); // go on from where it is now
        touched = true;
      }
      view.yaw += dx;
      view.pitch = clamp(view.pitch + dy, 0.12, 1.5);
      redraw();
    }
    function zoom(factor) {
      view.zoom = clamp(view.zoom * factor, 0.7, 4);
      redraw();
    }
    function reset() {
      view = { ...HOME };
      touched = false;
      swayed = 0;
      redraw();
    }

    const fingers = new Map();
    const spread = () => {
      const [a, b] = [...fingers.values()];
      return Math.hypot(a.x - b.x, a.y - b.y);
    };
    stage.addEventListener("pointerdown", (event) => {
      if (event.button !== 0) return;
      stage.setPointerCapture(event.pointerId);
      fingers.set(event.pointerId, { x: event.clientX, y: event.clientY });
    });
    stage.addEventListener("pointermove", (event) => {
      const last = fingers.get(event.pointerId);
      if (!last) return;
      const apart = fingers.size === 2 ? spread() : 0;
      fingers.set(event.pointerId, { x: event.clientX, y: event.clientY });
      if (fingers.size === 2) zoom(spread() / Math.max(apart, 1));
      else if (fingers.size === 1) {
        turn((last.x - event.clientX) * 0.006, (event.clientY - last.y) * 0.006);
      }
    });
    for (const name of ["pointerup", "pointercancel"]) {
      stage.addEventListener(name, (event) => fingers.delete(event.pointerId));
    }
    stage.addEventListener("wheel", (event) => {
      // otherwise the wheel scrolls the page; a pinch on a touchpad comes with ctrlKey
      if (!event.ctrlKey && document.fullscreenElement !== scene) return;
      event.preventDefault();
      zoom(Math.exp(-clamp(event.deltaY, -50, 50) * 0.006));
    }, { passive: false });
    const keys = {
      ArrowLeft: () => turn(-0.1, 0),
      ArrowRight: () => turn(0.1, 0),
      ArrowUp: () => turn(0, 0.08),
      ArrowDown: () => turn(0, -0.08),
      "+": () => zoom(1.15),
      "=": () => zoom(1.15),
      "-": () => zoom(1 / 1.15),
      0: reset,
      " ": toggle,
    };
    stage.addEventListener("keydown", (event) => {
      if (!Object.hasOwn(keys, event.key) || event.ctrlKey || event.metaKey || event.altKey) return;
      event.preventDefault();
      keys[event.key]();
    });
    scene.querySelector(".closer").addEventListener("click", () => zoom(1.25));
    scene.querySelector(".farther").addEventListener("click", () => zoom(1 / 1.25));
    scene.querySelector(".reset").addEventListener("click", reset);

    if (document.fullscreenEnabled) {
      full.hidden = false;
      full.addEventListener("click", () => {
        if (document.fullscreenElement) document.exitFullscreen();
        else scene.requestFullscreen();
      });
    }
  }

  document.querySelectorAll(".landscape").forEach(setUp);
})();
