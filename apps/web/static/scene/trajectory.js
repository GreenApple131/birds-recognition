// View "trajectory": every moment of the song is a point. Its place tells the timbre (a pure
// whistle or a rattle), the pitch and the loudness; its colour tells the time.
"use strict";

(() => {
  const [WIDTH, HEIGHT, DEPTH] = [2.6, 1.7, 2.2]; // the box: timbre, loudness, pitch
  const AUDIBLE = 0.13; // above the ground; quieter moments have no pitch worth showing
  const TRAIL_S = 1.4; // how long the line behind the current moment glows
  const MEMORY_S = 15; // and how long it stays visible: minutes of song would be a tangle
  const CROWD = 700; // more points than this and each of them gets dimmer
  const PITCH_MARKS_KHZ = [0.3, 0.5, 0.7, 1, 1.5, 2, 3, 4, 5, 6, 8, 10, 12];
  const FLOATS = 5; // of one point: x, y, z, moment (0…1), whether the next one continues the line

  // blue → green → yellow, brighter with time ("viridis" without its darkest part)
  const RAMP = `
    vec3 ramp(float t) {
      const vec3 c[5] = vec3[5](vec3(0.23, 0.38, 0.80), vec3(0.13, 0.62, 0.72),
                                vec3(0.20, 0.78, 0.50), vec3(0.62, 0.86, 0.25), vec3(0.99, 0.90, 0.25));
      float at = clamp(t, 0.0, 1.0) * 4.0;
      int i = int(min(at, 3.0));
      return mix(c[i], c[i + 1], at - float(i));
    }
    uniform vec2 now; // the current moment; 1 once the sound has been started
    uniform vec2 trail; // how long it glows and how long it is remembered
    float glow(float moment) {
      float age = now.x - moment;
      float played = age < 0.0 ? 0.04 : 0.5 * exp(-age / trail.y) + 0.7 * exp(-age / trail.x);
      return mix(0.7, played, now.y);
    }`;

  // A line of WebGL is one pixel wide everywhere: here every piece is a thin rectangle
  const LINE_VERTEX = `#version 300 es
    precision highp float;
    layout(location = 0) in vec3 from;
    layout(location = 1) in vec2 info;
    layout(location = 2) in vec3 to;
    uniform mat4 camera;
    uniform vec2 screen;
    uniform float thickness;
    uniform vec3 stretch; // y = 0 gives the shadow on the floor
    uniform vec4 paint; // a fixed colour with its strength, or w = 0 for the colour of the time
    uniform float strength;
    out vec3 light;
    out float side;
    ${RAMP}
    void main() {
      vec4 a = camera * vec4(from * stretch, 1.0);
      vec4 b = camera * vec4(to * stretch, 1.0);
      vec2 along = (b.xy / b.w - a.xy / a.w) * screen;
      along = length(along) > 0.001 ? normalize(along) : vec2(1.0, 0.0);
      side = float(gl_VertexID % 2) * 2.0 - 1.0;
      vec4 end = gl_VertexID < 2 ? a : b;
      end.xy += vec2(-along.y, along.x) * side * thickness / screen * end.w;
      bool drawn = info.y > 0.5 && a.w > 0.05 && b.w > 0.05;
      gl_Position = drawn ? end : vec4(2.0, 2.0, 2.0, 1.0);
      // like the beam of an oscilloscope: the faster it moves, the fainter the line
      float speed = distance(from, to) / 0.3;
      light = paint.w > 0.0 ? paint.rgb * paint.w
                            : ramp(info.x) * glow(info.x) * strength / (1.0 + speed * speed);
    }`;
  const LINE_FRAGMENT = `#version 300 es
    precision highp float;
    in vec3 light;
    in float side;
    out vec4 colour;
    void main() { colour = vec4(light * (1.0 - side * side), 1.0); }`;

  const DOT_VERTEX = `#version 300 es
    precision highp float;
    layout(location = 0) in vec3 from;
    layout(location = 1) in vec2 info;
    uniform mat4 camera;
    uniform vec3 stretch;
    uniform float size;
    uniform float strength;
    out vec3 light;
    ${RAMP}
    void main() {
      gl_Position = camera * vec4(from * stretch, 1.0);
      float bright = strength > 1.0 ? 1.0 : glow(info.x) * strength;
      gl_PointSize = size * (0.6 + 0.4 * bright) * 4.5 / max(gl_Position.w, 0.5);
      light = mix(ramp(info.x), vec3(1.0), strength > 1.0 ? 0.6 : 0.0) * bright;
    }`;
  const DOT_FRAGMENT = `#version 300 es
    precision highp float;
    in vec3 light;
    out vec4 colour;
    void main() {
      float r = length(gl_PointCoord - 0.5) * 2.0;
      colour = vec4(light * exp(-4.0 * r * r) * (1.0 - smoothstep(0.8, 1.0, r)), 1.0);
    }`;

  // --- three numbers for every moment ---

  // The picture holds decibels. The ground is taken away as power, the way sounds add up.
  function measure({ values, clean, ground, columns, bands, rangeDb }) {
    const power = (share) => 10 ** ((share * rangeDb) / 10);
    const groundPower = Float64Array.from(ground, power);
    const moments = new Array(columns).fill(null);
    const p = new Float64Array(bands);
    for (let x = 0; x < columns; x++) {
      let total = 0;
      let top = 0;
      let level = 0;
      for (let band = 0; band < bands; band++) {
        const at = band * columns + x;
        p[band] = clean[at] > 0 ? Math.max(power(values[at]) - groundPower[band], 0) : 0;
        total += p[band];
        level = Math.max(level, clean[at]);
        if (p[band] > p[top]) top = band;
      }
      if (level < AUDIBLE || total === 0) continue;
      // pitch: the loudest band and its neighbours, so that it does not move in steps
      let [sum, weighted] = [0, 0];
      for (let band = Math.max(top - 1, 0); band <= Math.min(top + 1, bands - 1); band++) {
        sum += p[band];
        weighted += p[band] * band;
      }
      // timbre: entropy. All power in one band gives 0, evenly spread over all of them gives 1
      let entropy = 0;
      for (const v of p) if (v > 0) entropy -= (v / total) * Math.log(v / total);
      moments[x] = {
        pitch: weighted / sum,
        timbre: entropy / Math.log(bands),
        loudness: (10 * Math.log10(total)) / rangeDb,
        power: total,
      };
    }
    return smoothed(moments);
  }

  // Along time, louder moments weigh more; never across a pause or a jump to another pitch
  function smoothed(moments) {
    const weights = [1, 0.75, 0.3];
    return moments.map((m, x) => {
      if (!m) return null;
      const sums = { pitch: 0, timbre: 0, loudness: 0 };
      let all = 0;
      for (const step of [-1, 1]) {
        for (let i = step === 1 ? 0 : 1; i < weights.length; i++) {
          const other = moments[x + step * i];
          if (!other || Math.abs(other.pitch - m.pitch) > 6) break;
          const w = weights[i] * Math.sqrt(other.power);
          for (const key in sums) sums[key] += w * other[key];
          all += w;
        }
      }
      for (const key in sums) sums[key] /= all;
      return sums;
    });
  }

  // From the lowest to the highest value, without the few outliers
  function rangeOf(numbers, least) {
    const sorted = Float64Array.from(numbers).sort();
    const pick = (share) => sorted[Math.round(share * (sorted.length - 1))] ?? 0;
    const [low, high] = [pick(0.01), pick(0.99)];
    const extra = Math.max(least - (high - low), 0) / 2 + (high - low) * 0.06;
    return [low - extra, high + extra];
  }

  function create({ gl, program, marks, clock, bandHz }, sound) {
    const moments = measure(sound);
    const heard = moments.filter(Boolean);
    const ranges = {
      timbre: rangeOf(heard.map((m) => m.timbre), 0.25),
      pitch: rangeOf(heard.map((m) => m.pitch), 24),
      loudness: rangeOf(heard.map((m) => m.loudness), 0.2),
    };
    const share = (key, v) => {
      const [low, high] = ranges[key];
      return Math.min(Math.max((v - low) / (high - low), 0), 1);
    };
    const across = (s) => (s - 0.5) * WIDTH;
    const deep = (s) => (0.5 - s) * DEPTH;

    const points = new Float32Array(FLOATS * (heard.length + 1));
    const pointOf = new Int32Array(moments.length).fill(-1);
    let count = 0;
    moments.forEach((m, x) => {
      if (!m) return;
      pointOf[x] = count;
      points.set([
        across(share("timbre", m.timbre)), share("loudness", m.loudness) * HEIGHT,
        deep(share("pitch", m.pitch)), x / moments.length, moments[x + 1] ? 1 : 0,
      ], FLOATS * count++);
    });

    const lines = program(LINE_VERTEX, LINE_FRAGMENT);
    const dots = program(DOT_VERTEX, DOT_FRAGMENT);
    const song = buffers(points);
    const box = buffers(new Float32Array(FLOATS));

    function buffers(data) {
      const buffer = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, buffer);
      gl.bufferData(gl.ARRAY_BUFFER, data, gl.STATIC_DRAW);
      const bind = (divisor, parts) => {
        const vao = gl.createVertexArray();
        gl.bindVertexArray(vao);
        for (const [location, size, offset] of parts) {
          gl.enableVertexAttribArray(location);
          gl.vertexAttribPointer(location, size, gl.FLOAT, false, 4 * FLOATS, 4 * offset);
          gl.vertexAttribDivisor(location, divisor);
        }
        return vao;
      };
      const point = [[0, 3, 0], [1, 2, 3]];
      // a piece of line starts at one point and ends at the next one in the same buffer
      return { buffer, asLines: bind(1, [...point, [2, 3, FLOATS]]), asDots: bind(0, point) };
    }

    const spaced = []; // marks of the pitch that fit into the box and do not touch
    for (const [text, place] of marks(PITCH_MARKS_KHZ)) {
      const [low, high] = ranges.pitch;
      const at = (place * bandHz.length - 0.5 - low) / (high - low);
      if (at >= 0 && at <= 1 && at - (spaced.at(-1)?.[1] ?? -1) >= 0.13) spaced.push([text, at]);
    }

    // The floor and the two walls behind the song, seen from where the viewer stands
    function boxLines(yaw) {
      const [x, z] = [-Math.sign(Math.sin(yaw) || 1) * WIDTH / 2, -Math.sign(Math.cos(yaw) || 1) * DEPTH / 2];
      const pieces = [
        [-x, 0, z, x, 0, z], [x, 0, -z, x, 0, z], [x, 0, z, x, HEIGHT, z],
        [-x, HEIGHT, z, x, HEIGHT, z], [x, HEIGHT, -z, x, HEIGHT, z],
        [-x, 0, z, -x, HEIGHT, z], [x, 0, -z, x, HEIGHT, -z],
        [-x, 0, -z, x, 0, -z], [-x, 0, -z, -x, 0, z],
        ...spaced.map(([, place]) => [-WIDTH / 2, 0, deep(place), WIDTH / 2, 0, deep(place)]),
      ];
      return new Float32Array(pieces.flatMap((p) => [p[0], p[1], p[2], 0, 1, p[3], p[4], p[5], 0, 0]));
    }

    function paint({ at, duration, yaw, camera, rise, width, height, scale }) {
      const now = [at / duration, at > 0 ? 1 : 0];
      gl.disable(gl.DEPTH_TEST);
      gl.enable(gl.BLEND);
      gl.blendFunc(gl.ONE, gl.ONE); // everything here is light

      gl.useProgram(lines.p);
      gl.uniformMatrix4fv(lines.at("camera"), false, camera);
      gl.uniform2f(lines.at("screen"), width, height);
      gl.uniform2f(lines.at("now"), ...now);
      gl.uniform2f(lines.at("trail"), TRAIL_S / duration, MEMORY_S / duration);

      const frame = boxLines(yaw);
      gl.bindBuffer(gl.ARRAY_BUFFER, box.buffer);
      gl.bufferData(gl.ARRAY_BUFFER, frame, gl.DYNAMIC_DRAW);
      gl.bindVertexArray(box.asLines);
      gl.uniform3f(lines.at("stretch"), 1, 1, 1);
      gl.uniform1f(lines.at("thickness"), 1.3 * scale);
      gl.uniform4f(lines.at("paint"), 0.5, 0.52, 0.66, 0.4);
      gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, frame.length / FLOATS - 1);

      if (!count) return;
      const visible = at > 0 ? count * Math.min(1, (2 * MEMORY_S) / duration) : count;
      const crowd = Math.min(1, Math.sqrt(CROWD / visible));
      gl.bindVertexArray(song.asLines);
      gl.uniform4f(lines.at("paint"), 0, 0, 0, 0);
      gl.uniform3f(lines.at("stretch"), 1, 0, 1);
      gl.uniform1f(lines.at("strength"), 0.16 * crowd);
      gl.uniform1f(lines.at("thickness"), 2.5 * scale);
      gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, count - 1);
      gl.uniform3f(lines.at("stretch"), 1, rise, 1);
      gl.uniform1f(lines.at("strength"), 0.8 * crowd);
      gl.uniform1f(lines.at("thickness"), 1.9 * scale);
      gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, count - 1);

      gl.useProgram(dots.p);
      gl.uniformMatrix4fv(dots.at("camera"), false, camera);
      gl.uniform2f(dots.at("now"), ...now);
      gl.uniform2f(dots.at("trail"), TRAIL_S / duration, MEMORY_S / duration);
      gl.uniform3f(dots.at("stretch"), 1, rise, 1);
      gl.uniform1f(dots.at("strength"), 0.8 * crowd);
      gl.uniform1f(dots.at("size"), 9 * scale);
      gl.bindVertexArray(song.asDots);
      gl.drawArrays(gl.POINTS, 0, count);
      const head = pointOf[columnAt(at, duration)];
      if (at > 0 && head >= 0) {
        gl.uniform1f(dots.at("strength"), 2);
        gl.uniform1f(dots.at("size"), 34 * scale);
        gl.drawArrays(gl.POINTS, head, 1);
      }
      gl.disable(gl.BLEND);
    }

    const columnAt = (at, duration) =>
      Math.min(Math.floor((at / duration) * moments.length), moments.length - 1);

    function labels({ yaw }) {
      const z = (Math.cos(yaw) >= 0 ? 1 : -1) * (DEPTH / 2 + 0.14); // the sides near the viewer
      const x = (Math.sin(yaw) >= 0 ? 1 : -1) * (WIDTH / 2 + 0.2);
      return [
        ["чистий свист", -WIDTH / 2 + 0.3, 0, z],
        ["тембр", 0, 0, z],
        ["тріск", WIDTH / 2 - 0.2, 0, z],
        ["гучність ↑", x, HEIGHT * 0.55, -z],
        ...spaced.map(([text, place]) => [text, x, 0, deep(place)]),
      ];
    }

    function readout({ at, duration }) {
      if (at === 0) return "";
      const m = moments[columnAt(at, duration)];
      if (!m) return `${clock(at)} · тиша`;
      const below = Math.min(Math.floor(m.pitch), bandHz.length - 2);
      const hz = bandHz[below] + (m.pitch - below) * (bandHz[below + 1] - bandHz[below]);
      return `${clock(at)} · ${Math.round(hz / 10) * 10} Гц`;
    }

    return { paint, labels, readout, distance: 5.9, narrow: 1.35, centre: HEIGHT / 2 - 0.22 };
  }

  (globalThis.sceneViews ??= {}).trajectory = create;
})();
