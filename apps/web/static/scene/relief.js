// View "relief": time runs along it, pitch goes into the depth, loud sounds are high.
// One mesh that never changes; its heights come from a texture.
"use strict";

(() => {
  const [LENGTH, DEPTH, PEAK] = [3.4, 2, 0.75]; // size of the landscape
  const [ALONG, ACROSS] = [640, 192]; // points of the mesh

  const VERTEX = `#version 300 es
    precision highp float;
    in vec2 at; // 0…1 along time, 0…1 from low to high
    uniform mat4 camera;
    uniform vec3 size;
    uniform highp sampler2D heights;
    uniform vec2 shown; // where the visible part starts and how long it is, in shares
    uniform float rise;
    out vec2 place;
    float height(vec2 p) {
      vec2 edge = smoothstep(vec2(0.0), vec2(0.012, 0.03), min(p, 1.0 - p));
      return texture(heights, vec2(shown.x + p.x * shown.y, p.y)).r * edge.x * edge.y * rise;
    }
    void main() {
      place = at;
      gl_Position = camera * vec4((at.x - 0.5) * size.x, height(at) * size.y,
                                  (0.5 - at.y) * size.z, 1.0);
    }`;

  const FRAGMENT = `#version 300 es
    precision highp float;
    in vec2 place;
    uniform vec3 size;
    uniform highp sampler2D heights;
    uniform vec2 shown;
    uniform float rise;
    uniform vec3 colours[9];
    uniform vec2 seconds; // the first visible second and how many are visible
    uniform float step_s;
    uniform vec4 pitches;
    uniform float now; // 0…1 along the visible part
    uniform float started;
    out vec4 colour;
    float height(vec2 p) {
      vec2 edge = smoothstep(vec2(0.0), vec2(0.012, 0.03), min(p, 1.0 - p));
      return texture(heights, vec2(shown.x + p.x * shown.y, p.y)).r * edge.x * edge.y * rise;
    }
    float line(float distance_to_it, float width) {
      return 1.0 - smoothstep(0.0, 1.5 * width, distance_to_it);
    }
    void main() {
      float h = height(place);
      vec2 d = vec2(0.0025, 0.006);
      vec3 normal = normalize(vec3(
        (height(place - vec2(d.x, 0.0)) - height(place + vec2(d.x, 0.0))) * size.y / (2.0 * d.x * size.x),
        1.0,
        (height(place + vec2(0.0, d.y)) - height(place - vec2(0.0, d.y))) * size.y / (2.0 * d.y * size.z)));
      float light = 0.5 + 0.7 * max(dot(normal, normalize(vec3(-0.5, 0.75, 0.45))), 0.0);

      float level = clamp(h, 0.0, 1.0) * 8.0;
      int below = int(min(level, 7.0));
      vec3 ramp = mix(colours[below], colours[below + 1], level - float(below));
      vec3 lit = ramp * light + ramp * h * 0.45 + vec3(0.035, 0.03, 0.06) * light;

      // a grid on the quiet ground: every second and the marked pitches
      float time = (seconds.x + place.x * seconds.y) / step_s;
      float grid = line(abs(fract(time + 0.5) - 0.5), fwidth(time));
      for (int i = 0; i < 4; i++) {
        grid = max(grid, line(abs(place.y - pitches[i]), fwidth(place.y)));
      }
      lit += vec3(0.16, 0.15, 0.24) * grid * (1.0 - smoothstep(0.0, 0.15, h));

      float ahead = smoothstep(0.0, 0.004, place.x - now) * started;
      lit *= 1.0 - 0.5 * ahead;
      lit += vec3(1.0, 0.85, 0.6) * exp(-pow((place.x - now) * 260.0, 2.0)) * (0.3 + 0.7 * h) * started;
      colour = vec4(lit, 1.0);
    }`;

  // the light curtain at the current moment
  const CURTAIN_VERTEX = `#version 300 es
    precision highp float;
    in vec2 at;
    uniform mat4 camera;
    uniform vec3 size;
    uniform float now;
    out float up;
    void main() {
      up = at.x;
      gl_Position = camera * vec4((now - 0.5) * size.x, at.x * size.y * 1.15,
                                  (0.5 - at.y) * size.z, 1.0);
    }`;
  const CURTAIN_FRAGMENT = `#version 300 es
    precision highp float;
    in float up;
    uniform float started;
    out vec4 colour;
    void main() { colour = vec4(vec3(1.0, 0.8, 0.55) * 0.22 * pow(1.0 - up, 1.5) * started, 1.0); }`;

  function create({ gl, program, texture, colours, clock, marks }, sound) {
    const ground = program(VERTEX, FRAGMENT);
    const curtain = program(CURTAIN_VERTEX, CURTAIN_FRAGMENT);
    const land = mesh(gl, ...gridOf(ALONG, ACROSS));
    const sheet = mesh(gl, ...gridOf(2, 2));
    const heights = texture(sound.heights, sound.columns, sound.bands);
    const pitches = marks([1, 2, 4, 8]);

    gl.useProgram(ground.p);
    gl.uniform3fv(ground.at("colours"), colours.flat().map((v) => v / 255));
    gl.uniform4fv(ground.at("pitches"), pitches.map(([, share]) => share));
    gl.uniform3f(ground.at("size"), LENGTH, PEAK, DEPTH);
    gl.useProgram(curtain.p);
    gl.uniform3f(curtain.at("size"), LENGTH, PEAK, DEPTH);
    // a long recording has fewer columns per second: show more of it
    const windowS = (duration) => Math.min(duration, Math.min(Math.max((300 * duration) / sound.columns, 8), 45));

    // The visible part slides so that the light moves evenly from one end to the other
    function visible({ at, duration }) {
      const span = windowS(duration);
      const from = (at / duration) * (duration - span);
      return { span, from, stepS: [1, 2, 5, 10].find((s) => span / s <= 10) };
    }

    function paint(state) {
      const { at, duration, camera, rise } = state;
      const { span, from, stepS } = visible(state);
      const now = (at - from) / span;
      const started = at > 0 ? 1 : 0;
      gl.enable(gl.DEPTH_TEST);
      gl.useProgram(ground.p);
      gl.bindTexture(gl.TEXTURE_2D, heights);
      gl.uniformMatrix4fv(ground.at("camera"), false, camera);
      gl.uniform2f(ground.at("shown"), from / duration, span / duration);
      gl.uniform2f(ground.at("seconds"), from, span);
      gl.uniform1f(ground.at("step_s"), stepS);
      gl.uniform1f(ground.at("now"), now);
      gl.uniform1f(ground.at("started"), started);
      gl.uniform1f(ground.at("rise"), rise);
      gl.bindVertexArray(land.vao);
      gl.drawElements(gl.TRIANGLES, land.count, gl.UNSIGNED_INT, 0);

      gl.useProgram(curtain.p);
      gl.uniformMatrix4fv(curtain.at("camera"), false, camera);
      gl.uniform1f(curtain.at("now"), now);
      gl.uniform1f(curtain.at("started"), started);
      gl.enable(gl.BLEND);
      gl.blendFunc(gl.ONE, gl.ONE); // light adds up
      gl.depthMask(false);
      gl.bindVertexArray(sheet.vao);
      gl.drawElements(gl.TRIANGLES, sheet.count, gl.UNSIGNED_INT, 0);
      gl.depthMask(true);
      gl.disable(gl.BLEND);
    }

    function labels(state) {
      const { from, span, stepS } = visible(state);
      const z = (Math.cos(state.yaw) >= 0 ? 1 : -1) * (DEPTH / 2 + 0.12); // the side near the viewer
      const x = (Math.sin(state.yaw) >= 0 ? 1 : -1) * (LENGTH / 2 + 0.2);
      const all = [];
      for (let s = Math.ceil(from / stepS) * stepS; s <= from + span; s += stepS) {
        all.push([clock(s), ((s - from) / span - 0.5) * LENGTH, 0, z]);
      }
      for (const [text, share] of pitches) all.push([text, x, 0, (0.5 - share) * DEPTH]);
      return all;
    }

    return { paint, labels, distance: 4.35, narrow: 1.75, centre: -0.02 };
  }

  function mesh(gl, points, triangles) {
    const vao = gl.createVertexArray();
    gl.bindVertexArray(vao);
    gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer());
    gl.bufferData(gl.ARRAY_BUFFER, points, gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, gl.createBuffer());
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, triangles, gl.STATIC_DRAW);
    return { vao, count: triangles.length };
  }

  function gridOf(along, across) {
    const points = new Float32Array(2 * along * across);
    const triangles = new Uint32Array(6 * (along - 1) * (across - 1));
    let t = 0;
    for (let y = 0; y < across; y++) {
      for (let x = 0; x < along; x++) {
        const i = y * along + x;
        points.set([x / (along - 1), y / (across - 1)], 2 * i);
        if (x + 1 < along && y + 1 < across) {
          triangles.set([i, i + 1, i + along, i + 1, i + along + 1, i + along], t);
          t += 6;
        }
      }
    }
    return [points, triangles];
  }

  (globalThis.sceneViews ??= {}).relief = create;
})();
