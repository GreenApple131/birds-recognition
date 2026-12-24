// Player of the result page: sound, outline, spectrogram and detections on one time axis.
import WaveSurfer from "./vendor/wavesurfer-8.1.1.esm.js";

const clock = (s) => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, "0")}`;
const RELOAD_AFTER_MS = 60_000;

function setUp(player) {
  player.dataset.ready = "yes";
  const audio = player.querySelector("audio");
  const button = player.querySelector(".play");
  const now = player.querySelector(".now");
  const failed = player.querySelector(".playback-error");
  const scroll = player.querySelector(".scroll");
  const timeline = player.querySelector(".timeline");
  const cursor = player.querySelector(".cursor");
  const wave = player.querySelector(".wave");
  const duration = Number(player.dataset.duration);
  const moments = document.querySelectorAll("#analysis [data-start]");
  let stopAt = null;
  let loadedAt = Date.now();

  if (wave) {
    const colours = getComputedStyle(document.documentElement);
    WaveSurfer.create({
      container: wave,
      media: audio,
      // from the worker, so nothing is downloaded or decoded to draw it
      peaks: [wave.dataset.peaks.split(",").map((v) => Number(v) / 100)],
      duration,
      height: 56,
      waveColor: colours.getPropertyValue("--ink-soft"),
      progressColor: colours.getPropertyValue("--accent"),
      cursorWidth: 0,
      interact: false, // clicks are handled below, the same way for the whole timeline
      cspNonce: document.querySelector("link[nonce]").nonce,
    });
  }

  function show() {
    const time = audio.currentTime;
    now.textContent = clock(time);
    cursor.style.left = `${Math.min(time / duration, 1) * 100}%`;
    if (stopAt !== null && time >= stopAt) {
      audio.pause();
      select(null);
    }
    if (audio.paused) return;
    const x = (time / duration) * timeline.offsetWidth;
    if (x < scroll.scrollLeft || x > scroll.scrollLeft + scroll.clientWidth) scroll.scrollLeft = x;
    requestAnimationFrame(show);
  }

  function select(moment) {
    stopAt = moment ? Number(moment.dataset.end) : null;
    for (const m of moments) {
      m.classList.toggle("playing", Boolean(moment)
        && m.dataset.start === moment.dataset.start && m.dataset.end === moment.dataset.end);
    }
  }

  function play() {
    audio.play().catch((error) => {
      // "AbortError": paused again before the sound arrived
      if (error.name !== "AbortError") failed.hidden = false;
    });
  }

  button.addEventListener("click", () => {
    if (audio.paused) play();
    else audio.pause();
  });
  for (const m of moments) {
    m.addEventListener("click", () => {
      audio.currentTime = Number(m.dataset.start);
      select(m);
      play();
    });
  }
  timeline.addEventListener("click", (event) => {
    if (event.target.closest("button")) return;
    const box = timeline.getBoundingClientRect();
    select(null);
    audio.currentTime = ((event.clientX - box.left) / box.width) * duration;
    show();
  });

  audio.addEventListener("play", () => {
    failed.hidden = true;
    button.textContent = "❚❚";
    button.setAttribute("aria-label", "Пауза");
    show();
  });
  audio.addEventListener("pause", () => {
    button.textContent = "▶";
    button.setAttribute("aria-label", "Слухати");
  });
  audio.addEventListener("seeked", show);
  audio.addEventListener("error", () => {
    // The link behind the address lives for 15 minutes. Asking again gives a new one.
    if (Date.now() - loadedAt < RELOAD_AFTER_MS) {
      failed.hidden = false;
      return;
    }
    loadedAt = Date.now();
    const time = audio.currentTime;
    audio.load();
    audio.currentTime = time;
  });
}

function setUpAll() {
  document.querySelectorAll(".player:not([data-ready])").forEach(setUp);
}

setUpAll(); // the page of a finished analysis
document.addEventListener("htmx:afterSettle", setUpAll); // the result has just arrived
