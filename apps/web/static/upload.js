// Upload form: choosing, dropping or recording a file. The request itself is made by htmx.
"use strict";

(() => {
  const RECORD_SECONDS = 60;
  const form = document.getElementById("upload");
  const input = document.getElementById("file");
  const drop = document.getElementById("drop");
  const message = document.getElementById("upload-message");
  const progress = document.getElementById("upload-progress");
  const chosen = document.getElementById("chosen");
  const audio = document.getElementById("chosen-audio");
  let requestKey = null;

  function say(text) {
    message.replaceChildren();
    if (!text) return;
    const line = document.createElement("p");
    line.className = "error";
    line.textContent = text;
    message.append(line);
  }

  function choose(file) {
    say("");
    chosen.hidden = true;
    if (!file) return;
    const limit = Number(form.dataset.maxBytes);
    if (file.size > limit) {
      input.value = "";
      say(`Файл завеликий: можна до ${Math.floor(limit / 1048576)} МБ.`);
      return;
    }
    document.getElementById("chosen-name").textContent = file.name;
    document.getElementById("chosen-size").textContent = `${(file.size / 1048576).toFixed(1)} МБ`;
    URL.revokeObjectURL(audio.src);
    audio.src = URL.createObjectURL(file);
    chosen.hidden = false;
    // One key per chosen file: pressing the button again after a lost answer makes no copy.
    // randomUUID needs https or localhost; without a key the upload still works.
    requestKey = crypto.randomUUID ? crypto.randomUUID() : null;
    document.getElementById("send").focus();
  }

  function put(file) {
    const transfer = new DataTransfer();
    transfer.items.add(file);
    input.files = transfer.files;
    choose(file);
  }

  input.addEventListener("change", () => choose(input.files[0]));
  // the browser forgets the file name on "back", but may keep the file
  if (input.files.length) choose(input.files[0]);

  for (const name of ["dragenter", "dragover"]) {
    drop.addEventListener(name, (event) => { event.preventDefault(); drop.classList.add("over"); });
  }
  drop.addEventListener("dragleave", () => drop.classList.remove("over"));
  drop.addEventListener("drop", (event) => {
    event.preventDefault();
    drop.classList.remove("over");
    if (event.dataTransfer.files.length) put(event.dataTransfer.files[0]);
  });

  // --- the request ---
  form.addEventListener("htmx:configRequest", (event) => {
    if (requestKey) event.detail.headers["Idempotency-Key"] = requestKey;
  });
  form.addEventListener("htmx:beforeRequest", () => {
    say("");
    progress.value = 0;
    progress.hidden = false;
  });
  form.addEventListener("htmx:xhr:progress", (event) => {
    if (event.detail.lengthComputable) {
      progress.value = (100 * event.detail.loaded) / event.detail.total;
    }
  });
  form.addEventListener("htmx:afterRequest", () => { progress.hidden = true; });
  // the server explains errors in HTML; by default htmx shows only successful answers
  form.addEventListener("htmx:beforeSwap", (event) => {
    event.detail.shouldSwap = event.detail.xhr.status >= 400;
  });
  form.addEventListener("htmx:sendError", () => {
    say("Не вдалося надіслати файл. Перевірте інтернет і спробуйте ще раз.");
  });

  // --- the microphone ---
  const button = document.getElementById("record");
  const label = document.getElementById("record-label");
  const hint = document.getElementById("record-hint");
  let recorder = null;

  if (!navigator.mediaDevices || !window.MediaRecorder) {
    button.disabled = true;
    hint.textContent = window.isSecureContext
      ? "Цей браузер не вміє записувати звук."
      : "Мікрофон працює лише на сторінках https.";
  }

  button.addEventListener("click", async () => {
    if (recorder) {
      recorder.stop();
      return;
    }
    say("");
    let stream;
    button.disabled = true; // a second click while the browser asks would start a second one
    try {
      // These filters are made for speech: they take birdsong for noise and remove it
      stream = await navigator.mediaDevices.getUserMedia({
        audio: { echoCancellation: false, noiseSuppression: false, autoGainControl: false },
      });
    } catch (error) {
      say(error.name === "NotFoundError"
        ? "Мікрофон не знайдено."
        : "Немає доступу до мікрофона. Дозвольте його для цього сайту в налаштуваннях браузера.");
      return;
    } finally {
      button.disabled = false;
    }
    record(stream);
  });

  function record(stream) {
    // Safari records mp4, the others webm
    const type = ["audio/webm;codecs=opus", "audio/mp4"].find((t) => MediaRecorder.isTypeSupported(t));
    recorder = new MediaRecorder(stream, { mimeType: type, audioBitsPerSecond: 128000 });
    const parts = [];
    const started = Date.now();
    const tick = () => {
      const seconds = Math.floor((Date.now() - started) / 1000);
      label.textContent = `Зупинити (${seconds} с)`;
      if (seconds >= RECORD_SECONDS && recorder) recorder.stop();
    };
    const timer = setInterval(tick, 250);
    recorder.addEventListener("dataavailable", (event) => parts.push(event.data));
    recorder.addEventListener("stop", () => {
      clearInterval(timer);
      stream.getTracks().forEach((track) => track.stop()); // the browser's red light goes out
      const kind = recorder.mimeType.split(";")[0];
      recorder = null;
      button.classList.remove("recording");
      label.textContent = "Записати ще раз";
      if (Date.now() - started < 1000 * Number(form.dataset.minSeconds)) {
        say("Запис закороткий.");
        return;
      }
      const time = new Date().toLocaleString("uk-UA", { dateStyle: "short", timeStyle: "short" });
      const name = `Запис ${time.replace(/[:/\\]/g, ".")}.${kind === "audio/mp4" ? "m4a" : "webm"}`;
      put(new File(parts, name, { type: kind }));
    });
    recorder.start();
    button.classList.add("recording");
    tick();
  }
})();
