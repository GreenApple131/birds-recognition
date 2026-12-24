// The server explains errors in HTML; by default htmx shows only successful answers.
"use strict";
document.addEventListener("htmx:beforeSwap", (event) => {
  if (event.detail.xhr.status >= 400) event.detail.shouldSwap = true;
});
