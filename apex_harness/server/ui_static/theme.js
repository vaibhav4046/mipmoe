/* Runs before the first paint, so that a page never flashes in the wrong theme. */
"use strict";
(() => {
  const root = document.documentElement;
  const read = (key) => { try { return localStorage.getItem(key); } catch (_) { return null; } };
  const theme = read("apex.theme");
  const size = read("apex.size");
  if (theme && theme !== "system") root.dataset.theme = theme;
  if (size) root.dataset.size = size;
  if (read("apex.look") === "solid") root.dataset.look = "solid";
  if (read("apex.side") === "closed" && window.innerWidth > 820) root.classList.add("side-was-closed");
})();
