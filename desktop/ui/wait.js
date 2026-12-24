// The window puts a failure into the address after "#". No command goes from this page to the app.
function show() {
  const failure = decodeURIComponent(location.hash.slice(1));
  document.getElementById("title").textContent = failure ? "Apex did not start" : "Starting Apex";
  document.getElementById("text").textContent = failure || "Wait a moment.";
}
addEventListener("hashchange", show);
show();
