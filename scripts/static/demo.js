"use strict";

const boot = JSON.parse(document.getElementById("boot").textContent);
const byId = id => document.getElementById(id);
const all = selector => [...document.querySelectorAll(selector)];
const replayPanel = byId("calibrated-replay");
const chartFont = {family: "DM Sans, Arial, sans-serif", size: 11};
const plotConfig = {responsive: true, displayModeBar: false, scrollZoom: false};
const traceColors = ["#f6f9ff", "#ffba83", "#b7a9ff", "#62e1be"];
const comparisonLabels = {
  rotated_25: ["0.25 α grid", "Trial-rotation fit"],
  rotated_5: ["0.25 α grid", "Trial-rotation fit"],
  replay_25: ["Population model", "25-second replay fit"],
  replay_5: ["Population model", "5-second replay fit"],
  equal: ["Original ridge", "Equal blend"],
  update_finger: ["Original ridge", "0.25 α grid"],
  anatomical: ["Signed fit", "Original directional fit"]
};

let day = "2";

function titleCase(name) { return name[0].toUpperCase() + name.slice(1); }
function signed(value, digits = 1) {
  const rounded = Number(value.toFixed(digits));
  return (rounded < 0 ? "−" : rounded > 0 ? "+" : "") + Math.abs(rounded).toFixed(digits);
}
function nearestFrame(times, time) {
  return Math.max(0, Math.min(times.length - 1, Math.round((time - times[0]) / (times[1] - times[0]))));
}

const viewNames = all("[data-view]").map(panel => panel.dataset.view);
const stageNames = all("[data-stage]").map(panel => panel.dataset.stage);
const replayRoutes = new Map([
  ["#replay", "#results/replay"],
  ["#calibration", "#results/replay/measurements"],
  ["#calibration/replay", "#results/replay/scores"],
  ["#results/calibration", "#results/replay/scores"],
  ["#results/hybrid-calibration", "#results/replay/studies"]
]);

function route(scroll = true) {
  const destination = replayRoutes.get(location.hash) || (!location.hash && calibratedReplay.needsFit() && "#results/replay/measurements");
  if (destination) history.replaceState(history.state, "", destination);
  const [page, key, section] = location.hash.slice(1).split("/");
  if (page === "main") { byId("main").focus(); return; }
  const focused = document.activeElement;
  const activeView = viewNames.includes(page) ? page : "overview";
  const stage = stageNames.includes(key) ? key : "acquire";
  all("[data-view]").forEach(section => { section.hidden = section.dataset.view !== activeView; });
  all("[data-nav]").forEach(link => {
    if (link.dataset.nav === activeView) link.setAttribute("aria-current", "page");
    else link.removeAttribute("aria-current");
  });
  all("[data-stage]").forEach(panel => { panel.hidden = panel.dataset.stage !== stage; });
  all("[data-stage-link]").forEach(link => {
    if (link.dataset.stageLink === stage) link.setAttribute("aria-current", "step");
    else link.removeAttribute("aria-current");
  });
  const replayOpen = activeView === "results" && key === "replay";
  if (!replayOpen) calibratedReplay.pause();
  if (activeView !== "results" || replayOpen) benchmarkReplay.pause();
  replayPanel.hidden = !replayOpen;
  byId("benchmark-results").hidden = replayOpen;
  all(".results-nav a").forEach(link => {
    if (byId(link.getAttribute("aria-controls")).hidden) link.removeAttribute("aria-current");
    else link.setAttribute("aria-current", "location");
  });
  if (replayOpen) calibratedReplay.draw();
  if (activeView === "results" && !replayOpen) drawBenchmark();
  if (activeView === "evidence") drawCohort();
  const title = replayOpen ? "Calibrated replay · Results" : byId("view-" + activeView).querySelector("h1").textContent;
  document.title = title + " · EMGForce";
  let target;
  if (replayOpen) {
    if (section === "studies") target = byId("calibration-studies");
    else if (section === "measurements" || calibratedReplay.needsFit()) target = calibratedReplay.openEditor();
    else if (section === "scores") target = byId("calibration-results");
  }
  if (activeView === "results" && key === "recording") target = byId("benchmark-recording");
  if (scroll && focused?.closest("[hidden]")) (target || byId("main")).focus({preventScroll: true});
  if (target) target.scrollIntoView();
  else if (scroll) window.scrollTo(0, 0);
}
document.querySelector(".skip").onclick = event => {
  event.preventDefault();
  byId("main").focus();
};
window.addEventListener("hashchange", () => route());

const benchmarkMargin = {l: 53, r: 10, t: 8, b: 25};
const benchmarkPlot = byId("benchmark-plot");
const benchmarkFinger = byId("benchmark-finger");
const benchmarkButtons = all("[data-benchmark-series]");
const benchmarkReplay = createReplay(benchmarkPlot.closest(".monitor"), benchmarkMargin, () => boot.paperTrace.time, frame => {
  const finger = Number(benchmarkFinger.value);
  benchmarkButtons.forEach(button => {
    const value = boot.resultChart[button.dataset.benchmarkSeries][finger][frame];
    button.querySelector("strong").textContent = button.getAttribute("aria-pressed") === "true" ? signed(value) : "—";
  });
});
function drawBenchmark() {
  const index = Number(benchmarkFinger.value);
  const name = titleCase(boot.fingers[index]);
  const trace = boot.resultChart;
  const series = benchmarkButtons.map((button, i) => ({
    x: boot.paperTrace.time, y: trace[button.dataset.benchmarkSeries][index], name: button.querySelector("span").textContent.trim(),
    type: "scatter", mode: "lines", visible: button.getAttribute("aria-pressed") === "true",
    line: {color: traceColors[i], width: i === 0 || i === 3 ? 2.1 : 1.7, dash: ["solid", "dash", "dot", "solid"][i]},
    hovertemplate: "%{y:.1f}% MVC<extra>%{fullData.name}</extra>"
  }));
  const axis = {fixedrange: true, gridcolor: "#344963", zerolinecolor: "#8495a8", nticks: 6};
  Plotly.react(benchmarkPlot, series, {
    width: benchmarkPlot.clientWidth, height: benchmarkPlot.clientHeight, margin: benchmarkMargin,
    font: {...chartFont, color: "#d8e5ef"}, paper_bgcolor: "#172e4d", plot_bgcolor: "#172e4d",
    xaxis: {...axis, ticksuffix: " s", range: [boot.paperTrace.time[0], boot.paperTrace.time.at(-1)]},
    yaxis: {...axis, title: {text: "Force (% MVC)", standoff: 4}}, showlegend: false, hovermode: "x unified", dragmode: false,
    hoverlabel: {bgcolor: "#213e60", bordercolor: "#64809a", font: {color: "#fff"}}
  }, plotConfig);
  const visibleNames = series.filter(s => s.visible).map(s => s.name);
  benchmarkPlot.setAttribute("aria-label", name + " force (%MVC). " +
    (visibleNames.length ? "Showing " + visibleNames.join(", ") + "." : "All traces hidden."));
  byId("benchmark-errors").textContent = name + " trial RMSE (% MVC) · FIR " + trace.rmse.fir[index].toFixed(2) +
    " · Transformer " + trace.rmse.transformer[index].toFixed(2) + " · Hybrid " + trace.rmse.hybrid[index].toFixed(2);
  benchmarkReplay.show();
}
benchmarkFinger.onchange = drawBenchmark;
benchmarkButtons.forEach(button => {
  button.onclick = () => {
    button.setAttribute("aria-pressed", String(button.getAttribute("aria-pressed") !== "true"));
    drawBenchmark();
  };
});

// Keep the same time and force scale for all five output traces.
const outputCurves = boot.paperTrace.hybrid;
const forceExtent = Math.max(...outputCurves.map(curve => Math.max(...curve.map(Math.abs))));
all("[data-output-trace]").forEach(svg => {
  const values = outputCurves[Number(svg.dataset.outputTrace)];
  svg.setAttribute("viewBox", [0, -forceExtent, values.length - 1, 2 * forceExtent].join(" "));
  svg.querySelector("line").setAttribute("x2", values.length - 1);
  svg.querySelector("polyline").setAttribute("points", values.map((v, i) => i + "," + -v).join(" "));
});

const gateFinger = byId("gate-finger");
const gateFrame = byId("gate-frame");
const gatePosition = byId("gate-position");
function showGatePrediction() {
  const trace = boot.paperTrace;
  const f = Number(gateFinger.value);
  const t = Number(gateFrame.value);
  const share = trace.fir_share[f][t];
  const time = trace.time[t].toFixed(2) + " s";
  byId("gate-time").textContent = time;
  gateFrame.setAttribute("aria-valuetext", time);
  for (const name of ["fir", "transformer", "hybrid", "measured"]) {
    byId("gate-" + name).textContent = signed(trace[name][f][t], 2);
  }
  const percent = Math.round(share * 100);
  byId("gate-fraction").style.width = (100 * share) + "%";
  byId("gate-fir-percent").textContent = percent + "% FIR";
  byId("gate-transformer-percent").textContent = (100 - percent) + "% Transformer";
  const limit = Number(gatePosition.dataset.limit);
  const position = force => 100 * Math.min(Math.abs(force), limit) / limit;
  const x = position(trace.transformer[f][t]) + "%";
  const y = (100 - position(trace.fir[f][t])) + "%";
  gatePosition.setAttribute("cx", x);
  gatePosition.setAttribute("cy", y);
  const horizontal = byId("gate-horizontal");
  horizontal.setAttribute("x2", x);
  horizontal.setAttribute("y1", y);
  horizontal.setAttribute("y2", y);
  const vertical = byId("gate-vertical");
  vertical.setAttribute("x1", x);
  vertical.setAttribute("x2", x);
  vertical.setAttribute("y2", y);
}
function showGateTable() {
  const table = boot.paperTrace.gate_tables[Number(gateFinger.value)];
  all(".knot-share").forEach(label => {
    label.textContent = Math.round(100 * table[label.dataset.row][label.dataset.col]) + "%";
  });
  showGatePrediction();
}
gateFinger.onchange = showGateTable;
gateFrame.oninput = showGatePrediction;
showGateTable();

function createReplay(monitor, margin, getTimes, onFrame, initialFrame = 0) {
  const play = monitor.querySelector(".transport button");
  const seek = monitor.querySelector(".transport input");
  const time = monitor.querySelector(".transport output");
  const end = monitor.querySelector(".transport > span");
  const charts = [...monitor.querySelectorAll(".replay-chart")];
  const cursors = charts.map(chart => {
    const track = chart.querySelector(".cursor-track");
    track.style.inset = [margin.t, margin.r, margin.b, margin.l].map(v => v + "px").join(" ");
    return track.firstElementChild;
  });
  let frame = initialFrame;
  let animation = null;

  function show(index = frame) {
    const times = getTimes();
    const last = times.length - 1;
    frame = Math.min(index, last);
    seek.max = last;
    seek.value = frame;
    time.value = times[frame].toFixed(2) + " s";
    seek.setAttribute("aria-valuetext", time.value);
    end.textContent = times[last].toFixed(2) + " s";
    for (const cursor of cursors) cursor.style.left = (100 * frame / last) + "%";
    onFrame(frame);
  }
  function setPlaying(playing) {
    const label = playing ? "Pause" : "Play";
    play.classList.toggle("playing", playing);
    play.lastElementChild.textContent = label;
    play.setAttribute("aria-label", label + " replay");
  }
  function pause() {
    if (animation === null) return;
    cancelAnimationFrame(animation);
    animation = null;
    setPlaying(false);
  }
  play.onclick = () => {
    if (animation !== null) { pause(); return; }
    const times = getTimes();
    if (frame === times.length - 1) show(0);
    const first = times[frame];
    const started = performance.now();
    setPlaying(true);
    function tick(now) {
      const next = nearestFrame(times, first + (now - started) / 1000);
      if (next !== frame) show(next);
      if (frame === times.length - 1) pause();
      else animation = requestAnimationFrame(tick);
    }
    animation = requestAnimationFrame(tick);
  };
  seek.oninput = () => { pause(); show(seek.valueAsNumber); };
  charts.forEach(chart => chart.addEventListener("click", event => {
    const rect = chart.querySelector(".cursor-track").getBoundingClientRect();
    const progress = (event.clientX - rect.left) / rect.width;
    if (progress < 0 || progress > 1 || event.clientY < rect.top || event.clientY > rect.bottom) return;
    pause();
    show(Math.round(progress * (getTimes().length - 1)));
  }));
  document.addEventListener("visibilitychange", () => { if (document.hidden) pause(); });
  return {show, pause, get frame() { return frame; }};
}

const chartResize = new ResizeObserver(entries => {
  for (const {target} of entries) {
    if (target.clientWidth && target.data) Plotly.relayout(target, {width: target.clientWidth, height: target.clientHeight});
  }
});
chartResize.observe(benchmarkPlot);
chartResize.observe(byId("cohort-plot"));
const calibratedReplay = setupCalibratedReplay();

function drawCohort() {
  const method = byId("cohort-method").value;
  const [before, after] = comparisonLabels[method];
  const row = boot.cohort.find(record => record.session === day).comparisons[method];
  all("[data-day]").forEach(b => b.setAttribute("aria-pressed", String(b.dataset.day === day)));
  byId("cohort-count").textContent = row.improved;
  byId("cohort-method-name").textContent = "the " + after.toLowerCase();
  byId("cohort-before-label").textContent = before + " RMSE";
  byId("cohort-after-label").textContent = after + " RMSE";
  byId("cohort-before").textContent = row.before.toFixed(2) + "% MVC";
  byId("cohort-after").textContent = row.after.toFixed(2) + "% MVC";
  byId("cohort-change").textContent = row.reduction.toFixed(2) + " points";
  byId("cohort-interval").textContent = "The paired 95% bootstrap interval spans " +
    signed(row.interval[0], 2) + " to " + signed(row.interval[1], 2) + " points.";
  byId("cohort-plot-caption").textContent = before + " minus " + after.toLowerCase() + " RMSE, in MVC points. Positive values favor the " + after.toLowerCase() + ".";
  const ids = row.wearers.map((_, i) => String(i + 1).padStart(2, "0"));
  const change = row.wearers;
  Plotly.react(byId("cohort-plot"), [{
    type: "bar", x: ids, y: change,
    marker: {color: change.map(v => v >= 0 ? "#147b6c" : "#bc6846")},
    hovertemplate: "Participant %{x}<br>%{y:+.2f} points<extra></extra>"
  }], {
    width: byId("cohort-plot").clientWidth, height: byId("cohort-plot").clientHeight,
    margin: {l: 32, r: 6, t: 8, b: 38}, font: {...chartFont, color: "#50657b"}, bargap: 0.28, dragmode: false,
    xaxis: {type: "category", title: {text: "Participant", font: {size: 11}, standoff: 4}, tickmode: "array", tickvals: ids.filter((_, i) => i % 2 === 0 || i === 19), fixedrange: true},
    yaxis: {gridcolor: "#e3eaf1", zerolinecolor: "#7990a2", fixedrange: true}
  }, plotConfig);
  byId("wearer-values").replaceChildren(...change.map((value, i) => {
    const span = document.createElement("span");
    span.textContent = "P" + ids[i] + "  " + signed(value, 2); return span;
  }));
}
all("[data-day]").forEach(button => { button.onclick = () => { day = button.dataset.day; drawCohort(); }; });
byId("cohort-method").onchange = drawCohort;

route(false);
