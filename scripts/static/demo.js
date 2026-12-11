"use strict";

const boot = JSON.parse(document.getElementById("boot").textContent);
const byId = id => document.getElementById(id);
const all = selector => [...document.querySelectorAll(selector)];
const replayPanel = byId("calibrated-replay");
const chartFont = {family: "DM Sans, Arial, sans-serif", size: 11};
const plotConfig = {responsive: true, displayModeBar: false, scrollZoom: false};
const traceColors = ["#f6f9ff", "#ffba83", "#b7a9ff", "#62e1be"];
const comparisonLabels = {
  replay: ["Population model", "Replay fit"],
  rotated: ["0.25 α grid", "Trial-rotation α"],
  equal: ["Directional ridge", "Equal blend"],
  update_finger: ["Directional ridge", "0.25 α grid"],
  anatomical: ["Signed fit", "Directional fit"]
};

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
const routeAliases = new Map([
  ["#pipeline/wearable", "#pipeline/design"],
  ["#replay", "#results/replay"],
  ["#calibration", "#results/replay/measurements"],
  ["#calibration/replay", "#results/replay/scores"],
  ["#results/calibration", "#results/replay/scores"],
  ["#results/hybrid-calibration", "#results/replay/studies"]
]);

function route(scroll = true) {
  const destination = routeAliases.get(location.hash) || (!location.hash && calibratedReplay.needsFit() && "#results/replay/measurements");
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
  const denseOpen = activeView === "results" && key === "dense-calibration";
  byId("dense-calibration").hidden = !denseOpen;
  if (denseOpen) denseReplay.open(); else denseReplay.pause();
  if (!replayOpen) calibratedReplay.pause();
  if (activeView !== "results" || replayOpen || denseOpen) benchmarkReplay.pause();
  replayPanel.hidden = !replayOpen;
  byId("benchmark-results").hidden = replayOpen || denseOpen;
  all("#view-results .results-nav a").forEach(link => {
    if (byId(link.getAttribute("aria-controls")).hidden) link.removeAttribute("aria-current");
    else link.setAttribute("aria-current", "location");
  });
  if (replayOpen) calibratedReplay.draw();
  if (activeView === "results" && !replayOpen && !denseOpen) drawBenchmark();
  if (activeView === "evidence") {
    const study = ["dense-calibration", "replay"].includes(key) ? key : "benchmark";
    all("[data-study]").forEach(link => {
      if (link.dataset.study === study) link.setAttribute("aria-current", "location");
      else link.removeAttribute("aria-current");
    });
    all("[data-evidence]").forEach(el => { el.hidden = el.dataset.evidence !== study; });
    byId("evidence-controls").hidden = study === "benchmark";
    drawCohort();
  }
  const title = activeView === "evidence" ? document.querySelector("[data-study][aria-current]").firstChild.textContent.trim() + " · Evidence" :
    denseOpen ? "Hybrid calibration · Results" :
    replayOpen ? "Calibrated replay · Results" : byId("view-" + activeView).querySelector("h1").textContent;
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
    const value = boot.paperTrace[button.dataset.benchmarkSeries][finger][frame];
    button.querySelector("strong").textContent = button.getAttribute("aria-pressed") === "true" ? signed(value) : "—";
  });
});
function drawBenchmark() {
  const index = Number(benchmarkFinger.value);
  const name = titleCase(boot.fingers[index]);
  const trace = boot.paperTrace;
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
  byId("benchmark-errors").textContent = name + " trial RMSE (% MVC) · Directional ridge " + trace.rmse.directional[index].toFixed(2) +
    " · Transformer " + trace.rmse.transformer[index].toFixed(2) + " · 50/50 blend " + trace.rmse.hybrid[index].toFixed(2);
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

const blendFinger = byId("blend-finger");
const blendFrame = byId("blend-frame");
function showBlendPrediction() {
  const trace = boot.paperTrace;
  const f = Number(blendFinger.value);
  const t = Number(blendFrame.value);
  const time = trace.time[t].toFixed(2) + " s";
  byId("blend-time").textContent = time;
  blendFrame.setAttribute("aria-valuetext", time);
  for (const name of ["flexion", "extension", "directional", "hybrid", "measured"]) {
    byId("blend-" + name).textContent = signed(trace[name][f][t], 2);
  }
  byId("blend-half-ridge").textContent = signed(trace.directional[f][t] / 2, 2);
  byId("blend-half-transformer").textContent = signed(trace.transformer[f][t] / 2, 2);
}
blendFinger.onchange = showBlendPrediction;
blendFrame.oninput = showBlendPrediction;
showBlendPrediction();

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
  const study = document.querySelector("[data-study][aria-current]").dataset.study;
  const seconds = byId("evidence-seconds").value;
  let row = boot.benchmarkEffect;
  let title = "Effect of pretraining", before = "Personal training", after = "Pretraining + fine-tuning";
  if (study === "dense-calibration") {
    const method = byId("evidence-method");
    row = boot.denseEffects[byId("evidence-case").value][seconds][method.value];
    title = "Effect of calibration";
    before = "Before calibration";
    after = method.selectedOptions[0].textContent;
  } else if (study === "replay") {
    const method = byId("cohort-method").value;
    const day = boot.cohort.find(record => record.session === byId("evidence-day").value);
    row = day.comparisons[method + "_" + seconds];
    title = method === "replay" ? "Effect of calibration" : "Method comparison";
    [before, after] = comparisonLabels[method];
  }
  const digits = study === "benchmark" ? 4 : 2;
  byId("cohort-title").textContent = title;
  byId("cohort-count").textContent = row.improved;
  byId("score-before").textContent = byId("cohort-before-label").textContent = before;
  byId("score-after").textContent = byId("cohort-after-label").textContent = after;
  byId("cohort-before").textContent = row.before.toFixed(digits) + "% MVC";
  byId("cohort-after").textContent = row.after.toFixed(digits) + "% MVC";
  byId("cohort-change").textContent = signed(row.reduction, digits) + " points";
  byId("cohort-interval").textContent = row.interval.map(v => signed(v, digits)).join(" to ");
  const change = row.wearers;
  const ids = change.map((_, i) => String(i + 1).padStart(2, "0"));
  const low = Math.min(...change), high = Math.max(...change);
  const lowest = ids[change.indexOf(low)], highest = ids[change.indexOf(high)];
  byId("cohort-range").textContent = low < 0 ?
    `Error rose by ${(-low).toFixed(2)} points for wearer ${lowest} and fell by ${high.toFixed(2)} for wearer ${highest}.` :
    `Reductions ranged from ${low.toFixed(2)} (wearer ${lowest}) to ${high.toFixed(2)} MVC points (wearer ${highest}).`;
  Plotly.react(byId("cohort-plot"), [{
    type: "bar", x: ids, y: change, customdata: row.scores,
    marker: {color: change.map(v => v >= 0 ? "#147b6c" : "#bc6846")},
    hovertemplate: "Wearer %{x}<br>RMSE %{customdata[0]:.2f} → %{customdata[1]:.2f}% MVC<br>Reduction %{y:+.3f} points<extra></extra>"
  }], {
    width: byId("cohort-plot").clientWidth, height: byId("cohort-plot").clientHeight,
    margin: {l: 34, r: 8, t: 8, b: 30}, font: {...chartFont, color: "#50657b"}, bargap: 0.28, dragmode: false,
    xaxis: {type: "category", tickmode: "array", tickvals: ids.filter((_, i) => i % 2 === 1), fixedrange: true},
    yaxis: {gridcolor: "#e3eaf1", zerolinecolor: "#7990a2", fixedrange: true}
  }, plotConfig);
  byId("wearer-values").replaceChildren(...row.scores.map(([a, b], i) => {
    const tr = document.createElement("tr");
    const th = document.createElement("th");
    th.scope = "row";
    th.textContent = ids[i];
    tr.append(th);
    for (const value of [a.toFixed(3), b.toFixed(3), signed(change[i], 3)]) tr.insertCell().textContent = value;
    return tr;
  }));
}
byId("evidence-controls").onchange = drawCohort;
byId("dense-evidence-link").onclick = () => {
  for (const key of ["case", "seconds", "method"]) byId("evidence-" + key).value = byId("dense-" + key).value;
};
document.querySelector('#calibration-studies a[href="#evidence/replay"]').onclick = () => {
  byId("cohort-method").value = "replay";
  byId("evidence-seconds").value = "25";
};

const denseReplay = denseCalibrationReplay();
route(false);
