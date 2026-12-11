"use strict";

const boot = JSON.parse(document.getElementById("boot").textContent);
const byId = id => document.getElementById(id);
const all = selector => [...document.querySelectorAll(selector)];
const form = byId("cal-form");
const csv = byId("readings");
const plot = byId("force-plot");
const rawCanvas = byId("raw-plot");
const replayPanel = byId("calibrated-replay");
const chartFont = {family: "DM Sans, Arial, sans-serif", size: 11};
const plotConfig = {responsive: true, displayModeBar: false, scrollZoom: false};
const traceNames = ["Measured", "Before calibration", "Signed fit", "After calibration"];
const traceColors = ["#f6f9ff", "#ffba83", "#b7a9ff", "#62e1be"];
const shown = [true, true, false, true];
const comparisonLabels = {
  rotated_25: ["0.25 α grid", "Trial-rotation fit"],
  rotated_5: ["0.25 α grid", "Trial-rotation fit"],
  replay_25: ["Population model", "25-second replay fit"],
  replay_5: ["Population model", "5-second replay fit"],
  equal: ["Original ridge", "Equal blend"],
  update_finger: ["Original ridge", "0.25 α grid"],
  anatomical: ["Signed fit", "Original directional fit"]
};

let replayDay = String(boot.replayDay);
const recordings = boot.recordings;
let profile = recordings[replayDay].result;
let appliedCsv = profile ? csv.value : "";
let forces = profile?.forces;
let finger = 0;
let metric = "rmse";
let rawSignal;
let rawFailed = false;
let gains = [1, 1];
let draftRows = [];
let csvEdited = false;
let day = "2";
let gainTimer;
let gainRequest;
let gainVersion = 0;

function titleCase(name) { return name[0].toUpperCase() + name.slice(1); }
function isAdjusted() { return gains.some(gain => gain !== 1); }
function signed(value, digits = 1) {
  const rounded = Number(value.toFixed(digits));
  return (rounded < 0 ? "−" : rounded > 0 ? "+" : "") + Math.abs(rounded).toFixed(digits);
}
function mean(metricName, column) {
  const rows = profile.metrics[metricName];
  return rows.reduce((sum, row) => sum + row[column], 0) / rows.length;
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

function showMeasurements(open) {
  byId("measurement-editor").hidden = !open;
  byId("toggle-measurements").setAttribute("aria-expanded", String(open));
}
byId("toggle-measurements").onclick = () => showMeasurements(byId("measurement-editor").hidden);
form.addEventListener("invalid", () => showMeasurements(true), true);

function route(scroll = true) {
  const destination = replayRoutes.get(location.hash) || (!profile && !location.hash && "#results/replay/measurements");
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
  byId("replay-session").hidden = !replayOpen;
  byId("benchmark-results").hidden = replayOpen;
  all(".results-nav a").forEach(link => {
    if (byId(link.getAttribute("aria-controls")).hidden) link.removeAttribute("aria-current");
    else link.setAttribute("aria-current", "location");
  });
  if (replayOpen && profile) { drawForce(); calibratedReplay.show(); }
  if (activeView === "results" && !replayOpen) drawBenchmark();
  if (activeView === "evidence") drawCohort();
  const title = replayOpen ? "Calibrated replay · Results" : byId("view-" + activeView).querySelector("h1").textContent;
  document.title = title + " · EMGForce";
  let target;
  if (replayOpen) {
    if (section === "studies") target = byId("calibration-studies");
    else if (section === "measurements" || !profile) { showMeasurements(true); target = form; }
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

const plotMargin = {l: 37, r: 8, t: 9, b: 24};
const benchmarkMargin = {l: 53, r: 10, t: 8, b: 25};
const benchmarkPlot = byId("benchmark-plot");
const benchmarkFinger = byId("benchmark-finger");
const benchmarkButtons = all("[data-benchmark-series]");
const benchmarkReplay = createReplay(benchmarkPlot, benchmarkMargin, () => boot.paperTrace.time, frame => {
  const finger = Number(benchmarkFinger.value);
  benchmarkButtons.forEach(button => {
    const value = boot.resultChart[button.dataset.benchmarkSeries][finger][frame];
    button.querySelector("strong").textContent = button.getAttribute("aria-pressed") === "true" ? signed(value) : "—";
  });
});
const calibratedReplay = createReplay(plot, plotMargin, () => profile.time, updateCalibratedValues,
  profile ? nearestFrame(profile.time, 15) : 0);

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

function drawForce() {
  const darkAxis = {fixedrange: true, gridcolor: "#344963", zerolinecolor: "#8495a8", tickfont: {color: "#c4d1df"}};
  const series = forces.map((values, i) => ({
    x: profile.time, y: values?.[finger] || [], name: traceNames[i], type: "scatter", mode: "lines",
    visible: shown[i] && Boolean(values),
    line: {color: traceColors[i], width: i === 1 || i === 2 ? 1.6 : 2.1, dash: ["solid", "dash", "dot", "solid"][i]},
    hovertemplate: "%{y:.1f}% MVC<extra>%{fullData.name}</extra>"
  }));
  Plotly.react(plot, series, {
    margin: plotMargin, width: plot.clientWidth, height: plot.clientHeight, paper_bgcolor: "#172e4d", plot_bgcolor: "#172e4d",
    font: {...chartFont, color: "#f6f9ff"}, showlegend: false, hovermode: "x unified", dragmode: false,
    hoverlabel: {bgcolor: "#213e60", bordercolor: "#64809a", font: {color: "#fff"}},
    xaxis: {...darkAxis, range: [profile.time[0], profile.time.at(-1)], ticksuffix: " s", nticks: 8, zeroline: false},
    yaxis: {...darkAxis, nticks: 5}
  }, plotConfig);
  const name = titleCase(boot.fingers[finger]);
  byId("trace-title").textContent = name + " force";
  plot.setAttribute("aria-label", name + " force over trial 5 in percent MVC. " + (isAdjusted() ? "EMG gains adjusted." : "Measured force and model predictions."));
  all("[data-series]").forEach(button => {
    const i = Number(button.dataset.series);
    button.disabled = i === 0 && isAdjusted();
    button.setAttribute("aria-pressed", String(shown[i] && !button.disabled));
  });
}
all("[data-series]").forEach(button => {
  button.onclick = () => {
    const i = Number(button.dataset.series);
    shown[i] = !shown[i];
    drawForce();
  };
});
all("[data-finger]").forEach(button => {
  button.onclick = () => {
    finger = Number(button.dataset.finger);
    all("[data-finger]").forEach(item => item.setAttribute("aria-pressed", String(item === button)));
    drawForce();
    renderMetrics();
  };
});

function drawRaw() {
  if (replayPanel.hidden || !profile || !byId("emg-input").open) return;
  const rect = rawCanvas.getBoundingClientRect();
  if (!rect.width) return;
  const ratio = window.devicePixelRatio || 1;
  const width = Math.round(rect.width * ratio), height = Math.round(rect.height * ratio);
  if (rawCanvas.width !== width || rawCanvas.height !== height) { rawCanvas.width = width; rawCanvas.height = height; }
  const ctx = rawCanvas.getContext("2d");
  ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
  ctx.clearRect(0, 0, rect.width, rect.height);
  ctx.font = '10px "DM Sans", Arial, sans-serif';
  ctx.fillStyle = "#50657b";
  if (!rawSignal) {
    ctx.fillText(rawFailed ? "Could not load recorded EMG. Reload this page to retry." : "Loading recorded EMG…", 0, 24);
    return;
  }
  const ch = Number(byId("electrode").value);
  const end = Math.round(profile.time[calibratedReplay.frame] * boot.hz);
  const start = end - boot.historySamples;
  const channelCount = boot.electrodes.length;
  const gain = boot.electrodes[ch].startsWith("F") ? gains[0] : gains[1];
  let peak = 0;
  for (let i = start; i < end; i++) peak = Math.max(peak, Math.abs(rawSignal[i * channelCount + ch]));
  const limit = Math.max(0.1, Math.ceil(peak * gain * 10) / 10);
  const left = 50, mid = rect.height / 2, amp = mid - 8;
  ctx.strokeStyle = "#dae4ec"; ctx.lineWidth = 1;
  for (const sign of [1, 0, -1]) {
    const y = mid - sign * amp;
    ctx.beginPath(); ctx.moveTo(left, y); ctx.lineTo(rect.width, y); ctx.stroke();
    ctx.fillText((sign * limit).toFixed(1) + " V", 0, y + 3);
  }
  ctx.beginPath(); ctx.strokeStyle = "#366ba6"; ctx.lineWidth = 1.1;
  for (let i = start; i < end; i++) {
    const x = left + (rect.width - left) * (i - start) / (boot.historySamples - 1);
    const y = mid - amp * rawSignal[i * channelCount + ch] * gain / limit;
    if (i === start) ctx.moveTo(x, y); else ctx.lineTo(x, y);
  }
  ctx.stroke();
}
byId("electrode").onchange = drawRaw;
byId("emg-input").ontoggle = drawRaw;
async function loadRaw(day) {
  const recording = recordings[day];
  rawSignal = recording.raw;
  rawFailed = false;
  if (rawSignal) return;
  try {
    const response = await fetch(day === "1" ? "recording/emg.f32" : "recording/day2/emg.f32");
    if (!response.ok) throw new Error();
    recording.raw = new Float32Array(await response.arrayBuffer());
    if (day !== replayDay) return;
    rawSignal = recording.raw;
  } catch {
    if (day !== replayDay) return;
    rawFailed = true;
  }
  drawRaw();
}
loadRaw(replayDay);
const chartResize = new ResizeObserver(entries => {
  for (const {target} of entries) {
    if (!target.clientWidth || !target.data) continue;
    Plotly.relayout(target, {width: target.clientWidth, height: target.clientHeight});
    if (target === plot) drawRaw();
  }
});
chartResize.observe(plot);
chartResize.observe(benchmarkPlot);
chartResize.observe(byId("cohort-plot"));

function updateCalibratedValues(frame) {
  all("[data-finger]").forEach((button, i) => {
    button.querySelector(".measured-value").textContent = forces[0] ? signed(forces[0][i][frame]) : "—";
    button.querySelector(".before-value").textContent = signed(forces[1][i][frame]);
    button.querySelector(".fit-value").textContent = signed(forces[3][i][frame]);
  });
  drawRaw();
}
function createReplay(graph, margin, getTimes, onFrame, initialFrame = 0) {
  const monitor = graph.closest(".monitor");
  const play = monitor.querySelector(".transport button");
  const seek = monitor.querySelector(".transport input");
  const time = monitor.querySelector(".transport output");
  const end = monitor.querySelector(".transport > span");
  const track = monitor.querySelector(".cursor-track");
  const cursor = track.firstElementChild;
  track.style.inset = [margin.t, margin.r, margin.b, margin.l].map(v => v + "px").join(" ");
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
    cursor.style.left = (100 * frame / last) + "%";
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
  graph.addEventListener("click", event => {
    const rect = track.getBoundingClientRect();
    const progress = (event.clientX - rect.left) / rect.width;
    if (progress < 0 || progress > 1 || event.clientY < rect.top || event.clientY > rect.bottom) return;
    pause();
    show(Math.round(progress * (getTimes().length - 1)));
  });
  document.addEventListener("visibilitychange", () => { if (document.hidden) pause(); });
  return {show, pause, get frame() { return frame; }};
}

function renderMetrics() {
  byId("error-values").hidden = isAdjusted();
  byId("unscored").hidden = !isAdjusted();
  all("[data-metric]").forEach(b => {
    b.disabled = isAdjusted();
    b.setAttribute("aria-pressed", String(b.dataset.metric === metric));
  });
  const [before, , after] = profile.metrics[metric][finger];
  byId("error-title").textContent = titleCase(boot.fingers[finger]) + " error";
  byId("finger-before").textContent = before.toFixed(2);
  byId("finger-after").textContent = after.toFixed(2);
  byId("finger-after").dataset.change = before.toFixed(2) === after.toFixed(2) ? "equal" : after < before ? "lower" : "higher";
  all("#mean-errors td").forEach((cell, column) => { cell.textContent = mean(metric, column).toFixed(2); });
  byId("metric-definition").textContent = metric === "rmse"
    ? "Root mean squared error gives larger misses more weight. Lower values mean closer agreement with the force sensor."
    : "Mean absolute error measures the average size of a miss, counting flexion and extension errors by magnitude.";
  const body = byId("score-rows");
  body.replaceChildren();
  profile.metrics[metric].forEach((row, i) => {
    const tr = body.insertRow();
    const th = document.createElement("th");
    th.scope = "row"; th.textContent = titleCase(boot.fingers[i]); tr.append(th);
    row.forEach(value => { tr.insertCell().textContent = value.toFixed(2); });
  });
}
all("[data-metric]").forEach(button => { button.onclick = () => { metric = button.dataset.metric; renderMetrics(); }; });

function displayInput(values, predicted) {
  gains = values;
  forces = predicted ? [null, ...predicted] : profile.forces;
  byId("source-label").textContent = isAdjusted() ? "Adjusted EMG" : "Recorded EMG";
  plot.closest(".monitor").classList.toggle("adjusted", isAdjusted());
  renderMetrics();
  if (!replayPanel.hidden) { drawForce(); calibratedReplay.show(); }
}

let modelWorker;
async function requestModel(action, body, signal) {
  if (boot.pages) {
    modelWorker ??= new Worker("static/model-worker.js");
    const worker = modelWorker;
    const {port1, port2} = new MessageChannel();
    return new Promise((resolve, reject) => {
      function failed() {
        port1.close();
        if (modelWorker === worker) {
          worker.terminate();
          modelWorker = null;
        }
        reject(new Error("Could not start the calibration worker. Please retry."));
      }
      worker.addEventListener("error", failed, {once: true});
      port1.onmessage = ({data}) => {
        worker.removeEventListener("error", failed);
        port1.close();
        if (data.error) reject(new Error(data.error));
        else resolve(data);
      };
      worker.postMessage({action, fields: Object.fromEntries(body)}, [port2]);
    });
  }
  const response = await fetch("api/" + action, {method: "POST", body, signal});
  const data = await response.json();
  if (!response.ok) throw new Error(data.error);
  return data;
}

function cancelGainRequest() {
  clearTimeout(gainTimer);
  gainVersion++;
  gainRequest?.abort();
}
function changeGains() {
  cancelGainRequest();
  const version = gainVersion;
  const values = ["flexor", "extensor"].map(id => {
    const value = Number(byId(id).value);
    byId(id + "-val").value = value.toFixed(2) + "×";
    return value;
  });
  if (values.every(value => value === 1)) {
    byId("gain-status").textContent = "";
    displayInput(values);
    return;
  }
  byId("gain-status").textContent = "Updating predictions…";
  gainTimer = setTimeout(async () => {
    gainRequest = new AbortController();
    const body = new URLSearchParams({day: replayDay, readings: appliedCsv, seconds: profile.seconds, flexor: values[0], extensor: values[1]});
    try {
      const data = await requestModel("input", body, gainRequest.signal);
      if (version !== gainVersion) return;
      displayInput(values, data.predictions);
      byId("gain-status").textContent = "Showing predictions for the adjusted input.";
    } catch (error) {
      if (version !== gainVersion) return;
      ["flexor", "extensor"].forEach((id, i) => {
        byId(id).value = gains[i]; byId(id + "-val").value = gains[i].toFixed(2) + "×";
      });
      byId("gain-status").textContent = "Could not apply the gains. " + error.message;
    }
  }, 90);
}
["flexor", "extensor"].forEach(id => { byId(id).oninput = changeGains; });
byId("reset-input").onclick = () => {
  byId("flexor").value = 1; byId("extensor").value = 1; changeGains();
};

function renderProfile() {
  const before = mean("rmse", 0), after = mean("rmse", 2);
  const delta = Number((after - before).toFixed(2));
  byId("replay-seconds").textContent = profile.seconds;
  byId("fit-delta").textContent = "The " + profile.seconds + "-second fit " + (delta === 0
    ? "matches the population model to 0.01 MVC points."
    : (delta < 0 ? "lowers" : "raises") + " mean error by " + Math.abs(delta).toFixed(2) + " MVC points.");
  const scores = {0: before, ...profile.window_rmse};
  const max = Math.max(...Object.values(scores));
  all("[data-duration]").forEach(row => {
    const value = scores[row.dataset.duration];
    row.classList.toggle("applied", Number(row.dataset.duration) === profile.seconds);
    row.querySelector("output").textContent = value === null ? "No pairs" : value.toFixed(2);
    row.querySelector("b").style.width = (max > 0 ? 100 * value / max : 0) + "%";
  });
  byId("trial-replay").hidden = false;
  byId("fit-empty").hidden = true;
}
const sampleChoice = byId("sample-choice");
const measurementTime = byId("measurement-time");
const voltageInputs = all("[data-voltage]");
function describePair(row) {
  const end = Math.floor(row.sample / boot.windowSamples) * boot.windowSamples;
  const included = row.sample < Number(form.elements.seconds.value) * boot.hz;
  const rms = included && end === row.end && row.rms_mv;
  byId("paired-emg").hidden = !rms;
  if (rms) {
    byId("pair-flexor").textContent = rms[0].toFixed(1) + " mV";
    byId("pair-extensor").textContent = rms[1].toFixed(1) + " mV";
  }
  byId("aligned-window").textContent = !included ? "Outside the selected window. This reading is skipped."
    : end < boot.historySamples ? "Inside the 410 ms warm-up. This reading is skipped."
    : "Pairs with the EMG window ending at " + (end / boot.hz).toFixed(3) + " s (sample " + end + ").";
}
function showMeasurement() {
  const row = draftRows[Number(sampleChoice.value)];
  if (!row) return;
  measurementTime.setCustomValidity("");
  measurementTime.value = row.sample / boot.hz;
  voltageInputs.forEach((input, f) => { input.value = Number(row.volts[f].toPrecision(5)); });
  describePair(row);
}
function readingLabel(row) {
  return (row.sample / boot.hz).toFixed(2) + " s · sample " + row.sample;
}
function renderEditor(preferredSample) {
  byId("row-editor").disabled = csvEdited || !draftRows.length;
  if (csvEdited) { byId("paired-emg").hidden = true; return; }
  const old = preferredSample ?? draftRows[Number(sampleChoice.value || -1)]?.sample;
  sampleChoice.replaceChildren();
  const stop = Number(form.elements.seconds.value) * boot.hz;
  draftRows.forEach((row, index) => {
    if (row.sample < stop) sampleChoice.add(new Option(readingLabel(row), index));
  });
  if (!sampleChoice.length) {
    byId("row-editor").disabled = true;
    byId("paired-emg").hidden = true;
    byId("aligned-window").textContent = "The selected window contains no measurements.";
    return;
  }
  const previous = [...sampleChoice.options].find(option => draftRows[Number(option.value)].sample === old);
  const usable = [...sampleChoice.options].find(option => draftRows[Number(option.value)].end !== null);
  sampleChoice.value = (previous || usable || sampleChoice.options[0]).value;
  showMeasurement();
}
sampleChoice.onchange = showMeasurement;
form.querySelector(".window-picker").onchange = () => {
  if (form.reportValidity()) form.requestSubmit();
  else if (profile) form.elements.seconds.value = String(profile.seconds);
};
function writeReadings() {
  const header = ["emg_sample", ...boot.fingers.map(name => name + "_v")].join(",");
  const rows = [...draftRows].sort((a, b) => a.sample - b.sample);
  csv.value = [header, ...rows.map(row => [row.sample, ...row.volts].join(","))].join("\n") + "\n";
  byId("fit-status").textContent = "Reading edited. Refit to update trial 5 error.";
}
measurementTime.oninput = () => {
  measurementTime.setCustomValidity("");
  if (!measurementTime.validity.valid) return;
  const sample = Math.floor(measurementTime.valueAsNumber * boot.hz);
  const row = draftRows[Number(sampleChoice.value)];
  if (draftRows.some(other => other !== row && other.sample === sample)) {
    measurementTime.setCustomValidity("Another reading already uses this EMG sample.");
    measurementTime.reportValidity();
    return;
  }
  row.sample = sample;
  sampleChoice.selectedOptions[0].textContent = readingLabel(row);
  describePair(row);
  writeReadings();
};
voltageInputs.forEach((input, f) => {
  input.oninput = () => {
    if (!Number.isFinite(input.valueAsNumber)) return;
    draftRows[Number(sampleChoice.value)].volts[f] = input.valueAsNumber;
    writeReadings();
  };
});
csv.oninput = () => {
  csvEdited = true; renderEditor();
  byId("fit-status").textContent = "Refit to apply the CSV and load its measurements into the editor.";
};
byId("restore-labels").onclick = () => {
  csv.value = recordings[replayDay].defaultReadings; form.elements.seconds.value = "25"; csvEdited = true; renderEditor();
  form.requestSubmit();
};
form.onsubmit = async event => {
  event.preventDefault();
  const body = new FormData(form);
  const selectedSample = draftRows[Number(sampleChoice.value || -1)]?.sample;
  const buttons = [byId("fit"), byId("restore-labels"), form.querySelector(".window-picker"), csv, byId("row-editor"), ...all("[data-replay-day]")];
  buttons.forEach(control => { control.disabled = true; });
  byId("fit-status").textContent = "Fitting both models…"; byId("fit-error").textContent = "";
  try {
    const result = await requestModel("fit", body);
    const previousError = profile && profile.seconds === result.seconds && appliedCsv !== body.get("readings")
      ? mean("rmse", 2) : null;
    cancelGainRequest();
    profile = result; appliedCsv = body.get("readings"); draftRows = structuredClone(result.rows); csvEdited = false;
    renderProfile(); byId("reset-input").click();
    byId("fit-status").textContent = previousError === null ? result.seconds + "-second fit applied. Trial 5 RMSE is " + mean("rmse", 2).toFixed(2) + "% MVC."
      : "Trial 5 RMSE changed by " + signed(mean("rmse", 2) - previousError, 4) + " MVC points from the previous fit.";
  } catch (error) {
    byId("fit-status").textContent = "";
    byId("fit-error").textContent = error.message;
    showMeasurements(true);
  } finally {
    buttons.forEach(control => { control.disabled = false; });
    renderEditor(selectedSample);
  }
};

function selectReplayDay(nextDay) {
  if (nextDay === replayDay) return;
  calibratedReplay.pause();
  const time = profile?.time[calibratedReplay.frame] ?? 15;
  Object.assign(recordings[replayDay], {result: profile, appliedCsv, draft: csv.value, draftRows, csvEdited,
    seconds: form.elements.seconds.value, error: byId("fit-error").textContent});
  replayDay = nextDay;
  const recording = recordings[replayDay];
  profile = recording.result;
  appliedCsv = recording.appliedCsv ?? recording.defaultReadings;
  draftRows = recording.draftRows ?? structuredClone(profile.rows);
  csvEdited = recording.csvEdited ?? false;
  csv.value = recording.draft ?? appliedCsv;
  form.elements.day.value = replayDay;
  form.elements.seconds.value = recording.seconds ?? String(profile?.seconds ?? 25);
  all("[data-replay-day]").forEach(b => b.setAttribute("aria-pressed", String(b.dataset.replayDay === replayDay)));
  all("[data-reference-selection]").forEach(note => { note.hidden = replayDay !== "1"; });
  byId("fit-status").textContent = "";
  byId("fit-error").textContent = recording.error || "";
  loadRaw(replayDay);
  renderEditor();
  if (byId("fit-error").textContent) showMeasurements(true);
  if (profile) {
    renderProfile();
    byId("reset-input").click();
    calibratedReplay.show(nearestFrame(profile.time, time));
  } else {
    cancelGainRequest();
    byId("trial-replay").hidden = true;
    byId("fit-empty").hidden = false;
    showMeasurements(true);
  }
}
all("[data-replay-day]").forEach(button => { button.onclick = () => selectReplayDay(button.dataset.replayDay); });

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

if (profile) {
  draftRows = structuredClone(profile.rows);
  renderEditor(); renderProfile(); renderMetrics();
} else {
  csvEdited = true; renderEditor();
}
route(false);
