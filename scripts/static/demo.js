"use strict";

const boot = JSON.parse(document.getElementById("boot").textContent);
const byId = id => document.getElementById(id);
const all = selector => [...document.querySelectorAll(selector)];
const form = byId("cal-form");
const csv = byId("readings");
const seek = byId("seek");
const plot = byId("force-plot");
const rawCanvas = byId("raw-plot");
const chartFont = {family: "DM Sans, Arial, sans-serif", size: 11};
const plotConfig = {responsive: true, displayModeBar: false, scrollZoom: false};
const traceNames = ["Measured", "Before calibration", "Signed fit", "After calibration"];
const traceColors = ["#f6f9ff", "#ffba83", "#b7a9ff", "#62e1be"];
const shown = [true, true, false, true];
const comparisonLabels = {
  equal: ["Directional ridge", "Equal blend"],
  update_finger: ["Directional ridge", "Per-finger update"],
  anatomical: ["Signed fit", "Directional fit"]
};

let profile = boot.result;
let appliedCsv = profile ? csv.value : "";
let forces = profile?.forces;
let frame = profile ? nearestFrame(15) : 0;
let finger = 0;
let metric = "rmse";
let rawSignal;
let rawFailed = false;
let gains = [1, 1];
let draftRows = [];
let csvEdited = false;
let day = "2";
let playing = false;
let animation;
let activeView;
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
function nearestFrame(time) {
  const times = profile.time;
  return Math.max(0, Math.min(times.length - 1, Math.round((time - times[0]) / (times[1] - times[0]))));
}

const steps = [
  {key: "results", view: "results", name: "Within-person hybrid", cue: "FIR sometimes predicted a finger better than the Transformer. Combining them lowered average error on all five fingers across 200 trials. Switch to the little finger to see a trial where FIR still won."},
  {key: "acquire", view: "pipeline", name: "Data collection", cue: "The HySER team measured the input and the target independently. Four forearm arrays observed muscle activity. Five fingertip sensors recorded the signed force that each model would have to recover from EMG."},
  {key: "sync", view: "pipeline", name: "Synchronization", cue: "The trigger gives both recorders a common time origin. For the benchmark I need one force label per EMG block. For sparse calibration I start with an actual fingertip reading and look backward to the last complete EMG window."},
  {key: "features", view: "pipeline", name: "Preprocessing", cue: "Four features per electrode give 1,024 numbers every 19.5 milliseconds. I fit the scaler and PCA on the training trials and kept 200 components per block. HySER’s released signals use zero-phase filtering, so this accuracy result belongs to an offline benchmark."},
  {key: "model", view: "pipeline", name: "Model architectures", cue: "Both branches see the same 21 EMG blocks. Each finger has a table of FIR weights learned from other wearers. The two predicted magnitudes locate the weight, then the hybrid combines the original signed forces."},
  {key: "design", view: "pipeline", name: "Training and evaluation", cue: "Two consecutive histories share 800 of 840 samples, so I held out whole trials. I also tuned ridge inside each training fold. That stronger linear model scored 8.18% MVC, and the Transformer still gained 0.78 points. I resampled participants for the interval because each person supplied ten test trials."},
  {key: "wearable", view: "pipeline", name: "New-wearer model", cue: "A new wearer changes the problem. I reduced the raw stream to 16 electrodes and carried the filter state between packets. Three RMS summaries per electrode give 48 features. The decoder estimates flexion and extension magnitudes separately, then subtracts them to recover signed force."},
  {key: "calibration", view: "pipeline", name: "Calibration model", cue: "For a returning wearer I adjust the two branches of the first visit's hybrid. For a first-time wearer I fit two population models on the same readings. The editable example below shows the directional decoder on its reference split."},
  {key: "hybrid-calibration", view: "results", path: "results/hybrid-calibration", name: "Hybrid calibration", cue: "A 25-second recalibration brought the returning wearers' mean from 19.41 to 15.63% MVC. In the separate 16-electrode experiment, five seconds worked better when each finger kept only part of its personal update. The day-two results varied across fingers and people."},
  {key: "calibration-results", view: "results", path: "results/calibration", name: "Directional calibration replay"},
  {key: "replay", view: "replay", name: "Test on a different trial"},
  {key: "evidence", view: "evidence", name: "Test across people"}
];

function presentationIndex() {
  const [page, key] = location.hash.slice(1).split("/");
  return page === "present" ? Math.max(0, steps.findIndex(step => step.key === key)) : -1;
}

function updateCue() {
  const step = steps[presentationIndex()];
  if (!step) return;
  let cue = step.cue;
  if (step.key === "calibration-results" && profile) {
    cue = "On participant 18’s second trial, mean RMSE went from " + mean("rmse", 0).toFixed(2) +
      " to " + mean("rmse", 2).toFixed(2) + "% MVC after " + profile.seconds + " seconds of calibration.";
  }
  if (step.key === "replay" && profile) {
    const before = mean(metric, 0), after = mean(metric, 2);
    cue = isAdjusted()
      ? "Here I can change the EMG and see all five estimates respond. Restore the recording to compare both predictions against the measured fingertip forces."
      : "I fit on trial 1 and replayed trial 2 from EMG alone. Mean " + metric.toUpperCase() + " went from " + before.toFixed(2) + " to " + after.toFixed(2) + "% MVC after " + profile.seconds + " seconds of calibration. " +
        (after > before ? "The population model did better on this recording." : "The per-finger errors show where the fit gained or lost accuracy.");
  }
  if (step.key === "evidence") {
    const method = byId("cohort-method").value;
    const row = boot.cohort.find(record => record.session === day).comparisons[method];
    cue = "On day " + day + ", the " + comparisonLabels[method][1].toLowerCase() + " lowered mean error for " +
      row.improved + " of 20 people. Bars below zero show wearers whose error increased.";
  }
  byId("guide-cue").textContent = cue || "Fit the wearer’s profile to open the held-out replay.";
}

function stepPath(step) {
  return step.path || (step.view === "pipeline" ? "pipeline/" + step.key : step.view);
}

function route(scroll = true) {
  if (location.hash === "#calibration") history.replaceState(history.state, "", "#results/calibration");
  const [page, key] = location.hash.slice(1).split("/");
  if (page === "main") { byId("main").focus(); return; }
  const lastView = activeView;
  const slide = presentationIndex();
  const step = steps[slide];
  activeView = step?.view || (steps.some(item => item.view === page) ? page : (profile ? "results" : "pipeline"));
  if (!profile && activeView === "replay") activeView = "results";
  const stage = step?.key || steps.find(item => item.view === "pipeline" && item.key === key)?.key || (profile ? "acquire" : "calibration");
  all("[data-view]").forEach(section => { section.hidden = section.dataset.view !== activeView; });
  all("[data-nav]").forEach(link => {
    if (link.dataset.nav === activeView) link.setAttribute("aria-current", "page");
    else link.removeAttribute("aria-current");
  });
  all("[data-stage]").forEach(panel => { panel.hidden = panel.dataset.stage !== stage; });
  all("[data-stage-link]").forEach(link => {
    if (link.dataset.stageLink === stage) link.setAttribute("aria-current", "step");
    else link.removeAttribute("aria-current");
    link.href = "#" + (slide >= 0 ? "present" : "pipeline") + "/" + link.dataset.stageLink;
  });
  all("[data-go]").forEach(link => {
    const target = steps.find(item => item.key === link.dataset.go);
    link.href = slide >= 0 ? "#present/" + target.key : "#" + stepPath(target);
  });
  byId("guide").hidden = slide < 0;
  byId("present").hidden = slide >= 0;
  if (step) {
    byId("guide-label").textContent = "Interview walkthrough  " + (slide + 1) + " / " + steps.length + "   ·   " + step.name;
    if (step.key === "evidence") day = "2";
    updateCue();
    byId("previous").disabled = slide === 0;
    byId("next").textContent = slide === steps.length - 1 ? "Finish" : "Next";
  }
  if (lastView !== activeView) pause();
  const calibrationSlide = step?.key === "hybrid-calibration";
  byId("benchmark-results").hidden = step?.key === "calibration-results" || calibrationSlide;
  byId("hybrid-calibration").hidden = step?.key === "calibration-results";
  byId("calibration-results").hidden = calibrationSlide;
  byId("directional-comparison").hidden = calibrationSlide;
  if (activeView === "results" && !byId("benchmark-results").hidden) drawBenchmark();
  if (activeView === "replay" && profile) { drawForce(); updateFrame(); }
  if (activeView === "evidence") drawCohort();
  document.title = byId("view-" + activeView).querySelector("h1").textContent + " · EMGForce";
  if (page === "results" && key === "calibration") byId("calibration-results").scrollIntoView();
  else if (page === "results" && key === "hybrid-calibration") byId("hybrid-calibration").scrollIntoView();
  else if (scroll) window.scrollTo(0, 0);
}
function exitGuide() {
  const step = steps[presentationIndex()];
  if (step) location.hash = stepPath(step);
}
function advance(direction) {
  const slide = presentationIndex();
  if (slide < 0 || slide + direction < 0) return;
  if (slide + direction >= steps.length) exitGuide();
  else location.hash = "present/" + steps[slide + direction].key;
}
byId("previous").onclick = () => advance(-1);
byId("next").onclick = () => advance(1);
byId("exit").onclick = exitGuide;
document.querySelector(".skip").onclick = event => {
  event.preventDefault();
  byId("main").focus();
};
window.addEventListener("hashchange", () => route());
document.addEventListener("keydown", event => {
  if (presentationIndex() < 0 || event.defaultPrevented || event.altKey || event.metaKey || event.ctrlKey ||
      event.target.closest("input,textarea,select,[contenteditable]")) return;
  if (event.key === "Escape") exitGuide();
  if (event.key === "ArrowRight" || event.key === "ArrowLeft") {
    event.preventDefault();
    advance(event.key === "ArrowRight" ? 1 : -1);
  }
});

const plotMargin = {l: 37, r: 8, t: 9, b: 24};
const benchmarkPlot = byId("benchmark-plot");
const benchmarkFinger = byId("benchmark-finger");
function drawBenchmark() {
  const index = Number(benchmarkFinger.value);
  const name = titleCase(boot.fingers[index]);
  const trace = boot.paperTrace;
  const series = all("[data-benchmark-series]").map((button, i) => ({
    x: trace.time, y: trace[button.dataset.benchmarkSeries][index], name: button.textContent.trim(),
    type: "scatter", mode: "lines", visible: button.getAttribute("aria-pressed") === "true",
    line: {color: traceColors[i], width: i === 0 || i === 3 ? 2.1 : 1.7, dash: ["solid", "dash", "dot", "solid"][i]},
    hovertemplate: "%{y:.1f}% MVC<extra>%{fullData.name}</extra>"
  }));
  const axis = {fixedrange: true, gridcolor: "#344963", zerolinecolor: "#8495a8", nticks: 6};
  Plotly.react(benchmarkPlot, series, {
    width: benchmarkPlot.clientWidth, height: benchmarkPlot.clientHeight, margin: {l: 55, r: 12, t: 12, b: 44},
    font: {...chartFont, color: "#d8e5ef"}, paper_bgcolor: "#172e4d", plot_bgcolor: "#172e4d",
    xaxis: {...axis, title: {text: "Time in trial (s)"}, range: [trace.time[0], trace.time.at(-1)]},
    yaxis: {...axis, title: {text: "Force (%MVC)"}}, showlegend: false, hovermode: "x unified", dragmode: false
  }, plotConfig);
  const visibleNames = series.filter(s => s.visible).map(s => s.name);
  benchmarkPlot.setAttribute("aria-label", name + " force (%MVC). " +
    (visibleNames.length ? "Showing " + visibleNames.join(", ") + "." : "All traces hidden."));
  byId("benchmark-errors").textContent = name + " RMSE (%MVC) · FIR " + trace.rmse.fir[index].toFixed(2) +
    " · Transformer " + trace.rmse.transformer[index].toFixed(2) + " · Hybrid " + trace.rmse.hybrid[index].toFixed(2);
}
benchmarkFinger.onchange = drawBenchmark;
all("[data-benchmark-series]").forEach(button => {
  button.onclick = () => {
    button.setAttribute("aria-pressed", String(button.getAttribute("aria-pressed") !== "true"));
    drawBenchmark();
  };
});

const cursor = document.createElement("div");
cursor.className = "time-cursor";
cursor.setAttribute("aria-hidden", "true");
plot.parentElement.insertBefore(cursor, plot.nextSibling);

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
  plot.setAttribute("aria-label", name + " force over trial 2 in percent MVC. " + (isAdjusted() ? "EMG gains adjusted." : "Measured force and model predictions."));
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
  };
});
plot.addEventListener("click", event => {
  const rect = plot.getBoundingClientRect();
  const progress = (event.clientX - rect.left - plotMargin.l) / (rect.width - plotMargin.l - plotMargin.r);
  if (progress < 0 || progress > 1) return;
  pause();
  frame = Math.round(progress * (profile.time.length - 1));
  updateFrame();
});

function drawRaw() {
  if (!profile || activeView !== "replay") return;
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
  const end = Math.round(profile.time[frame] * boot.hz);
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
fetch("/recording/emg.f32").then(response => {
  if (!response.ok) throw new Error();
  return response.arrayBuffer();
}).then(buffer => { rawSignal = new Float32Array(buffer); drawRaw(); })
  .catch(() => { rawFailed = true; drawRaw(); });
const chartResize = new ResizeObserver(entries => {
  for (const {target} of entries) {
    if (!target.clientWidth || !target.data) continue;
    Plotly.relayout(target, {width: target.clientWidth, height: target.clientHeight});
    if (target === plot) { drawRaw(); moveCursor(); }
  }
});
chartResize.observe(plot);
chartResize.observe(benchmarkPlot);
chartResize.observe(byId("cohort-plot"));

function moveCursor() {
  const x = plot.offsetLeft + plotMargin.l + frame / (profile.time.length - 1) * (plot.clientWidth - plotMargin.l - plotMargin.r);
  cursor.style.left = x + "px";
  cursor.style.top = (plot.offsetTop + plotMargin.t) + "px";
  cursor.style.height = (plot.clientHeight - plotMargin.t - plotMargin.b) + "px";
}
function updateFrame() {
  const time = profile.time[frame].toFixed(2) + " s";
  seek.max = profile.time.length - 1;
  seek.value = frame;
  seek.setAttribute("aria-valuetext", time);
  byId("time").value = time;
  byId("end-time").textContent = profile.time.at(-1).toFixed(2) + " s";
  all("[data-finger]").forEach((button, i) => {
    button.querySelector(".measured-value").textContent = forces[0] ? signed(forces[0][i][frame]) : "—";
    button.querySelector(".fit-value").textContent = signed(forces[3][i][frame]);
  });
  moveCursor();
  drawRaw();
}
function pause() {
  playing = false;
  cancelAnimationFrame(animation);
  byId("play").classList.remove("playing");
  byId("play").setAttribute("aria-label", "Play replay");
}
byId("play").onclick = () => {
  if (playing) { pause(); return; }
  if (frame === profile.time.length - 1) frame = 0;
  const started = performance.now();
  const first = profile.time[frame];
  playing = true;
  byId("play").classList.add("playing");
  byId("play").setAttribute("aria-label", "Pause replay");
  function tick(now) {
    const next = nearestFrame(first + (now - started) / 1000);
    if (next !== frame) { frame = next; updateFrame(); }
    if (frame === profile.time.length - 1) pause();
    else animation = requestAnimationFrame(tick);
  }
  animation = requestAnimationFrame(tick);
};
seek.oninput = () => { pause(); frame = Number(seek.value); updateFrame(); };
document.addEventListener("visibilitychange", () => { if (document.hidden) pause(); });

function renderMetrics() {
  byId("error-values").hidden = isAdjusted();
  byId("unscored").hidden = !isAdjusted();
  all("[data-metric]").forEach(b => {
    b.disabled = isAdjusted();
    b.setAttribute("aria-pressed", String(b.dataset.metric === metric));
  });
  byId("mean-before").textContent = mean(metric, 0).toFixed(2);
  byId("mean-after").textContent = mean(metric, 2).toFixed(2);
  byId("metric-definition").textContent = metric === "rmse"
    ? "Root mean squared error gives larger misses more weight. Lower values mean closer agreement with the force sensor."
    : "Mean absolute error measures the average size of a miss, counting flexion and extension errors by magnitude.";
  byId("error-context").textContent = "% MVC · Five-finger mean after a " + profile.seconds + "-second fit on trial 1.";
  const body = byId("score-rows");
  body.replaceChildren();
  profile.metrics[metric].forEach((row, i) => {
    const tr = body.insertRow();
    const th = document.createElement("th");
    th.scope = "row"; th.textContent = titleCase(boot.fingers[i]); tr.append(th);
    row.forEach(value => { tr.insertCell().textContent = value.toFixed(2); });
  });
}
all("[data-metric]").forEach(button => { button.onclick = () => { metric = button.dataset.metric; renderMetrics(); updateCue(); }; });

function displayInput(values, predicted) {
  gains = values;
  forces = predicted ? [null, ...predicted] : profile.forces;
  byId("source-label").textContent = isAdjusted() ? "Adjusted EMG" : "Recorded EMG";
  document.querySelector(".monitor").classList.toggle("adjusted", isAdjusted());
  renderMetrics();
  updateCue();
  if (activeView === "replay") { drawForce(); updateFrame(); }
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
    const body = new URLSearchParams({readings: appliedCsv, seconds: profile.seconds, flexor: values[0], extensor: values[1]});
    try {
      const response = await fetch("/api/input", {method: "POST", body, signal: gainRequest.signal});
      const data = await response.json();
      if (version !== gainVersion) return;
      if (!response.ok) throw new Error(data.error);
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
  byId("fit-window-label").textContent = "Directional model after " + profile.seconds + " seconds";
  byId("fit-rmse").textContent = after.toFixed(2);
  byId("fit-delta").textContent = delta === 0 ? "Matches the population model to 0.01 MVC points"
    : Math.abs(delta).toFixed(2) + " MVC points " + (delta < 0 ? "lower" : "higher") + " than before calibration";
  byId("fit-result").dataset.effect = delta < 0 ? "better" : delta > 0 ? "worse" : "same";
  const scores = {0: before, ...profile.window_rmse};
  const max = Math.max(...Object.values(scores));
  all("[data-duration]").forEach(row => {
    const value = scores[row.dataset.duration];
    row.classList.toggle("applied", Number(row.dataset.duration) === profile.seconds);
    row.querySelector("output").textContent = value === null ? "No pairs" : value.toFixed(2);
    row.querySelector("b").style.width = (max > 0 ? 100 * value / max : 0) + "%";
  });
  byId("signed-comparison").textContent = "With the same " + profile.seconds + " seconds of calibration, one signed output per finger scores " +
    mean("rmse", 1).toFixed(2) + "% MVC.";
  byId("fit-result").hidden = false;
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
  byId("fit-status").textContent = "Reading edited. Refit to update trial 2 error.";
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
  csv.value = boot.defaultReadings; form.elements.seconds.value = "25"; csvEdited = true; renderEditor();
  form.requestSubmit();
};
form.onsubmit = async event => {
  event.preventDefault();
  const body = new FormData(form);
  const selectedSample = draftRows[Number(sampleChoice.value || -1)]?.sample;
  const buttons = [byId("fit"), byId("restore-labels"), form.querySelector(".window-picker"), csv, byId("row-editor")];
  buttons.forEach(control => { control.disabled = true; });
  byId("fit-status").textContent = "Fitting both models…"; byId("fit-error").textContent = "";
  try {
    const response = await fetch("/api/fit", {method: "POST", body});
    const result = await response.json();
    if (!response.ok) throw new Error(result.error);
    const previousError = profile && profile.seconds === result.seconds && appliedCsv !== body.get("readings")
      ? mean("rmse", 2) : null;
    cancelGainRequest();
    profile = result; appliedCsv = body.get("readings"); draftRows = structuredClone(result.rows); csvEdited = false;
    frame = Math.min(frame, profile.time.length - 1);
    byId("reset-input").click(); renderProfile();
    byId("fit-status").textContent = previousError === null ? result.seconds + "-second fit applied. Trial 2 RMSE is " + mean("rmse", 2).toFixed(2) + "% MVC."
      : "Trial 2 RMSE changed by " + signed(mean("rmse", 2) - previousError, 4) + " MVC points from the previous fit.";
  } catch (error) {
    byId("fit-status").textContent = "";
    byId("fit-error").textContent = error.message;
  } finally {
    buttons.forEach(control => { control.disabled = false; });
    renderEditor(selectedSample);
  }
};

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
  updateCue();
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
