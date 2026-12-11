"use strict";

const preprocessingPlot = byId("preprocessing-plot");
const preprocessingSignal = byId("preprocessing-signal");
function drawPreprocessing() {
  const excerpt = boot.preprocessing;
  const isForce = preprocessingSignal.value === "force";
  const {raw, preprocess} = excerpt[preprocessingSignal.value];
  const rawHz = isForce ? excerpt.force_hz : excerpt.emg_hz;
  const view = document.querySelector('[name="preprocessing-view"]:checked').value;
  const unit = isForce ? "% MVC" : "mV";
  const series = [
    {name: "Raw", y: raw, x0: excerpt.start_s, dx: 1 / rawHz, visible: view !== "preprocess",
      mode: isForce ? "markers" : "lines", marker: {symbol: "circle-open", size: 7, color: "#616f96"},
      line: {color: "#616f96", width: 1.4, dash: "dash"}},
    {name: "Preprocessed", y: preprocess, x0: excerpt.start_s, dx: 1 / excerpt.emg_hz, visible: view !== "raw",
      mode: "lines", line: {color: "#007864", width: 1.8}}
  ];
  const lo = Math.min(...raw, ...preprocess), hi = Math.max(...raw, ...preprocess);
  const pad = (hi - lo) * 0.07;
  const axis = {fixedrange: true, gridcolor: "#e3eaf1", zerolinecolor: "#abbac8", nticks: 6};
  Plotly.react(preprocessingPlot, (isForce ? series.reverse() : series).map(trace => ({
    ...trace, type: "scatter", hovertemplate: "%{x:.4f} s · %{y:.2f} " + unit + "<extra>%{fullData.name}</extra>"
  })), {
    width: preprocessingPlot.clientWidth, height: preprocessingPlot.clientHeight, margin: {l: 58, r: 12, t: 8, b: 43},
    font: {...chartFont, color: "#50657b"}, showlegend: false, dragmode: false, hovermode: "closest",
    xaxis: {...axis, title: {text: "Time from trigger (s)", standoff: 4}, tickformat: ".2f",
      range: [excerpt.start_s, excerpt.start_s + preprocess.length / excerpt.emg_hz]},
    yaxis: {...axis, title: {text: isForce ? "Force (% MVC)" : "EMG (mV)", standoff: 4}, range: [lo - pad, hi + pad]}
  }, plotConfig);
  const rms = values => Math.sqrt(values.reduce((sum, v) => sum + v * v, 0) / values.length).toFixed(1);
  const summary = isForce ? raw.length + " readings at 100 Hz → " + preprocess.length + " estimates at 2,048 Hz · both in % MVC"
    : "RMS amplitude · " + rms(raw) + " mV raw → " + rms(preprocess) + " mV filtered";
  byId("preprocessing-summary").textContent = summary;
  preprocessingPlot.setAttribute("aria-label", preprocessingSignal.selectedOptions[0].textContent + ". " +
    series.filter(trace => trace.visible).map(trace => trace.name).join(" and ") + ". " + summary);
}
preprocessingSignal.onchange = drawPreprocessing;
all('[name="preprocessing-view"]').forEach(input => { input.onchange = drawPreprocessing; });
new ResizeObserver(() => {
  if (preprocessingPlot.clientWidth) drawPreprocessing();
}).observe(preprocessingPlot);
