"use strict";

function setupCalibratedReplay() {
  const fingerSelect = byId("replay-finger");
  const monitor = replayPanel.querySelector(".paired-monitor");
  const margin = {l: 46, r: 10, t: 8, b: 26};
  const names = ["Measured", "Before fit", "Signed fit", "After fit"];
  const shown = [true, true, false, true];
  // Both recordings use the same 51.2 Hz scored interval.
  const times = Object.values(boot.recordings).find(recording => recording.result).result.time;
  let finger = Number(fingerSelect.value);
  let metric = "rmse";
  const clock = createReplay(monitor, margin, () => times, frame => {
    for (const session of sessions) session.showFrame(frame);
  }, nearestFrame(times, 10.55));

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

  const sessions = [1, 2].map(createDay);
  function draw() {
    if (replayPanel.hidden) return;
    const ranges = sessions.map(session => session.extent());
    const low = Math.min(...ranges.map(range => range[0]));
    const high = Math.max(...ranges.map(range => range[1]));
    const pad = Math.max(1, (high - low) * 0.055);
    for (const session of sessions) session.draw([low - pad, high + pad]);
    clock.show();
  }
  function selectFinger(value) {
    finger = Number(value);
    fingerSelect.value = String(finger);
    draw();
  }
  fingerSelect.onchange = () => selectFinger(fingerSelect.value);
  all("[data-metric]").forEach(button => {
    button.onclick = () => {
      metric = button.dataset.metric;
      all("[data-metric]").forEach(item => item.setAttribute("aria-pressed", String(item === button)));
      for (const session of sessions) session.updateMetrics();
    };
  });
  const initialDay = sessions[boot.replayDay - 1];
  return {draw, pause: clock.pause, needsFit: initialDay.needsFit, openEditor: initialDay.openEditor};

  function createDay(day) {
    const el = id => byId("day" + day + "-" + id);
    const form = el("cal-form");
    const csv = el("readings");
    const plot = el("plot");
    const rawCanvas = el("raw-plot");
    const seriesButtons = [...el("signal").querySelectorAll("[data-series]")];
    const fingerButtons = [...el("inspector").querySelectorAll("[data-finger]")];
    const recording = boot.recordings[day];
    let profile = recording.result;
    let appliedCsv = profile ? csv.value : "";
    let forces = profile?.forces;
    let gains = [1, 1];
    let gainTimer, gainRequest, rawSignal;
    let rawLoading = false, rawFailed = false;
    let gainVersion = 0;
    let draftRows = profile ? structuredClone(profile.rows) : [];
    let csvEdited = !profile;
    const isAdjusted = () => gains.some(gain => gain !== 1);
    function mean(metricName, column) {
      const rows = profile.metrics[metricName];
      return rows.reduce((sum, row) => sum + row[column], 0) / rows.length;
    }
    function showMeasurements(open) {
      el("measurement-editor").hidden = !open;
      el("toggle-measurements").setAttribute("aria-expanded", String(open));
    }
    el("toggle-measurements").onclick = () => showMeasurements(el("measurement-editor").hidden);
    form.addEventListener("invalid", () => showMeasurements(true), true);
    seriesButtons.forEach(button => {
      button.onclick = () => {
        const index = Number(button.dataset.series);
        shown[index] = !shown[index];
        draw();
      };
    });
    fingerButtons.forEach(button => { button.onclick = () => selectFinger(button.dataset.finger); });
    chartResize.observe(plot);

    function extent() {
      let low = 0, high = 0;
      forces?.forEach((curves, index) => {
        if (!shown[index] || !curves) return;
        low = Math.min(low, ...curves[finger]);
        high = Math.max(high, ...curves[finger]);
      });
      return [low, high];
    }
    function drawDay(range) {
      if (!profile) return;
      const series = forces.map((values, i) => ({
        x: profile.time, y: values?.[finger] || [], name: names[i], type: "scatter", mode: "lines",
        visible: shown[i] && Boolean(values), line: {color: traceColors[i], width: i === 0 || i === 3 ? 2.1 : 1.5,
          dash: ["solid", "dash", "dot", "solid"][i]}, hovertemplate: "%{y:.1f}% MVC<extra>%{fullData.name}</extra>"
      }));
      const axis = {fixedrange: true, gridcolor: "#344963", zerolinecolor: "#8495a8", nticks: 5};
      Plotly.react(plot, series, {
        margin, width: plot.clientWidth, height: plot.clientHeight, paper_bgcolor: "#172e4d", plot_bgcolor: "#172e4d",
        font: {...chartFont, color: "#d8e5ef"}, showlegend: false, hovermode: "x unified", dragmode: false,
        xaxis: {...axis, range: [times[0], times.at(-1)], ticksuffix: " s", zeroline: false},
        yaxis: {...axis, range, title: {text: "% MVC", standoff: 3}},
        hoverlabel: {bgcolor: "#213e60", bordercolor: "#64809a", font: {color: "#fff"}}
      }, plotConfig);
      plot.setAttribute("aria-label", "Day " + day + " " + boot.fingers[finger] + " force. " + series.filter(s => s.visible).map(s => s.name).join(", "));
      el("fit-label").textContent = profile.seconds + "-second fit" + (isAdjusted() ? " · Adjusted EMG" : "");
      const [before, , after] = profile.metrics.rmse[finger];
      el("trace-error").textContent = isAdjusted() ? "—" : before.toFixed(2) + " → " + after.toFixed(2) + "% MVC";
      const r = profile.correlation[finger];
      el("correlation").textContent = isAdjusted() || r === null ? "—" : r.toFixed(3);
      seriesButtons.forEach(button => {
        const i = Number(button.dataset.series);
        button.disabled = !forces[i];
        button.setAttribute("aria-pressed", String(series[i].visible));
      });
      fingerButtons.forEach(button => button.setAttribute("aria-pressed", String(Number(button.dataset.finger) === finger)));
      renderMetrics();
    }
    function showFrame(frame) {
      if (!profile) return;
      seriesButtons.forEach(button => {
        const index = Number(button.dataset.series);
        button.querySelector("strong").textContent = shown[index] && forces[index] ? signed(forces[index][finger][frame]) : "—";
      });
      if (fingerButtons[0].closest("details").open) fingerButtons.forEach((button, i) => {
        button.querySelector(".measured-value").textContent = forces[0] ? signed(forces[0][i][frame]) : "—";
        button.querySelector(".before-value").textContent = signed(forces[1][i][frame]);
        button.querySelector(".fit-value").textContent = signed(forces[3][i][frame]);
      });
      drawRaw();
    }
    fingerButtons[0].closest("details").ontoggle = () => showFrame(clock.frame);
    function drawRaw() {
      if (replayPanel.hidden || !profile || !el("emg-input").open) return;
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
      const ch = Number(el("electrode").value);
      const end = Math.round(profile.time[clock.frame] * boot.hz);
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
    el("electrode").onchange = drawRaw;
    el("emg-input").ontoggle = () => {
      if (el("emg-input").open) {
        loadRaw();
        drawRaw();
      }
    };
    const rawResize = new ResizeObserver(drawRaw);
    rawResize.observe(rawCanvas);

    async function loadRaw() {
      if (rawSignal || rawLoading) return;
      rawLoading = true;
      rawFailed = false;
      try {
        const response = await fetch(day === 1 ? "recording/emg.f32" : "recording/day2/emg.f32");
        if (!response.ok) throw new Error();
        rawSignal = new Float32Array(await response.arrayBuffer());
      } catch {
        rawFailed = true;
      } finally {
        rawLoading = false;
        drawRaw();
      }
    }
    function renderMetrics() {
      el("error-values").hidden = isAdjusted();
      el("unscored").hidden = !isAdjusted();
      [...el("mean-errors").querySelectorAll("td")].forEach((cell, column) => { cell.textContent = mean(metric, column).toFixed(2); });
      const body = el("score-rows");
      body.replaceChildren();
      profile.metrics[metric].forEach((row, i) => {
        const tr = body.insertRow();
        tr.classList.toggle("selected-finger", i === finger);
        const th = document.createElement("th");
        th.scope = "row"; th.textContent = titleCase(boot.fingers[i]); tr.append(th);
        row.forEach(value => { tr.insertCell().textContent = value.toFixed(2); });
      });
    }

    function displayInput(values, predicted) {
      gains = values;
      forces = predicted ? [null, ...predicted] : profile.forces;
      draw();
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
        const value = Number(el(id).value);
        el(id + "-val").value = value.toFixed(2) + "×";
        return value;
      });
      if (values.every(value => value === 1)) {
        el("gain-status").textContent = "";
        displayInput(values);
        return;
      }
      el("gain-status").textContent = "Updating predictions…";
      gainTimer = setTimeout(async () => {
        gainRequest = new AbortController();
        const body = new URLSearchParams({day, readings: appliedCsv, seconds: profile.seconds, flexor: values[0], extensor: values[1]});
        try {
          const data = await requestModel("input", body, gainRequest.signal);
          if (version !== gainVersion) return;
          displayInput(values, data.predictions);
          el("gain-status").textContent = "Showing predictions for the adjusted input.";
        } catch (error) {
          if (version !== gainVersion) return;
          ["flexor", "extensor"].forEach((id, i) => {
            el(id).value = gains[i]; el(id + "-val").value = gains[i].toFixed(2) + "×";
          });
          el("gain-status").textContent = "Could not apply the gains. " + error.message;
        }
      }, 90);
    }
    ["flexor", "extensor"].forEach(id => { el(id).oninput = changeGains; });
    el("reset-input").onclick = () => {
      el("flexor").value = 1; el("extensor").value = 1; changeGains();
    };

    function renderProfile() {
      const before = mean("rmse", 0), after = mean("rmse", 2);
      const delta = Number((after - before).toFixed(2));

      el("fit-delta").textContent = "The " + profile.seconds + "-second fit " + (delta === 0
        ? "matches the population model to 0.01 MVC points."
        : (delta < 0 ? "lowers" : "raises") + " mean error by " + Math.abs(delta).toFixed(2) + " MVC points.");
      const scores = {0: before, ...profile.window_rmse};
      const max = Math.max(...Object.values(scores));
      [...el("scores").querySelectorAll("[data-duration]")].forEach(row => {
        const value = scores[row.dataset.duration];
        row.classList.toggle("applied", Number(row.dataset.duration) === profile.seconds);
        row.querySelector("output").textContent = value === null ? "No pairs" : value.toFixed(2);
        row.querySelector("b").style.width = (max > 0 ? 100 * value / max : 0) + "%";
      });
      el("empty").hidden = true;
      for (const id of ["signal", "scores", "inspector"]) el(id).hidden = false;
    }
    const sampleChoice = el("sample-choice");
    const measurementTime = el("measurement-time");
    const voltageInputs = [...form.querySelectorAll("[data-voltage]")];
    function describePair(row) {
      const end = Math.floor(row.sample / boot.windowSamples) * boot.windowSamples;
      const included = row.sample < Number(form.elements.seconds.value) * boot.hz;
      const rms = included && end === row.end && row.rms_mv;
      el("paired-emg").hidden = !rms;
      if (rms) {
        el("pair-flexor").textContent = rms[0].toFixed(1) + " mV";
        el("pair-extensor").textContent = rms[1].toFixed(1) + " mV";
      }
      el("aligned-window").textContent = !included ? "Outside the selected window. This reading is skipped."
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
      el("row-editor").disabled = csvEdited || !draftRows.length;
      if (csvEdited) { el("paired-emg").hidden = true; return; }
      const old = preferredSample ?? draftRows[Number(sampleChoice.value || -1)]?.sample;
      sampleChoice.replaceChildren();
      const stop = Number(form.elements.seconds.value) * boot.hz;
      draftRows.forEach((row, index) => {
        if (row.sample < stop) sampleChoice.add(new Option(readingLabel(row), index));
      });
      if (!sampleChoice.length) {
        el("row-editor").disabled = true;
        el("paired-emg").hidden = true;
        el("aligned-window").textContent = "The selected window contains no measurements.";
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
      el("fit-status").textContent = "Reading edited. Refit to update trial 5 error.";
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
      el("fit-status").textContent = "Refit to apply the CSV and load its measurements into the editor.";
    };
    el("restore-labels").onclick = () => {
      csv.value = recording.defaultReadings; form.elements.seconds.value = "25"; csvEdited = true; renderEditor();
      form.requestSubmit();
    };
    form.onsubmit = async event => {
      event.preventDefault();
      const body = new FormData(form);
      const selectedSample = draftRows[Number(sampleChoice.value || -1)]?.sample;
      const buttons = [el("fit"), el("restore-labels"), form.querySelector(".window-picker"), csv, el("row-editor")];
      buttons.forEach(control => { control.disabled = true; });
      el("fit-status").textContent = "Fitting both models…"; el("fit-error").textContent = "";
      try {
        const result = await requestModel("fit", body);
        const previousError = profile && profile.seconds === result.seconds && appliedCsv !== body.get("readings")
          ? mean("rmse", 2) : null;
        cancelGainRequest();
        profile = result; appliedCsv = body.get("readings"); draftRows = structuredClone(result.rows); csvEdited = false;
        renderProfile(); el("reset-input").click();
        el("fit-status").textContent = previousError === null ? result.seconds + "-second fit applied. Trial 5 RMSE is " + mean("rmse", 2).toFixed(2) + "% MVC."
          : "Trial 5 RMSE changed by " + signed(mean("rmse", 2) - previousError, 4) + " MVC points from the previous fit.";
      } catch (error) {
        el("fit-status").textContent = "";
        el("fit-error").textContent = error.message;
        showMeasurements(true);
      } finally {
        buttons.forEach(control => { control.disabled = false; });
        renderEditor(selectedSample);
      }
    };

    renderEditor();
    if (profile) renderProfile();
    return {
      extent, draw: drawDay, showFrame, needsFit: () => !profile,
      updateMetrics() { if (profile) renderMetrics(); },
      openEditor() { showMeasurements(true); return form; }
    };
  }
}
