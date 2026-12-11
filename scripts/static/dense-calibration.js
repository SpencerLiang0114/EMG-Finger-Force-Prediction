"use strict";

function denseCalibrationReplay() {
  const group = byId("dense-case"), seconds = byId("dense-seconds"), method = byId("dense-method"), finger = byId("dense-finger");
  const plot = byId("dense-plot");
  const monitor = plot.closest(".monitor");
  const transportPanel = monitor.querySelector(".transport");
  const chart = monitor.querySelector(".replay-chart");
  chart.inert = transportPanel.inert = true;
  const labels = Object.fromEntries([...method.options].map(option => [option.value, option.textContent]));
  let archive, pending, lines;
  const transport = createReplay(monitor, benchmarkMargin, () => archive.time, frame => {
    ["measured", "before", "after"].forEach((id, i) => {
      byId("dense-value-" + id).textContent = signed(lines[i][frame]);
    });
  });
  function draw() {
    if (byId("dense-calibration").hidden || !archive) return;
    const prefix = group.value, f = Number(finger.value), budget = seconds.value;
    const methodUsed = method.value === "selected" ? archive[prefix + "_" + budget + "_method"] : method.value;
    lines = [archive[prefix + "_measured"][f], archive[prefix + "_0_frozen"][f], archive[prefix + "_" + budget + "_" + methodUsed][f]];
    const rmse = a => Math.sqrt(a.reduce((sum, y, i) => sum + (y-lines[0][i])**2, 0)/a.length);
    byId("dense-rule").textContent = labels[methodUsed];
    byId("dense-error").textContent = finger.selectedOptions[0].textContent + " trial RMSE · " + rmse(lines[1]).toFixed(2) + " → " + rmse(lines[2]).toFixed(2) + "% MVC";
    byId("dense-protocol").textContent = (prefix === "returning_2" ? "After pretraining on 12 other wearers, the model learned this wearer’s five day-one trials. " : "The starting model learned from 12 other wearers. ") + "Force readings from trial 1 calibrated the model. Trials 2–5 supplied the scores.";
    const names = ["Measured", "Before calibration", "After calibration"];
    const axis = {fixedrange:true, gridcolor:"#344963", zerolinecolor:"#8495a8"};
    Plotly.react(plot, lines.map((y,i) => ({x:archive.time, y, name:names[i], mode:"lines",
      line:{color:traceColors[[0,1,3][i]], width:2, dash:i===1?"dash":"solid"},
      hovertemplate:"%{y:.2f}% MVC<extra>%{fullData.name}</extra>"})), {
      margin:benchmarkMargin, paper_bgcolor:"#172e4d", plot_bgcolor:"#172e4d", font:{...chartFont,color:"#d8e5ef"},
      showlegend:false, hovermode:"x unified", xaxis:{...axis,ticksuffix:" s",range:[archive.time[0],archive.time.at(-1)]},
      yaxis:{...axis,title:{text:"Force (% MVC)"}}
    }, plotConfig);
    transport.show();
    const scores = boot.denseScores[prefix], tbody = byId("dense-table");
    const best = {};
    for (const b of [5,25]) best[b] = Math.min(scores["0"].frozen, ...Object.values(scores[b]));
    tbody.replaceChildren();
    for (const [key,label] of Object.entries({frozen:"Before calibration", ...labels})) {
      const row = tbody.insertRow(), header = document.createElement("th");
      header.scope="row"; header.textContent=label; row.append(header);
      for (const b of [5,25]) {
        const value = scores[key==="frozen"?"0":b][key];
        const cell = row.insertCell();
        if (value === best[b]) {
          const strong = document.createElement("strong");
          strong.textContent = value.toFixed(2);
          cell.append(strong);
        } else cell.textContent = value.toFixed(2);
      }
    }
    const effect = boot.denseEffects[prefix][budget][method.value];
    byId("dense-effect").textContent = "Calibration changed mean RMSE by " + signed(effect.delta,2) +
      " MVC points (95% interval " + signed(effect.low,2) + " to " + signed(effect.high,2) + "). " +
      effect.improved + " of 20 wearers had lower mean error.";
  }
  async function open() {
    try {
      pending ??= fetch(boot.denseTraceUrl).then(response => {
        if (!response.ok) throw Error("Recording unavailable");
        return response.json();
      });
      archive = await pending;
      draw();
      chart.inert = transportPanel.inert = false;
    } catch {
      pending = null;
      byId("dense-error").textContent = "The calibration recording could not be loaded. Reopen this view to retry.";
    }
  }
  for (const select of [group, seconds, method, finger]) select.onchange = draw;
  new ResizeObserver(() => { if (archive && !byId("dense-calibration").hidden) Plotly.Plots.resize(plot); }).observe(plot);
  return {open, pause:transport.pause};
}
