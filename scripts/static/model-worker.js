"use strict";

let model;
async function loadModel() {
  const indexURL = new URL("../pyodide/", self.location.href).href;
  importScripts(indexURL + "pyodide.js");
  const py = await loadPyodide({indexURL});
  const [response] = await Promise.all([fetch("../replay-model.zip"), py.loadPackage("scipy")]);
  if (!response.ok) throw new Error("Could not load the replay model.");
  py.unpackArchive(await response.arrayBuffer(), "zip", {extractDir: "/app"});
  return py.runPython(`
import csv
import json
import sys
sys.path.insert(0, "/app/scripts")
from replay_model import adjusted_predictions, replay

def calculate(action, readings, seconds, flexor, extensor, day):
    try:
        if action == "fit":
            result = replay(readings, int(seconds), int(day))
        else:
            result = adjusted_predictions(readings, int(seconds), float(flexor), float(extensor), int(day))
    except (ValueError, csv.Error) as exc:
        result = {"error": str(exc)}
    return json.dumps(result, allow_nan=False)

calculate
`);
}

self.onmessage = async ({data: {action, fields}, ports: [reply]}) => {
  try {
    model ??= loadModel().catch(error => { model = null; throw error; });
    const calculate = await model;
    reply.postMessage(JSON.parse(calculate(action, fields.readings, fields.seconds, fields.flexor, fields.extensor, fields.day)));
  } catch (error) {
    reply.postMessage({error: error.message});
  } finally {
    reply.close();
  }
};
