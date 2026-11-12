// Real React -> ASGI API -> worker -> saved model, using pipes instead of TCP.
// This verifies behavior in a DOM; Playwright remains necessary for visual QA.
import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import { mkdir, mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import { resolve, join } from "node:path";
import { createInterface } from "node:readline";
import { JSDOM, VirtualConsole } from "jsdom";

const root = resolve("..");
const python =
  process.env.EASY_CLASSIFIERS_PYTHON || join(root, ".venv/bin/python");
const output = resolve("test-results/integration");
await mkdir(output, { recursive: true });
const workspace = await mkdtemp(join(output, "workspace-"));
const requests = [];
const checks = [];
const pending = new Map();
let sequence = 0;
let dom;
let resolveReady;
const ready = new Promise((resolve) => {
  resolveReady = resolve;
});
const bridge = spawn(
  python,
  ["-B", join(root, "tests/asgi_bridge.py"), "--workspace", workspace],
  {
    cwd: root,
    env: { ...process.env, PYTHONDONTWRITEBYTECODE: "1", HF_HUB_OFFLINE: "1" },
    stdio: ["pipe", "pipe", "inherit"],
  },
);
const lines = createInterface({ input: bridge.stdout });
lines.on("line", (line) => {
  if (!line.startsWith("@@EC@@")) {
    console.log("backend:", line);
    return;
  }
  const data = JSON.parse(line.slice(6));
  if (data.ready) {
    resolveReady();
    return;
  }
  const callback = pending.get(data.id);
  if (!callback) return;
  pending.delete(data.id);
  clearTimeout(callback.timer);
  if (data.error) callback.reject(new Error(data.error));
  else callback.resolve(data);
});
bridge.on("exit", (code) => {
  for (const callback of pending.values()) {
    clearTimeout(callback.timer);
    callback.reject(new Error(`Backend exited: ${code}`));
  }
  pending.clear();
});

function send(message) {
  const id = ++sequence;
  return new Promise((resolve, reject) => {
    const timer = setTimeout(() => {
      pending.delete(id);
      reject(new Error(`Timed out: ${JSON.stringify(message).slice(0, 150)}`));
    }, 125000);
    pending.set(id, { resolve, reject, timer });
    bridge.stdin.write(JSON.stringify({ id, ...message }) + "\n");
  });
}

async function request(path, options = {}) {
  let body = options.body;
  let body_base64;
  let headers = options.headers || {};
  if (body && typeof body !== "string") {
    const form = new FormData();
    for (const [key, value] of body.entries()) {
      if (typeof value === "string") form.append(key, value);
      else {
        const bytes = await new Promise((resolve, reject) => {
          const reader = new dom.window.FileReader();
          reader.onload = () => resolve(reader.result);
          reader.onerror = reject;
          reader.readAsArrayBuffer(value);
        });
        form.append(key, new Blob([bytes], { type: value.type }), value.name);
      }
    }
    const encoded = new Request("http://classifier.test", { method: "POST", body: form });
    headers = { ...headers, "Content-Type": encoded.headers.get("content-type") };
    body_base64 = Buffer.from(await encoded.arrayBuffer()).toString("base64");
    body = undefined;
  }
  const result = await send({
    path,
    method: options.method || "GET",
    body, body_base64, headers,
  });
  requests.push({
    path,
    method: options.method || "GET",
    status: result.status,
  });
  return new Response([204, 205, 304].includes(result.status) ? null : Buffer.from(result.body, "base64"), {
    status: result.status,
    headers: result.headers,
  });
}

async function waitFor(
  condition,
  message = "Interface did not update",
  timeout = 90000,
) {
  const deadline = Date.now() + timeout;
  while (!condition()) {
    if (Date.now() > deadline)
      throw new Error(
        `${message}\n${dom?.window.document.body.textContent.slice(-2500)}`,
      );
    await new Promise((resolve) => setTimeout(resolve, 50));
  }
}

function check(name, detail = {}) {
  checks.push({ name, ...detail });
  console.log(
    "PASS",
    name,
    Object.keys(detail).length ? JSON.stringify(detail) : "",
  );
}

let productionJavaScript;
let productionStyles;
const csv = (
  await readFile(join(root, "examples/support-tickets.csv"), "utf8")
).replace(/^text,label/, "message,category");
const errors = [];

async function openUI() {
  dom?.window.close();
  const response = await request("/studio");
  assert.equal(response.status, 200);
  const html = await response.text();
  const virtualConsole = new VirtualConsole();
  virtualConsole.on("jsdomError", (error) => errors.push(error.message));
  dom = new JSDOM(html, {
    url: "http://classifier.test/studio",
    runScripts: "outside-only",
    pretendToBeVisual: true,
    virtualConsole,
  });
  if (!productionJavaScript) {
    const script = dom.window.document.querySelector(
      'script[type="module"][src]',
    );
    const stylesheet = dom.window.document.querySelector(
      'link[rel="stylesheet"]',
    );
    assert.ok(script && stylesheet, "Missing production entry assets");
    const scriptResponse = await request(script.getAttribute("src"));
    const stylesheetResponse = await request(stylesheet.getAttribute("href"));
    assert.equal(scriptResponse.status, 200);
    assert.equal(stylesheetResponse.status, 200);
    productionJavaScript = await scriptResponse.text();
    productionStyles = await stylesheetResponse.text();
  }
  const style = dom.window.document.createElement("style");
  style.textContent = productionStyles;
  dom.window.document.head.append(style);
  dom.window.fetch = (path, options) => request(path, options);
  dom.window.eval(productionJavaScript);
  await waitFor(() => dom.window.document.querySelector(".text-dataset-panel, .login-page form"));
  if (dom.window.document.querySelector(".login-page form")) {
    button("Create an account").click();
    await waitFor(() => document().querySelector("h1").textContent === "Create your account.");
    input("#account-email", "integration@example.com");
    input("#account-password", "placeholder-integration-password");
    document().querySelector(".login-page form").dispatchEvent(new dom.window.Event("submit", { bubbles: true, cancelable: true }));
    await waitFor(() => dom.window.document.querySelector(".text-dataset-panel"));
    check("Account signup opens Studio with a private authenticated session");
  }
  await waitFor(() => dom.window.document.querySelector(".text-dataset-panel"));
  await waitFor(() =>
    requests.some(
      (item) => item.path === "/api/workspace" && item.status === 200,
    ),
  );
  return html;
}

const document = () => dom.window.document;
function button(text) {
  const matches = [...document().querySelectorAll("button")].filter((item) =>
    item.textContent.includes(text),
  );
  assert.ok(matches.length, `Missing button: ${text}`);
  return matches[0];
}
function input(selector, value) {
  const element = document().querySelector(selector);
  assert.ok(element, `Missing input: ${selector}`);
  Object.getOwnPropertyDescriptor(
    Object.getPrototypeOf(element),
    "value",
  ).set.call(element, value);
  element.dispatchEvent(new dom.window.Event("input", { bubbles: true }));
  element.dispatchEvent(new dom.window.Event("change", { bubbles: true }));
}
async function snapshot(filename) {
  const copy = document().documentElement.cloneNode(true);
  const originalFields = document().querySelectorAll("input,textarea,select");
  copy.querySelectorAll("input,textarea,select").forEach((field, index) => {
    const original = originalFields[index];
    if (field.tagName === "TEXTAREA") field.textContent = original.value;
    else if (field.tagName === "SELECT")
      [...field.options].forEach((option) => {
        option.toggleAttribute("selected", option.value === original.value);
      });
    else if (field.type !== "file") field.setAttribute("value", original.value);
  });
  copy.querySelectorAll("script,link").forEach((element) => element.remove());
  await writeFile(join(output, filename), "<!doctype html>\n" + copy.outerHTML);
}
function assertScores() {
  const rows = [...document().querySelectorAll(".prediction-result")];
  assert.ok(rows.length);
  for (const row of rows) {
    assert.equal(row.querySelectorAll(".score-row").length, 3);
    const total = [...row.querySelectorAll(".score-row strong")].reduce(
      (sum, element) => sum + parseFloat(element.textContent),
      0,
    );
    assert.ok(Math.abs(total - 100) < 0.2, `Probability total: ${total}`);
  }
}

async function uploadAndTrain() {
  const features = "classifier";
  button("New classifier").click();
  await waitFor(() => document().querySelector("#project-name"));
  button("Import file").click();
  await waitFor(() => document().querySelector(".drop-zone"));
  input("#project-name", `E2E support — ${features}`);
  const element = document().querySelector("input[type=file]");
  const file = new File([csv], "support-custom-columns.csv", {
    type: "text/csv",
  });
  Object.defineProperty(element, "files", { value: [file] });
  element.dispatchEvent(new dom.window.Event("change", { bubbles: true }));
  await waitFor(() => document().querySelector(".mapping-grid"));
  input('select[aria-label="Text column"]', "message");
  input('select[aria-label="Label column"]', "category");
  button("Validate dataset").click();
  await waitFor(
    () => document().querySelector(".ready-note"),
    "Dataset validation failed",
  );
  assert.equal(
    document().querySelector(".dataset-numbers").textContent.replace(/\s/g, ""),
    "18EXAMPLES3LABELS18GROUPS",
  );
  check(`Upload and validate custom-column CSV (${features})`);
  await snapshot("dataset-studio.html");
  button("Continue to training").click();
  await waitFor(() => document().querySelector(".training-summary"));
  button("Train classifier").click();
  await waitFor(
    () => document().querySelector("[role=progressbar]"),
    "Training did not start",
  );
  // Exercise leaving an active run and returning through the model library.
  button("Your classifiers").click();
  await waitFor(() =>
    [...document().querySelectorAll(".model-card")].some((card) =>
      card.textContent.includes(`E2E support — ${features}`),
    ),
  );
  [...document().querySelectorAll(".model-card")]
    .find((card) => card.textContent.includes(`E2E support — ${features}`))
    .click();
  await waitFor(
    () => document().querySelector(".result-metrics"),
    "Worker did not complete training",
  );
  assert.equal(
    document().querySelectorAll(".performance-table tbody tr").length,
    3,
  );
  const modelId = document().querySelector('.developer-panel input[readonly]').value;
  const download = `/api/models/${modelId}/download?file=model.json`;
  const modelResponse = await request(download);
  assert.equal(modelResponse.status, 200);
  const artifact = await modelResponse.json();
  assert.equal(artifact.features.kind, "modernbert");
  assert.deepEqual(artifact.labels, ["billing", "shipping", "technical"]);
  assert.equal(artifact.head.kind, "multinomial_logistic");
  check(`Real worker training and results (${features})`, {
    accuracy: document().querySelector(".metric-card strong").textContent,
    labels: artifact.labels,
  });
  return { id: download.split("/")[3], artifact };
}



async function manualTextWorkflow() {
  button("New classifier").click();
  await waitFor(() => document().querySelector(".text-dataset-panel"));
  assert.equal(button("Add examples").getAttribute("aria-pressed"), "true");
  input("#project-name", "E2E manual support");
  button("Add label").click();
  await waitFor(() => document().querySelectorAll(".class-card").length === 3);
  const labels = ["billing", "shipping", "technical"];
  labels.forEach((label, i) => input(`[aria-label="Label ${i + 1} name"]`, label));
  const rows = csv.trim().split("\n").slice(1).map(line => ({ text: line.slice(0, line.lastIndexOf(",")), label: line.slice(line.lastIndexOf(",") + 1) }));
  let count = 0;
  for (const label of labels) for (const row of rows.filter(row => row.label === label).slice(0, 4)) {
    button(`Add text sample for ${label}`).click();
    count += 1;
    await waitFor(() => document().querySelectorAll(".text-example").length === count);
    input(`[aria-label="Text sample ${count}"]`, row.text);
  }
  button("Validate text dataset").click();
  await waitFor(() => document().querySelector(".ready-note"), "Manual text validation failed");
  assert.equal(document().querySelector(".mapping-grid"), null);
  await snapshot("manual-text-dataset.html");
  check("Manual text class editor and normal grouped validation without a CSV upload");
  button("Continue to training").click();
  await waitFor(() => document().querySelector(".training-summary"));
  button("Train classifier").click();
  await waitFor(() => document().querySelector(".result-metrics"), "Manual text worker failed");
  const id = document().querySelector('.developer-panel input[readonly]').value;
  const report = await (await request(`/api/models/${id}/report`)).json();
  assert.deepEqual(report.labels, labels);
  assert.equal(report.train.messages, 9);
  assert.equal(report.test.messages, 3);
  input("#prediction-text", "Please send my invoice.");
  await waitFor(() => !button("Classify text").disabled);
  button("Classify text").click();
  await waitFor(() => document().querySelector(".prediction-result"));
  await snapshot("manual-text-results.html");
  check("Manual text dataset trains in the real worker and predicts through the shared results flow");
}

async function imageWorkflow() {
  button("New classifier").click();
  await waitFor(() => document().querySelector(".text-dataset-panel"));
  button("Image classification").click();
  await waitFor(() => document().querySelector(".image-dataset-panel"));
  input("#project-name", "E2E image sorting");
  input('input[aria-label="Label 1 name"]', "Red");
  input('input[aria-label="Label 2 name"]', "Blue");
  const fixtureData = await new Promise((resolve, reject) => {
    const program = `import base64,io,json,zipfile,csv
from PIL import Image,ImageDraw
images=[]
for label in range(2):
 for i in range(5):
  image=Image.new('RGB',(280+i,240),(190+i,30,20) if label==0 else (20,30,190+i))
  ImageDraw.Draw(image).rectangle((30+i,40,80+i,90),fill=(10,200,40))
  out=io.BytesIO(); image.save(out,format='PNG'); images.append(base64.b64encode(out.getvalue()).decode())
archive=io.BytesIO(); manifest=io.StringIO(); writer=csv.writer(manifest); writer.writerow(['filename','label'])
with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as bundle:
 for i,content in enumerate(images):
  name='images/photo-'+str(i)+'.png'; bundle.writestr('dataset/'+name,base64.b64decode(content)); writer.writerow([name,'Red' if i<5 else 'Blue'])
 bundle.writestr('dataset/labels.csv',manifest.getvalue())
print(json.dumps({'images':images,'archive':base64.b64encode(archive.getvalue()).decode()}))`;
    const child = spawn(python, ["-c", program], { cwd: root, stdio: ["ignore", "pipe", "inherit"] });
    let output = "";
    child.stdout.on("data", part => { output += part; });
    child.on("error", reject);
    child.on("close", code => code === 0 ? resolve(JSON.parse(output)) : reject(new Error("Image fixture creation failed")));
  });
  const fixtures = fixtureData.images;
  button("Import file").click();
  await waitFor(() => document().querySelector('[aria-label="Upload ZIP file"]'));
  const archiveField = document().querySelector('[aria-label="Upload ZIP file"]');
  const zip = new dom.window.File([Buffer.from(fixtureData.archive, "base64")], "photos.zip", { type: "application/zip" });
  Object.defineProperty(archiveField, "files", { value: [zip] });
  archiveField.dispatchEvent(new dom.window.Event("change", { bubbles: true }));
  await waitFor(() => !button("Validate ZIP dataset").disabled);
  button("Validate ZIP dataset").click();
  await waitFor(() => document().querySelector(".ready-note"), "Labeled image upload failed");
  const previews = [...document().querySelectorAll('.image-example img[src^="/api/"]')];
  assert.equal(previews.length, 10);
  assert.equal((await request(previews[0].getAttribute("src"))).status, 200);
  await snapshot("image-dataset.html");
  check("Nested ZIP and label CSV import, validation, and processed previews");
  button("Continue to training").click();
  await waitFor(() => document().querySelector(".training-summary"));
  button("Train classifier").click();
  await waitFor(() => document().querySelector('[aria-label="Image playground"]'), "Real image worker training failed", 120000);
  const id = document().querySelector('.developer-panel input[readonly]').value;
  const report = await (await request(`/api/models/${id}/report`)).json();
  assert.equal(report.input_type, "image");
  assert.equal(report.train.messages, 8);
  assert.equal(report.test.messages, 2);
  assert.ok(!document().querySelector("#prediction-text"));
  check("Actual pretrained image encoder, background worker, and held-out evaluation");
  const field = document().querySelector('.playground-panel input[type="file"]');
  const image = new dom.window.File([Buffer.from(fixtures[0], "base64")], "new.png", { type: "image/png" });
  Object.defineProperty(field, "files", { value: [image] });
  field.dispatchEvent(new dom.window.Event("change", { bubbles: true }));
  await waitFor(() => !button("Classify images").disabled);
  button("Classify images").click();
  await waitFor(() => document().querySelector(".prediction-result"));
  const predictedLabel = document().querySelector(".prediction-label strong").textContent;
  await snapshot("image-results.html");
  input("#api-key-name", "Image integration key");
  button("Create API key").click();
  await waitFor(() => document().querySelector(".new-key code"));
  const secret = document().querySelector(".new-key code").textContent;
  button("I’ve saved it").click();
  const form = new dom.window.FormData(); form.append("images", image);
  const predicted = await request(`/v1/models/${id}/predict`, { method: "POST", headers: { Authorization: `Bearer ${secret}` }, body: form });
  assert.equal(predicted.status, 200);
  const expected = (await predicted.json()).predictions[0];
  assert.equal(expected.label, predictedLabel);
  assert.equal(expected.image_index, 0);
  assert.ok(document().querySelector(".developer-panel").textContent.includes("images=@image.jpg"));
  check("Image playground and public classifier API agree; generated examples use multipart");
  for (const format of ["python", "onnx"]) {
    const destination = join(output, `image-classifier-${format}.zip`);
    const download = await send({ path: `/api/models/${id}/download?format=${format}`, download_to: destination });
    assert.equal(download.status, 200);
    const program = `import sys,zipfile,tempfile,json,torch,importlib.util\nfrom pathlib import Path\ntorch.set_num_threads(2)\nwith tempfile.TemporaryDirectory() as directory:\n archive=zipfile.ZipFile(sys.argv[1]); archive.extractall(directory)\n spec=importlib.util.spec_from_file_location('exported_image_classifier',Path(directory)/'classifier.py')\n module=importlib.util.module_from_spec(spec); spec.loader.exec_module(module)\n print(json.dumps(module.Classifier(directory).predict([__import__('base64').b64decode(sys.argv[2])])[0]),flush=True)`;
    const actual = await new Promise((resolve, reject) => {
      const child = spawn(python, ["-c", program, destination, fixtures[0]], { cwd: root, env: { ...process.env, HF_HUB_OFFLINE: "1" }, stdio: ["ignore", "pipe", "inherit"] });
      let stdout = ""; child.stdout.on("data", part => { stdout += part; });
      child.on("error", reject);
      child.on("close", code => code === 0 ? resolve(JSON.parse(stdout)) : reject(new Error(`Image ${format} export failed`)));
    });
    assert.equal(actual.label, expected.label);
    for (const label of Object.keys(expected.probabilities)) assert.ok(Math.abs(actual.probabilities[label] - expected.probabilities[label]) < 1e-5);
    check(`Real image ${format} bundle reload matches hosted predictions`);
  }
  dom.window.close(); await send({ operation: "restart" }); await openUI();
  button("Your classifiers").click();
  await waitFor(() => [...document().querySelectorAll(".model-card")].some(card => card.textContent.includes("E2E image sorting")));
  [...document().querySelectorAll(".model-card")].find(card => card.textContent.includes("E2E image sorting")).click();
  await waitFor(() => document().querySelector('[aria-label="Image playground"]'));
  const afterRestart = await request(`/v1/models/${id}`, { headers: { Authorization: `Bearer ${secret}` } });
  assert.equal((await afterRestart.json()).input_type, "image");
  button("Revoke").click();
  await waitFor(() => document().querySelector(".key-list").textContent.includes("Revoked"));
  assert.equal((await request(`/v1/models/${id}`, { headers: { Authorization: `Bearer ${secret}` } })).status, 401);
  check("Image classifier survives restart and API revocation takes effect immediately");
}

try {
  await Promise.race([
    ready,
    new Promise((_, reject) => {
      const timer = setTimeout(
        () => reject(new Error("Backend startup timed out")),
        20000,
      );
      timer.unref();
    }),
  ]);
  const html = await openUI();
  for (const match of html.matchAll(/(?:src|href)="(\/assets\/[^\"]+)"/g)) {
    const response = await request(match[1]);
    assert.equal(response.status, 200);
  }
  assert.ok((await (await request("/api/health")).json()).worker);
  check("Built frontend assets and actual background worker startup");
  const modernbert = await uploadAndTrain();
  button("By text").click();
  await waitFor(() => button("By text").classList.contains("selected"));
  button("By group").click();
  document().querySelector(".result-details").open = true;
  assert.equal(
    document().querySelectorAll(".confusion-table tbody tr").length,
    3,
  );
  check("Per-label metrics, evaluation switch, and confusion matrix");
  input("#prediction-text", "Please send me an invoice.");
  await waitFor(() => !button("Classify text").disabled);
  button("Classify text").click();
  await waitFor(
    () => document().querySelector(".prediction-result"),
    "Single prediction did not complete",
  );
  assertScores();
  const singleLabel = document().querySelector(
    ".prediction-label strong",
  ).textContent;
  assert.equal(singleLabel, "billing");
  check("Single prediction through the trained classifier", { label: singleLabel });
  button("Batch").click();
  input(
    "#prediction-text",
    "Please send me an invoice.\nWhere is my parcel?\nThe application keeps crashing.",
  );
  await waitFor(() => !button("Classify texts").disabled);
  button("Classify texts").click();
  await waitFor(
    () => document().querySelectorAll(".prediction-result").length === 3,
    "Batch prediction did not complete",
  );
  assertScores();
  assert.deepEqual(
    [...document().querySelectorAll(".prediction-label strong")].map(
      (element) => element.textContent,
    ),
    ["billing", "shipping", "technical"],
  );
  await snapshot("results-studio.html");
  check("Batch prediction through the trained classifier", {
    labels: ["billing", "shipping", "technical"],
  });
  input("#prediction-text", Array(101).fill("Too many examples").join("\n"));
  button("Classify texts").click();
  await waitFor(() => document().querySelector(".inline-error"));
  assert.match(
    document().querySelector(".inline-error").textContent,
    /between 1 and 100/,
  );
  check("Prediction validation error appears in the interface");
  const exportPath = join(output, "classifier-python.zip");
  const exported = await send({ path: `/api/models/${modernbert.id}/download`, download_to: exportPath });
  assert.equal(exported.status, 200);
  const exportProgram = `import json,sys,tempfile,zipfile,torch
from pathlib import Path
torch.set_num_threads(2)
with tempfile.TemporaryDirectory() as directory:
 archive=zipfile.ZipFile(sys.argv[1])
 archive.extractall(directory)
 sys.path.insert(0,directory)
 from classifier import Classifier
 model=Classifier(directory)
 print(json.dumps({'files':archive.namelist(),'prediction':model.predict(['Please send me an invoice.'])[0]['label']}),flush=True)
`;
  const verifiedExport = await new Promise((resolve, reject) => {
    const child = spawn(python, ["-B", "-u", "-c", exportProgram, exportPath], {
      cwd: root,
      stdio: ["ignore", "pipe", "inherit"],
      env: {
        ...process.env,
        PYTHONDONTWRITEBYTECODE: "1",
        HF_HUB_OFFLINE: "1",
      },
    });
    let stdout = "";
    child.stdout.on("data", (part) => {
      stdout += part;
    });
    const timer = setTimeout(() => {
      child.kill();
      reject(new Error("Export reload timed out"));
    }, 60000);
    child.on("error", (error) => {
      clearTimeout(timer);
      reject(error);
    });
    child.on("close", (code) => {
      clearTimeout(timer);
      if (code !== 0)
        reject(new Error(`Export reload failed: ${code}; ${stdout}`));
      else {
        try {
          resolve(JSON.parse(stdout.trim()));
        } catch (error) {
          reject(error);
        }
      }
    });
  });
  assert.equal(verifiedExport.prediction, "billing");
  for (const name of [
    "model.json",
    "report.json",
    "predictions.csv",
    "split.json",
  ])
    assert.ok(verifiedExport.files.includes(name));
  check("Download export and independently reload the exported model", {
    files: verifiedExport.files,
  });
  dom.window.close();
  await send({ operation: "restart" });
  await openUI();
  button("Your classifiers").click();
  await waitFor(() =>
    [...document().querySelectorAll(".model-card")].some((card) =>
      card.textContent.includes("E2E support — classifier"),
    ),
  );
  [...document().querySelectorAll(".model-card")]
    .find((card) => card.textContent.includes("E2E support — classifier"))
    .click();
  await waitFor(() => document().querySelector(".result-metrics"));
  assert.equal(document().querySelector('.developer-panel input[readonly]').value, modernbert.id);
  input("#prediction-text", "Where is my parcel?");
  await waitFor(() => !button("Classify text").disabled);
  button("Classify text").click();
  await waitFor(() => document().querySelector(".prediction-result"));
  assert.equal(
    document().querySelector(".prediction-label strong").textContent,
    "shipping",
  );
  check(
    "Backend restart, fresh UI, saved classifier reopening, and prediction",
  );
  input("#api-key-name", "Integration API key");
  button("Create API key").click();
  await waitFor(() => document().querySelector(".new-key code"));
  const apiKey = document().querySelector(".new-key code").textContent;
  button("I’ve saved it").click();
  await waitFor(() => !document().querySelector(".new-key"));
  const apiHeaders = { Authorization: `Bearer ${apiKey}`, "Content-Type": "application/json" };
  const predicted = await request(`/v1/models/${modernbert.id}/predict`, { method: "POST", headers: apiHeaders, body: JSON.stringify({ texts: ["Please send me an invoice."] }) });
  assert.equal(predicted.status, 200);
  assert.equal((await predicted.json()).predictions[0].label, "billing");
  check("Create API key in the UI and predict through the versioned API");
  const sample = [...document().querySelectorAll(".developer-panel code")].find(code => code.textContent.startsWith("curl ")).textContent;
  assert.ok(sample.includes("/v1/systemone"));
  const decisionPayload = JSON.parse(sample.match(/-d '(.+)'/)[1]);
  assert.equal(decisionPayload.model, modernbert.id);
  assert.deepEqual(Object.keys(decisionPayload.questions.decision.criteria), modernbert.artifact.labels);
  const decided = await request("/v1/systemone", { method: "POST", headers: apiHeaders, body: JSON.stringify(decisionPayload) });
  assert.equal(decided.status, 200);
  const decision = await decided.json();
  assert.equal(decision.model, modernbert.id);
  assert.equal(decision.answers.decision.choice, "billing");
  assert.ok(decision.usage.input_tokens > 0);
  assert.equal(decision.usage.output_tokens, 0);
  check("Use the UI's decision API example against the real trained classifier");
  const keyList = await (await request(`/api/models/${modernbert.id}/keys`)).json();
  assert.ok(!JSON.stringify(keyList).includes(apiKey));
  button("Revoke").click();
  await waitFor(() => document().querySelector(".key-list").textContent.includes("Revoked"));
  assert.equal((await request("/v1/models", { headers: apiHeaders })).status, 401);
  check("Revoke a key in the UI and immediately reject API access");
  document().querySelector('a.nav-item[href="/api-reference"]').click();
  await waitFor(() => document().querySelector(".api-reference"));
  assert.ok(document().querySelector('a[href="/v1/openapi.json"]'));
  await snapshot("api-reference.html");
  check("API reference navigation, examples, and OpenAPI download");
  await manualTextWorkflow();
  await imageWorkflow();
  assert.deepEqual(errors, [], "DOM or React errors");
  const summary = {
    passed: true,
    transport:
      "Real ASGI app over pipes; built production React bundle in JSDOM",
    mocked_api: false,
    mocked_training: false,
    browser_visual_qa: false,
    workspace,
    checks,
    requests,
  };
  await writeFile(
    join(output, "report.json"),
    JSON.stringify(summary, null, 2),
  );
  await rm(join(output, "failure-studio.html"), { force: true });
  console.log(
    `\n${checks.length} integration checks passed. Report: ${join(output, "report.json")}`,
  );
} catch (error) {
  if (dom) await snapshot("failure-studio.html");
  await writeFile(
    join(output, "report.json"),
    JSON.stringify(
      { passed: false, error: error.stack, checks, requests, workspace },
      null,
      2,
    ),
  );
  throw error;
} finally {
  dom?.window.close();
  try {
    await send({ operation: "close" });
  } catch {}
  bridge.stdin.end();
  const timer = setTimeout(() => bridge.kill("SIGTERM"), 5000);
  timer.unref();
  if (bridge.exitCode === null && bridge.signalCode === null) {
    await new Promise((resolve) => bridge.once("close", resolve));
  }
  clearTimeout(timer);
  lines.close();
}
