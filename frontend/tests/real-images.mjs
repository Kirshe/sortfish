// Opt-in real-photo browser check. Download fixtures with scripts/prepare_image_smoke.py first.
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { spawn } from "node:child_process";
import { mkdir, readFile, writeFile } from "node:fs/promises";
import { dirname, join, resolve } from "node:path";
import { chromium } from "playwright";
import { createBrowserAccount } from "./accounts.mjs";

const root = resolve("..");
const manifestPath = resolve(process.env.IMAGE_SMOKE_MANIFEST || join(root, ".cache/image-flow-real-photos/manifest.json"));
const manifest = JSON.parse(await readFile(manifestPath, "utf8"));
const images = await Promise.all(manifest.images.map(async image => {
  const path = resolve(dirname(manifestPath), image.path);
  const bytes = await readFile(path);
  assert.equal(createHash("sha256").update(bytes).digest("hex"), image.sha256);
  return { ...image, path, bytes };
}));
const dataset = images.filter(image => image.use === "dataset");
const external = images.filter(image => image.use === "external_test");
assert.equal(dataset.length, 20); assert.equal(external.length, 10);
assert.equal(new Set(images.map(image => image.pixel_sha256)).size, images.length);
for (const label of ["cat", "dog"]) assert.equal(dataset.filter(image => image.label === label).length, 10);
const output = resolve("test-results/real-images");
await mkdir(output, { recursive: true });
const baseURL = process.env.EASY_CLASSIFIERS_URL || "http://127.0.0.1:8000";
const browser = await chromium.launch({ headless: true, ...(process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE ? { executablePath: process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE } : {}) });
const errors = [];
let page, modelId, keyId, apiKey;

async function workspaceFetch(url, options = {}) {
  const cookies = await page.context().cookies(baseURL);
  const cookie = cookies.filter(item => item.name === "ec_session").map(item => `${item.name}=${item.value}`).join("; ");
  return fetch(url, { ...options, headers: { ...options.headers, Cookie: cookie } });
}

function imageForm(selected) {
  const form = new FormData();
  selected.forEach(image => form.append("images", new Blob([image.bytes], { type: "image/jpeg" }), image.id + ".jpg"));
  return form;
}

async function standalone(format, archive) {
  const program = `import importlib.util,json,sys,tempfile,zipfile
from pathlib import Path
assert importlib.util.find_spec('easy_classifiers') is None
if sys.argv[1]=='python':
 import torch
 torch.set_num_threads(2)
with tempfile.TemporaryDirectory() as directory:
 zipfile.ZipFile(sys.argv[2]).extractall(directory)
 spec=importlib.util.spec_from_file_location('image_classifier',Path(directory)/'classifier.py')
 module=importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
 print(json.dumps(module.Classifier(directory).predict(json.loads(sys.argv[3]),batch_size=3)))
`;
  return await new Promise((resolve, reject) => {
    const child = spawn(process.env.EASY_CLASSIFIERS_PYTHON || join(root, ".venv/bin/python"),
      ["-I", "-c", program, format, archive, JSON.stringify(external.map(image => image.path))],
      { cwd: output, env: { ...process.env, HF_HUB_OFFLINE: "1" }, stdio: ["ignore", "pipe", "pipe"] });
    let stdout = "", stderr = "";
    const timer = setTimeout(() => { child.kill(); reject(new Error("Standalone export verification timed out")); }, 90000);
    child.stdout.on("data", chunk => { stdout += chunk; }); child.stderr.on("data", chunk => { stderr += chunk; });
    child.on("error", error => { clearTimeout(timer); reject(error); });
    child.on("close", code => {
      clearTimeout(timer);
      if (code !== 0) reject(new Error(`Standalone ${format} failed: ${stderr}`));
      else { try { resolve(JSON.parse(stdout)); } catch (error) { reject(error); } }
    });
  });
}

try {
  page = await browser.newPage({ viewport: { width: 1440, height: 1050 } });
  page.on("pageerror", error => errors.push(error.message));
  await page.goto(`${baseURL}/studio`);
  await createBrowserAccount(page);
  await page.getByRole("button", { name: "Image classification", exact: true }).click();
  await page.locator(".image-dataset-panel").waitFor();
  assert.equal(await page.locator(".image-label-card").count(), 2);
  await page.getByRole("button", { name: "Add label", exact: true }).click();
  assert.equal(await page.locator(".image-label-card").count(), 3);
  await page.getByRole("button", { name: "Remove label", exact: true }).last().click();
  assert.equal(await page.locator(".image-label-card").count(), 2);
  assert.equal(await page.getByRole("button", { name: "Remove label", exact: true }).count(), 0);
  const oneClass = imageForm(dataset.filter(image => image.label === "cat"));
  oneClass.append("name", "Rejected single-class test");
  oneClass.append("manifest", JSON.stringify(dataset.filter(image => image.label === "cat").map(() => ({ label: "cat" }))));
  const rejected = await workspaceFetch(`${baseURL}/api/datasets/images`, { method: "POST", body: oneClass });
  assert.equal(rejected.status, 422);
  assert.match((await rejected.json()).detail, /at least two distinct labels/);
  await page.locator("#project-name").fill("Internet photos: cats and dogs");
  for (const [index, label] of ["cat", "dog"].entries()) {
    await page.getByRole("textbox", { name: `Label ${index + 1} name`, exact: true }).fill(label);
    await page.locator('.image-label-card input[type="file"]').nth(index).setInputFiles(dataset.filter(image => image.label === label).map(image => image.path));
  }
  await page.getByRole("button", { name: "Validate image dataset", exact: true }).click();
  await page.getByText("Validated and ready to train").waitFor();
  assert.equal(await page.locator('.image-example img[src^="/api/"]').count(), 20);
  await page.screenshot({ path: join(output, "dataset-desktop.png"), fullPage: true });
  await page.setViewportSize({ width: 390, height: 844 });
  assert.equal(await page.evaluate(() => document.documentElement.scrollWidth > innerWidth), false);
  await page.screenshot({ path: join(output, "dataset-mobile.png"), fullPage: true });
  await page.getByRole("button", { name: "Continue to training", exact: true }).click();
  await page.getByRole("button", { name: "Train classifier", exact: true }).click();
  await page.getByRole("region", { name: "Image playground", exact: true }).waitFor({ timeout: 120000 });
  modelId = await page.locator('.developer-panel input[readonly]').inputValue();
  const report = await (await workspaceFetch(`${baseURL}/api/models/${modelId}/report`)).json();
  assert.deepEqual(report.labels, ["cat", "dog"]);
  assert.equal(report.train.messages, 16); assert.equal(report.test.messages, 4);
  await page.locator('.playground-panel input[type="file"]').setInputFiles(external.map(image => image.path));
  await page.getByRole("button", { name: "Classify images", exact: true }).click();
  await page.locator(".prediction-result").first().waitFor({ timeout: 60000 });
  assert.equal(await page.locator(".prediction-result").count(), 10);
  const playground = await page.locator(".prediction-label strong").allTextContents();
  await page.screenshot({ path: join(output, "predictions-mobile.png"), fullPage: true });
  await page.locator("#api-key-name").fill("Real-photo flow check");
  await page.getByRole("button", { name: "Create API key", exact: true }).click();
  await page.locator(".new-key code").waitFor();
  apiKey = await page.locator(".new-key code").textContent();
  await page.getByRole("button", { name: /I’ve saved it/ }).click();
  keyId = (await (await workspaceFetch(`${baseURL}/api/models/${modelId}/keys`)).json()).keys.find(key => key.name === "Real-photo flow check").id;
  const response = await fetch(`${baseURL}/v1/models/${modelId}/predict`, { method: "POST", headers: { Authorization: `Bearer ${apiKey}` }, body: imageForm(external) });
  assert.equal(response.status, 200);
  const predictions = (await response.json()).predictions;
  assert.deepEqual(predictions.map(row => row.label), playground);
  assert.deepEqual(predictions.map(row => row.image_index), external.map((_, index) => index));
  const bundles = {};
  for (const format of ["python", "onnx"]) {
    await page.getByRole("button", { name: format === "python" ? "Python bundle" : "ONNX bundle", exact: true }).click();
    const pending = page.waitForEvent("download", { timeout: 180000 });
    await page.getByRole("link", { name: `Download ${format === "python" ? "Python" : "ONNX"} bundle`, exact: true }).click();
    const download = await pending;
    assert.equal(await download.failure(), null);
    const archive = join(output, `${format}.zip`);
    await download.saveAs(archive);
    const actual = await standalone(format, archive);
    assert.deepEqual(actual.map(row => row.label), predictions.map(row => row.label));
    let maxDifference = 0;
    for (let i = 0; i < actual.length; i++) for (const label of report.labels) {
      const difference = Math.abs(actual[i].probabilities[label] - predictions[i].probabilities[label]);
      maxDifference = Math.max(maxDifference, difference); assert.ok(difference < 1e-5);
    }
    bundles[format] = { predictions_match: true, max_probability_difference: maxDifference };
  }
  await page.reload();
  await page.getByRole("button", { name: /Your classifiers/ }).click();
  await page.locator(".model-card").filter({ hasText: "Internet photos: cats and dogs" }).first().click();
  await page.getByRole("region", { name: "Image playground", exact: true }).waitFor();
  assert.equal(await page.locator('.developer-panel input[readonly]').inputValue(), modelId);
  await page.getByRole("button", { name: "Revoke", exact: true }).click();
  await page.getByText("Revoked", { exact: false }).waitFor();
  assert.equal((await fetch(`${baseURL}/v1/models/${modelId}`, { headers: { Authorization: `Bearer ${apiKey}` } })).status, 401);
  assert.deepEqual(errors, []);
  const results = external.map((image, index) => ({ id: image.id, expected: image.label, predicted: predictions[index].label }));
  const correct = results.filter(row => row.expected === row.predicted).length;
  const summary = { passed: true, source: manifest.source, original_source: manifest.original_source, license: manifest.license,
    checked_at: new Date().toISOString(), classes: report.labels, dataset_images: 20, fitted_images: 16, holdout_images: 4,
    holdout: report.seed_metrics, separate_test: { correct, total: results.length, accuracy: correct / results.length, results },
    bundles, single_class_rejected: true, two_class_ui_and_api: true, api_key_revocation: true, model_reload: true,
    limitations: "Small deterministic workflow check; related-subject identities are unknown. Not a production benchmark or assurance of generalization." };
  await writeFile(join(output, "report.json"), JSON.stringify(summary, null, 2) + "\n");
  console.log(JSON.stringify(summary, null, 2));
} finally {
  if (modelId && keyId) await workspaceFetch(`${baseURL}/api/models/${modelId}/keys/${keyId}`, { method: "DELETE" }).catch(() => {});
  await browser.close();
}
