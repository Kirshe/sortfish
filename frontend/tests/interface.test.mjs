import { test } from "node:test";
import assert from "node:assert/strict";
import { build } from "esbuild";
import { JSDOM } from "jsdom";

const compiled = await build({
  entryPoints: ["src/main.jsx"],
  bundle: true,
  write: false,
  format: "iife",
  loader: { ".css": "empty" },
  define: { "process.env.NODE_ENV": '"development"' },
});
const summary = {
  messages: 18,
  seed_groups: 18,
  labels: ["billing", "shipping", "technical"],
  messages_by_label: { billing: 6, shipping: 6, technical: 6 },
  train_messages: 12,
  test_messages: 6,
  mapping: { text: "message", label: "category", group_id: "", id: "" },
};
const dataset = {
  id: "dataset-1",
  name: "Support routing",
  filename: "tickets.csv",
  columns: ["message", "category"],
  preview: [
    { message: "Send me an invoice", category: "billing" },
    { message: "Where is my parcel?", category: "shipping" },
  ],
  summary,
};
const classes = summary.labels;
const metrics = {
  accuracy: 1,
  macro_f1: 1,
  per_class: Object.fromEntries(
    classes.map((label) => [
      label,
      { precision: 1, recall: 1, f1: 1, support: 2 },
    ]),
  ),
  confusion_matrix: {
    labels: classes,
    values: [
      [2, 0, 0],
      [0, 2, 0],
      [0, 0, 2],
    ],
  },
};
const report = {
  train: { messages: 12, seed_groups: 12 },
  test: { messages: 6, seed_groups: 6 },
  seed_metrics: metrics,
  message_metrics: { ...metrics, accuracy: 0.5 },
  incorrect_predictions: [],
};
const queued = {
  id: "run-1",
  dataset_id: dataset.id,
  name: dataset.name,
  status: "queued",
  phase: "queued",
  progress: 0,
  settings: { features: "modernbert", offline: true },
};

async function waitFor(fn, message = "UI did not update") {
  const deadline = Date.now() + 5000;
  while (!fn()) {
    if (Date.now() > deadline) throw new Error(message);
    await new Promise((resolve) => setTimeout(resolve, 20));
  }
}

function setup(handler, path = "/studio", session = { required: false, authenticated: true }) {
  const dom = new JSDOM(
    '<!doctype html><html><body><div id="root"></div></body></html>',
    {
      url: `http://localhost${path}`,
      runScripts: "outside-only",
      pretendToBeVisual: true,
    },
  );
  dom.window.scrollTo = () => {};
  const calls = [];
  dom.window.fetch = async (url, options = {}) => {
    const payload = options.body ? (options.body instanceof dom.window.FormData ? options.body : JSON.parse(options.body)) : undefined;
    calls.push({ url, payload });
    const result = url === "/api/session" && !options.method ? session
      : url.endsWith("/keys") && !payload ? { keys: [] } : await handler(url, payload, options);
    return {
      ok: !result.error,
      status: result.status || (result.error ? 422 : 200),
      json: async () => (result.error ? { detail: result.error } : result),
    };
  };
  dom.window.eval(compiled.outputFiles[0].text);
  const document = dom.window.document;
  return {
    dom,
    document,
    calls,
    button(text) {
      const element = [...document.querySelectorAll("button")].find((item) =>
        item.textContent.includes(text),
      );
      assert.ok(element, `Missing button: ${text}`);
      return element;
    },
    input(selector, value) {
      const element = document.querySelector(selector);
      assert.ok(element, selector);
      Object.getOwnPropertyDescriptor(
        Object.getPrototypeOf(element),
        "value",
      ).set.call(element, value);
      element.dispatchEvent(new dom.window.Event("input", { bubbles: true }));
      element.dispatchEvent(new dom.window.Event("change", { bubbles: true }));
    },
  };
}

test("CSV upload, mapping, training completion, evaluation, batch prediction, and export", async () => {
  let polls = 0;
  const ui = setup(async (url, payload) => {
    if (url === "/api/workspace")
      return { runs: [], models: [], encoder_cached: true };
    if (url === "/api/datasets") return { ...dataset, summary: null };
    if (url.endsWith("/validate")) {
      assert.equal(payload.text, "message");
      assert.equal(payload.label, "category");
      return dataset;
    }
    if (url === "/api/runs") {
      assert.equal(payload.features, undefined);
      return queued;
    }
    if (url === "/api/runs/run-1")
      return ++polls === 1
        ? { ...queued, status: "running", phase: "validation", progress: 65 }
        : { ...queued, status: "succeeded", phase: "completed", progress: 100 };
    if (url.endsWith("/report")) return report;
    if (url.endsWith("/predict"))
      return {
        predictions: payload.texts.map((text) => ({
          text,
          label: "billing",
          probabilities: { billing: 0.8, shipping: 0.1, technical: 0.1 },
        })),
      };
    throw new Error(url);
  });
  try {
    await waitFor(() => ui.document.querySelector(".text-dataset-panel"));
    ui.button("Import file").click();
    await waitFor(() => ui.document.querySelector(".drop-zone"));
    assert.equal(ui.document.querySelector(".sidebar"), null);
    assert.match(ui.document.querySelector("h1").textContent, /Train your own classifier/);
    assert.equal(
      ui.document.querySelectorAll('.topbar nav[aria-label="Main navigation"]')
        .length,
      1,
    );
    const file = {
      name: "tickets.csv",
      size: 80,
      text: async () => "message,category\nInvoice,billing",
    };
    const input = ui.document.querySelector("input[type=file]");
    Object.defineProperty(input, "files", { value: [file] });
    input.dispatchEvent(new ui.dom.window.Event("change", { bubbles: true }));
    await waitFor(() => ui.document.querySelector(".mapping-grid"));
    ui.input('select[aria-label="Text column"]', "message");
    ui.input('select[aria-label="Label column"]', "category");
    ui.button("Validate dataset").click();
    await waitFor(() => ui.document.querySelector(".ready-note"));
    ui.button("Continue to training").click();
    await waitFor(() => ui.document.querySelector(".training-summary"));
    assert.doesNotMatch(ui.document.body.textContent, /ModernBERT|TF-IDF/);
    ui.button("Train classifier").click();
    await waitFor(() => ui.document.querySelector("[role=progressbar]"));
    await waitFor(
      () => ui.document.querySelector(".result-metrics"),
      "Training completion did not open results",
    );
    assert.match(
      ui.document.querySelector(".metric-card").textContent,
      /100\.0%/,
    );
    ui.button("By text").click();
    await waitFor(() =>
      ui.document.querySelector(".metric-card").textContent.includes("50.0%"),
    );
    ui.button("Batch").click();
    ui.input("#prediction-text", "Send my invoice\nAnother payment question");
    await waitFor(() => !ui.button("Classify texts").disabled);
    ui.button("Classify texts").click();
    await waitFor(
      () => ui.document.querySelectorAll(".prediction-result").length === 2,
    );
    assert.equal(
      ui.calls.find((call) => call.url.endsWith("/predict")).payload.texts
        .length,
      2,
    );
    assert.ok(ui.document.querySelector('a[href="/api/models/run-1/download?format=python"]'));
    assert.match(ui.document.querySelector(".developer-panel").textContent, /Create API key/);
    ui.button("ONNX bundle").click();
    await waitFor(() => ui.document.querySelector('a[href="/api/models/run-1/download?format=onnx"]'));
    assert.match(ui.document.querySelector(".developer-panel").textContent, /from classifier import Classifier/);
    assert.ok([...ui.document.querySelectorAll(".code-block code")].some(code => code.textContent === "python -m pip install -r requirements.txt\npython predict.py"));
  } finally {
    ui.dom.window.close();
  }
});

test("validation errors are readable and examples can be retried", async () => {
  let attempts = 0;
  const ui = setup(async (url) =>
    url === "/api/workspace"
      ? { runs: [], models: [] }
      : ++attempts === 1
        ? { error: "Not enough independent groups for shipping" }
        : dataset,
  );
  try {
    await waitFor(() => ui.document.querySelector(".example-card"));
    ui.button("Support tickets").click();
    await waitFor(() => ui.document.querySelector("[role=alert]"));
    assert.match(
      ui.document.querySelector("[role=alert]").textContent,
      /Not enough independent groups/,
    );
    ui.button("Support tickets").click();
    await waitFor(() => ui.document.querySelector(".ready-note"));
    assert.equal(ui.document.querySelector("[role=alert]"), null);
  } finally {
    ui.dom.window.close();
  }
});

test("late dataset responses do not overwrite a new classifier", async () => {
  let resolve;
  const pending = new Promise((done) => {
    resolve = done;
  });
  const ui = setup(async (url) =>
    url === "/api/workspace" ? { runs: [], models: [] } : pending,
  );
  try {
    await waitFor(() => ui.document.querySelector(".example-card"));
    ui.button("Support tickets").click();
    await waitFor(() =>
      ui.calls.some((call) => call.url.includes("/examples/")),
    );
    ui.button("New classifier").click();
    resolve(dataset);
    await new Promise((done) => setTimeout(done, 80));
    assert.equal(ui.document.querySelector(".ready-note"), null);
    assert.equal(ui.document.querySelector("#project-name").value, "");
  } finally {
    ui.dom.window.close();
  }
});

test("saved classifiers reopen from the library and display escaped label text", async () => {
  const unsafe = "<img src=x onerror=alert(1)>";
  const savedReport = {
    ...report,
    seed_metrics: {
      ...metrics,
      per_class: { [unsafe]: metrics.per_class.billing },
    },
  };
  const ui = setup(async (url) =>
    url === "/api/workspace"
      ? {
          runs: [
            {
              ...queued,
              status: "succeeded",
              result: { metrics, labels: classes },
            },
          ],
          models: [],
        }
      : savedReport,
  );
  try {
    await waitFor(
      () => ui.document.querySelector(".nav-count")?.textContent === "1",
    );
    ui.button("Your classifiers").click();
    await waitFor(() => ui.document.querySelector(".model-card"));
    assert.equal(
      ui.button("Your classifiers").getAttribute("aria-current"),
      "page",
    );
    ui.document.querySelector(".model-card").click();
    await waitFor(() => ui.document.querySelector(".performance-table"));
    assert.ok(
      ui.document
        .querySelector(".performance-table")
        .textContent.includes(unsafe),
    );
    assert.equal(ui.document.querySelector(".performance-table img"), null);
  } finally {
    ui.dom.window.close();
  }
});


test("API reference is reachable and documents authentication, errors, and exports", async () => {
  const ui = setup(async url => url === "/api/workspace" ? { runs: [], models: [] } : report);
  try {
    await waitFor(() => ui.document.querySelector('a[href="/api-reference"]'));
    ui.document.querySelector('a[href="/api-reference"]').click();
    await waitFor(() => ui.document.querySelector(".api-reference"));
    assert.equal(ui.dom.window.location.pathname, "/api-reference");
    assert.match(ui.document.body.textContent, /Authorization: Bearer/);
    assert.match(ui.document.body.textContent, /Retry-After/);
    assert.match(ui.document.body.textContent, /POST.*\/v1\/systemone/);
    assert.match(ui.document.body.textContent, /Instructions and descriptions document that task/);
    assert.doesNotMatch(ui.document.body.textContent, /Jev|TypeSafe/);
    assert.ok(ui.document.querySelector('a[href="/v1/openapi.json"]'));
    assert.doesNotMatch(ui.document.body.textContent, /ModernBERT|TF-IDF/);
  } finally { ui.dom.window.close(); }
});


test("classifier keys are shown once and can be revoked from the UI", async () => {
  const key = { id: "key-1", name: "My application", prefix: "ec_test_pre", key: "ec_test_private_key_that_is_only_shown_once", request_count: 0 };
  const ui = setup(async (url, payload, options) => {
    if (url === "/api/workspace") return { runs: [{ ...queued, status: "succeeded", result: { metrics, labels: classes } }], models: [] };
    if (url.endsWith("/report")) return report;
    if (url.endsWith("/keys") && payload) { assert.equal(payload.name, "My application"); return key; }
    if (url.endsWith("/keys/key-1")) { assert.equal(options.method, "DELETE"); return {}; }
    throw new Error(url);
  });
  try {
    await waitFor(() => ui.document.querySelector(".nav-count")?.textContent === "1");
    ui.button("Your classifiers").click();
    await waitFor(() => ui.document.querySelector(".model-card"));
    ui.document.querySelector(".model-card").click();
    await waitFor(() => ui.document.querySelector(".developer-panel"));
    ui.button("Create API key").click();
    await waitFor(() => ui.document.querySelector(".new-key"));
    assert.match(ui.document.querySelector(".new-key").textContent, /ec_test_private_key/);
    ui.button("I’ve saved it").click();
    await waitFor(() => !ui.document.querySelector(".new-key"));
    assert.ok(!ui.document.body.textContent.includes(key.key));
    ui.button("Revoke").click();
    await waitFor(() => ui.document.querySelector(".key-list").textContent.includes("Revoked"));
  } finally { ui.dom.window.close(); }
});


test("homepage explains the product, has tiered pricing, and opens Studio", async () => {
  const ui = setup(async url => {
    if (url === "/api/plans") return { plans: [
      { id: "free", name: "Free", monthly_price_usd: 0, sample_limit: 20, description: "Start small", available: true },
      { id: "pro", name: "Pro", monthly_price_usd: 19, sample_limit: 2000, description: "Grow", available: false },
      { id: "business", name: "Business", monthly_price_usd: 79, sample_limit: 20000, description: "Build more", available: false },
    ] };
    if (url === "/api/workspace") return { runs: [], models: [], plan: { id: "free", name: "Free", sample_limit: 20 } };
    throw new Error(url);
  }, "/");
  try {
    await waitFor(() => ui.document.querySelector(".home-hero"));
    assert.match(ui.document.querySelector("h1").textContent, /Text and image classifiers/);
    assert.equal(ui.document.querySelectorAll(".home-price-card").length, 3);
    assert.match(ui.document.querySelector(".home-price-card").textContent, /20 samples per dataset/);
    assert.equal(ui.document.querySelectorAll(".home-price-card button:disabled").length, 2);
    assert.ok(!ui.calls.some(call => call.url === "/api/session"));
    await waitFor(() => ui.document.title.includes("sortfish"));
    ui.document.querySelector('button[aria-label="Try shipping example"]').click();
    await waitFor(() => ui.document.querySelector(".home-example-result strong").textContent.includes("Shipping"));
    ui.button("Fish photos").click();
    await waitFor(() => ui.document.querySelector('button[aria-label="Try clownfish example"]'));
    ui.document.querySelector('button[aria-label="Try clownfish example"]').click();
    await waitFor(() => ui.document.querySelector(".home-example-result strong").textContent.includes("Clownfish"));
    assert.equal(ui.document.querySelector(".home-example-photo").getAttribute("src"), "/example-images/clownfish-1.jpg");
    ui.document.querySelector('.home-hero a[href="/studio"]').click();
    await waitFor(() => ui.document.querySelector(".text-dataset-panel"));
    assert.equal(ui.dom.window.location.pathname, "/studio");
    assert.match(ui.document.querySelector(".plan-banner").textContent, /Free plan.*20 samples per dataset/);
    assert.ok(ui.document.querySelector('a[href="/#pricing"]'));
  } finally { ui.dom.window.close(); }
});


test("Studio explains oversized uploads and keeps the user at the upload step", async () => {
  const ui = setup(async url => url === "/api/workspace"
    ? { runs: [], models: [], plan: { id: "free", name: "Free", sample_limit: 20 } }
    : { error: "Free allows up to 20 samples per dataset. This dataset has 21 samples. Compare plans for larger datasets." });
  try {
    await waitFor(() => ui.document.querySelector(".text-dataset-panel"));
    ui.button("Import file").click();
    await waitFor(() => ui.document.querySelector(".drop-zone"));
    const field = ui.document.querySelector('input[type="file"]');
    Object.defineProperty(field, "files", { value: [{ name: "large.csv", size: 200, text: async () => "text,label\nToo many rows,example" }] });
    field.dispatchEvent(new ui.dom.window.Event("change", { bubbles: true }));
    await waitFor(() => ui.document.querySelector("[role=alert]"));
    assert.match(ui.document.querySelector("[role=alert]").textContent, /21 samples/);
    assert.ok(!ui.document.querySelector(".mapping-grid"));
    assert.ok(ui.document.querySelector('a[href="/#pricing"]'));
    const banking = [...ui.document.querySelectorAll(".example-card")].find(card => card.textContent.includes("Banking SMS"));
    assert.equal(banking.disabled, true);
  } finally { ui.dom.window.close(); }
});

test("image labels, multipart upload, training, image playground, and applicable examples", async () => {
  const imageDataset = {
    ...dataset, input_type: "image", name: "Photo sorting", columns: [],
    preview: [{ id: "image-1", label: "Red", url: "/api/datasets/dataset-1/images/image-1" }],
    summary: { ...summary, messages: 10, seed_groups: 10, labels: ["Red", "Blue"], messages_by_label: { Red: 5, Blue: 5 }, mapping: {} },
  };
  const imageRun = { ...queued, name: "Photo sorting", settings: { input_type: "image", offline: true } };
  const imageReport = { ...report, input_type: "image" };
  const ui = setup(async (url, payload) => {
    if (url === "/api/workspace") return { runs: [], models: [], image_encoder_cached: true };
    if (url === "/api/datasets/images") {
      assert.equal(payload.getAll("images").length, 10);
      assert.equal(payload.get("name"), "Photo sorting");
      assert.deepEqual(JSON.parse(payload.get("manifest")).map(row => row.label), [...Array(5).fill("Red"), ...Array(5).fill("Blue")]);
      return imageDataset;
    }
    if (url === "/api/runs") return imageRun;
    if (url === "/api/runs/run-1") return { ...imageRun, status: "succeeded" };
    if (url.endsWith("/report")) return imageReport;
    if (url.endsWith("/predict")) {
      assert.equal(payload.getAll("images").length, 1);
      return { predictions: [{ image_index: 0, label: "Red", probabilities: { Red: 0.8, Blue: 0.2 } }] };
    }
    throw new Error(url);
  });
  try {
    await waitFor(() => ui.document.querySelector(".text-dataset-panel"));
    ui.button("Image classification").click();
    await waitFor(() => ui.document.querySelector(".image-dataset-panel"));
    assert.equal(ui.document.querySelectorAll(".image-label-card").length, 2);
    assert.match(ui.document.querySelector(".image-labels legend").textContent, /minimum 2/);
    ui.input("#project-name", "Photo sorting");
    ui.input('input[aria-label="Label 1 name"]', "Red");
    ui.input('input[aria-label="Label 2 name"]', "Blue");
    for (let label = 0; label < 2; label++) {
      const field = ui.document.querySelectorAll('.image-label-card input[type="file"]')[label];
      const files = Array.from({ length: 5 }, (_, i) => new ui.dom.window.File([`fixture-${i}`], `photo-${label}-${i}.png`, { type: "image/png" }));
      Object.defineProperty(field, "files", { value: files });
      field.dispatchEvent(new ui.dom.window.Event("change", { bubbles: true }));
      await waitFor(() => ui.document.querySelectorAll(".image-example").length === (label + 1) * 5);
    }
    ui.button("Validate image dataset").click();
    await waitFor(() => ui.document.querySelector(".ready-note"));
    assert.match(ui.document.body.textContent, /exact crop/);
    ui.button("Continue to training").click();
    await waitFor(() => ui.document.querySelector(".training-summary"));
    ui.button("Train classifier").click();
    await waitFor(() => ui.document.querySelector('[aria-label="Image playground"]'));
    assert.equal(ui.document.querySelector("#prediction-text"), null);
    const prediction = ui.document.querySelector('.playground-panel input[type="file"]');
    Object.defineProperty(prediction, "files", { value: [new ui.dom.window.File(["fixture"], "new.png", { type: "image/png" })] });
    prediction.dispatchEvent(new ui.dom.window.Event("change", { bubbles: true }));
    await waitFor(() => !ui.button("Classify images").disabled);
    ui.button("Classify images").click();
    await waitFor(() => ui.document.querySelector(".prediction-result"));
    assert.match(ui.document.querySelector(".prediction-label").textContent, /Red/);
    assert.match(ui.document.querySelector(".developer-panel").textContent, /images=@image.jpg/);
    assert.match(ui.document.querySelector(".developer-panel").textContent, /path\/to\/image.jpg/);
    assert.doesNotMatch(ui.document.body.textContent, /dinov2|DINO|foundation|Single text/);
  } finally { ui.dom.window.close(); }
});

test("API examples default existing saved classifiers to text after viewing image examples", async () => {
  const ui = setup(async url => url === "/api/workspace"
    ? { runs: [{ ...queued, status: "succeeded", result: { metrics, labels: classes } }], models: [] }
    : report, "/api-reference");
  try {
    await waitFor(() => ui.document.querySelectorAll('.api-reference select').length === 2);
    const selects = ui.document.querySelectorAll('.api-reference select');
    const example = [...ui.document.querySelectorAll('.api-reference select')].find(field => [...field.options].some(option => option.value === "image"));
    Object.getOwnPropertyDescriptor(Object.getPrototypeOf(example), "value").set.call(example, "image");
    example.dispatchEvent(new ui.dom.window.Event("change", { bubbles: true }));
    await waitFor(() => ui.document.querySelector('#quickstart code').textContent.includes("images=@"));
    Object.getOwnPropertyDescriptor(Object.getPrototypeOf(selects[0]), "value").set.call(selects[0], "run-1");
    selects[0].dispatchEvent(new ui.dom.window.Event("change", { bubbles: true }));
    await waitFor(() => ui.document.querySelector('#quickstart code').textContent.includes("/v1/systemone"));
    assert.ok(!ui.document.querySelector('#quickstart code').textContent.includes("images=@"));
  } finally { ui.dom.window.close(); }
});

test("manual text uses the same class editor, validates samples, and continues to training", async () => {
  const manual = {
    ...dataset, input_type: "text", filename: "manual-examples.csv", name: "Manual routing", columns: ["text", "label", "group_id"],
    preview: [{ text: 'A comma, a "quote"\nand a newline', label: "billing" }],
    summary: { ...summary, messages: 6, seed_groups: 6, labels: ["billing", "shipping"], messages_by_label: { billing: 3, shipping: 3 }, mapping: { text: "text", label: "label", group_id: "group_id" } },
  };
  const ui = setup(async (url, payload) => {
    if (url === "/api/workspace") return { runs: [], models: [] };
    if (url === "/api/datasets/text") {
      assert.equal(payload.name, "Manual routing");
      assert.equal(payload.examples.length, 6);
      assert.equal(payload.examples[0].text, 'A comma, a "quote"\nand a newline');
      assert.deepEqual(payload.examples.map(row => row.label), ["billing", "billing", "billing", "shipping", "shipping", "shipping"]);
      return manual;
    }
    throw new Error(url);
  });
  try {
    await waitFor(() => ui.document.querySelector(".text-dataset-panel"));
    assert.equal(ui.button("Add examples").getAttribute("aria-pressed"), "true");
    assert.equal(ui.document.querySelectorAll(".class-card").length, 2);
    ui.input("#project-name", "Manual routing");
    ui.input('[aria-label="Label 1 name"]', "billing");
    ui.input('[aria-label="Label 2 name"]', "shipping");
    for (let index = 0; index < 6; index++) {
      ui.button(`Add text sample for ${index < 3 ? "billing" : "shipping"}`).click();
      await waitFor(() => ui.document.querySelectorAll(".text-example").length === index + 1);
      ui.input(`[aria-label="Text sample ${index + 1}"]`, index === 0 ? 'A comma, a "quote"\nand a newline' : `Independent example ${index}`);
    }
    ui.button("Validate text dataset").click();
    await waitFor(() => ui.document.querySelector(".ready-note"));
    assert.equal(ui.document.querySelector(".mapping-grid"), null);
    assert.match(ui.document.querySelector(".preview-table").textContent, /a newline/);
    ui.input('[aria-label="Text sample 1"]', "Changed after validation");
    await waitFor(() => !ui.document.querySelector(".ready-note"));
    assert.ok(ui.button("Continue to training").disabled);
  } finally { ui.dom.window.close(); }
});

test("text and image imports share the entry controls and ZIP validation shows image previews", async () => {
  const imported = {
    ...dataset, input_type: "image", name: "Photos", columns: [],
    preview: [{ id: "image-1", label: "cat", url: "/api/datasets/dataset-1/images/image-1" }],
    summary: { ...summary, labels: ["cat", "dog"], mapping: {} },
  };
  const ui = setup(async (url, payload) => {
    if (url === "/api/workspace") return { runs: [], models: [] };
    if (url === "/api/datasets/images/zip") {
      assert.equal(payload.get("archive").name, "Photos.zip");
      assert.equal(payload.get("name"), "Photos");
      assert.equal(payload.getAll("images").length, 0);
      return imported;
    }
    throw new Error(url);
  });
  try {
    await waitFor(() => ui.document.querySelector(".text-dataset-panel"));
    ui.button("Import file").click();
    await waitFor(() => ui.document.querySelector('[aria-label="Upload CSV file"]'));
    ui.button("Image classification").click();
    await waitFor(() => ui.document.querySelector('[aria-label="Upload ZIP file"]'));
    assert.equal(ui.button("Import file").getAttribute("aria-pressed"), "true");
    const zipInstructions = ui.document.querySelector(".image-dataset-panel").textContent;
    assert.match(zipInstructions, /one folder per label/);
    assert.match(zipInstructions, /filename,label.*group_id/);
    const field = ui.document.querySelector('[aria-label="Upload ZIP file"]');
    Object.defineProperty(field, "files", { value: [new ui.dom.window.File(["ZIP fixture"], "Photos.zip", { type: "application/zip" })] });
    field.dispatchEvent(new ui.dom.window.Event("change", { bubbles: true }));
    await waitFor(() => !ui.button("Validate ZIP dataset").disabled);
    ui.button("Validate ZIP dataset").click();
    await waitFor(() => ui.document.querySelector(".ready-note"));
    assert.ok(ui.document.querySelector('img[src="/api/datasets/dataset-1/images/image-1"]'));
    ui.button("Continue to training").click();
    await waitFor(() => ui.document.querySelector(".training-summary"));
  } finally { ui.dom.window.close(); }
});


test("Studio offers an optional training tutorial without loading or training automatically", async () => {
  const ui = setup(async url => {
    if (url === '/api/workspace') return { runs: [], models: [] };
    throw new Error(url);
  });
  try {
    await waitFor(() => ui.document.querySelector('.tutorial-welcome'));
    assert.match(ui.document.querySelector('.tutorial-welcome').textContent, /same steps with your own text or images/);
    assert.equal(ui.document.querySelectorAll('.tutorial-choice').length, 2);
    assert.ok(!ui.document.querySelector('.ready-example'));
    assert.ok(!ui.calls.some(call => call.url.includes('/examples/') || call.url === '/api/runs'));
    ui.button('Skip tutorial').click();
    await waitFor(() => !ui.document.querySelector('.tutorial-welcome'));
    assert.equal(ui.dom.window.localStorage.getItem('sortfish.studioTutorial.dismissed'), 'true');
    ui.button('Training tutorial').click();
    await waitFor(() => ui.document.querySelector('.tutorial-welcome'));
  } finally { ui.dom.window.close(); }
});

for (const inputType of ['text', 'image']) test(`${inputType} tutorial validates, trains a new classifier, evaluates, and finishes`, async () => {
  const image = inputType === 'image';
  const demo = { ...dataset, input_type: inputType, name: image ? 'Fish types' : 'Fish care messages', ...(image ? { columns: [], preview: [{ id: 'image-1', label: 'goldfish', url: '/api/datasets/dataset-1/images/image-1' }], summary: { ...summary, mapping: {} } } : {}) };
  const tutorialRun = { ...queued, settings: { ...queued.settings, input_type: inputType } };
  let validated = false;
  const ui = setup(async (url, payload) => {
    if (url === '/api/workspace') return { runs: [], models: [], encoder_cached: true, image_encoder_cached: true };
    if (url === `/api/examples/fish-${image ? 'images' : 'text'}`) return demo;
    if (url === '/api/datasets/dataset-1/validate') { validated = true; return demo; }
    if (url === '/api/runs') { assert.equal(validated, true); assert.equal(payload.dataset_id, demo.id); return tutorialRun; }
    if (url === '/api/runs/run-1') return { ...tutorialRun, status: 'succeeded', progress: 100 };
    if (url === '/api/models/run-1/report') return { ...report, input_type: inputType };
    if (url === '/api/models/run-1/predict') return { predictions: image ? [{ image_index: 0, label: 'goldfish', probabilities: { goldfish: .8, clownfish: .2 } }] : [{ text: payload.texts[0], label: 'feeding', probabilities: { feeding: .8, tank_setup: .1, water_quality: .1 } }] };
    throw new Error(url);
  });
  try {
    await waitFor(() => ui.document.querySelector('.tutorial-welcome'));
    ui.button(image ? 'Start image tutorial' : 'Start text tutorial').click();
    await waitFor(() => ui.document.querySelector('.tutorial-guide') && ui.document.querySelector('#project-name')?.value === demo.name);
    assert.ok(!ui.calls.some(call => call.url === '/api/runs' || call.url.includes('/report')));
    assert.equal(ui.document.querySelector('.ready-note'), null);
    ui.button('Validate example dataset').click();
    await waitFor(() => ui.document.querySelector('.ready-note'));
    ui.button('Continue tutorial').click();
    await waitFor(() => ui.document.querySelector('.training-summary'));
    ui.button('Train classifier').click();
    await waitFor(() => ui.document.querySelector('.results-toolbar'));
    assert.match(ui.document.querySelector('.tutorial-guide h2').textContent, /Check how well it learned/);
    if (!image) assert.match(ui.document.querySelector('.developer-panel .code-block code').textContent, /Which pellets/);
    ui.button('Try your classifier').click();
    await waitFor(() => ui.document.querySelector('.tutorial-guide h2').textContent.includes('Try a prediction'));
    if (image) {
      assert.ok(ui.button('Use goldfish sample'));
      const field = ui.document.querySelector('.playground-panel input[type=file]');
      Object.defineProperty(field, 'files', { value: [new ui.dom.window.File(['sample'], 'my-photo.jpg', { type: 'image/jpeg' })] });
      field.dispatchEvent(new ui.dom.window.Event('change', { bubbles: true }));
      await waitFor(() => !ui.button('Classify images').disabled);
      ui.button('Classify images').click();
    } else {
      ui.button('Use sample text').click();
      await waitFor(() => ui.document.querySelector('#prediction-text').value.includes('pellets'));
      ui.button('Classify text').click();
    }
    await waitFor(() => ui.document.querySelector('.prediction-result'));
    assert.match(ui.document.querySelector('.tutorial-guide h2').textContent, /trained and tried/);
    ui.button('Finish tutorial').click();
    await waitFor(() => !ui.document.querySelector('.tutorial-guide'));
    assert.ok(ui.document.querySelector('.results-toolbar'));
    assert.equal(ui.dom.window.localStorage.getItem('sortfish.studioTutorial.dismissed'), 'true');
  } finally { ui.dom.window.close(); }
});

test('tutorial example responses cannot overwrite a new classifier after exit', async () => {
  let release;
  const ui = setup(async url => {
    if (url === '/api/workspace') return { runs: [], models: [] };
    if (url === '/api/examples/fish-images') return new Promise(resolve => { release = resolve; });
    throw new Error(url);
  });
  try {
    await waitFor(() => ui.document.querySelector('.tutorial-welcome'));
    ui.button('Start image tutorial').click();
    await waitFor(() => release);
    ui.button('New classifier').click();
    release({ ...dataset, input_type: 'image', name: 'Late tutorial' });
    await new Promise(resolve => setTimeout(resolve, 100));
    assert.equal(ui.document.querySelector('.tutorial-guide'), null);
    assert.equal(ui.document.querySelector('#project-name').value, '');
    assert.ok(!ui.document.querySelector('.ready-note'));
  } finally { ui.dom.window.close(); }
});

test("account signup validates credentials, opens Studio, and clears private drafts on sign out", async () => {
  const ui = setup(async (url, payload) => {
    if (url === "/api/auth/signup") {
      assert.deepEqual(payload, { email: "person@example.com", password: "placeholder-account-password" });
      return { authenticated: true, user: { id: "person-1", email: payload.email } };
    }
    if (url === "/api/workspace") return { runs: [], models: [], user: { email: "person@example.com" } };
    if (url === "/api/auth/logout") return { ok: true };
    if (url === "/api/auth/login") return { authenticated: true, user: { id: "person-2", email: payload.email } };
    throw new Error(url);
  }, "/studio", { required: true, authenticated: false });
  try {
    await waitFor(() => ui.document.querySelector("h1")?.textContent === "Welcome back.");
    assert.equal(ui.document.querySelector('input[type="email"]').autocomplete, "email");
    ui.button("Create an account").click();
    await waitFor(() => ui.document.querySelector("h1")?.textContent === "Create your account.");
    assert.equal(ui.document.querySelector("#account-password").minLength, 12);
    assert.equal(ui.document.querySelector("#account-password").autocomplete, "new-password");
    ui.input("#account-email", "person@example.com");
    ui.input("#account-password", "placeholder-account-password");
    ui.document.querySelector("form").dispatchEvent(new ui.dom.window.Event("submit", { bubbles: true, cancelable: true }));
    await waitFor(() => ui.document.querySelector(".text-dataset-panel"));
    assert.equal(ui.document.querySelector(".avatar").textContent, "P");
    assert.equal(ui.document.querySelector(".avatar").getAttribute("aria-label"), "Signed in as person@example.com");
    ui.input("#project-name", "Private draft");
    ui.button("Sign out").click();
    await waitFor(() => ui.document.querySelector("h1")?.textContent === "Welcome back.");
    ui.input("#account-email", "other@example.com");
    ui.input("#account-password", "placeholder-other-password");
    ui.document.querySelector("form").dispatchEvent(new ui.dom.window.Event("submit", { bubbles: true, cancelable: true }));
    await waitFor(() => ui.document.querySelector(".text-dataset-panel"));
    assert.equal(ui.document.querySelector(".avatar").textContent, "O");
    assert.equal(ui.document.querySelector(".avatar").getAttribute("aria-label"), "Signed in as other@example.com");
    assert.equal(ui.document.querySelector("#project-name").value, "");
    assert.ok(!ui.document.body.textContent.includes("Private draft"));
  } finally { ui.dom.window.close(); }
});

test("invalid account login stays on the form and shows the backend error", async () => {
  const ui = setup(async url => {
    if (url === "/api/auth/login") return { error: "Invalid email or password", status: 401 };
    throw new Error(url);
  }, "/studio", { required: true, authenticated: false });
  try {
    await waitFor(() => ui.document.querySelector("#account-email"));
    ui.input("#account-email", "person@example.com");
    ui.input("#account-password", "placeholder-wrong-password");
    ui.document.querySelector("form").dispatchEvent(new ui.dom.window.Event("submit", { bubbles: true, cancelable: true }));
    await waitFor(() => ui.document.querySelector('[role="alert"]'));
    assert.equal(ui.document.querySelector('[role="alert"]').textContent, "Invalid email or password");
    assert.equal(ui.document.querySelector("h1").textContent, "Welcome back.");
    assert.ok(!ui.calls.some(call => call.url === "/api/workspace"));
  } finally { ui.dom.window.close(); }
});

test("operator login remains available when configured", async () => {
  const ui = setup(async (url, payload) => {
    if (url === "/api/session") {
      assert.deepEqual(payload, { token: "placeholder-operator-token" });
      return { authenticated: true, admin: true };
    }
    if (url === "/api/workspace") return { runs: [], models: [], admin: true };
    throw new Error(url);
  }, "/studio", { required: true, authenticated: false, admin_login_available: true });
  try {
    await waitFor(() => ui.document.querySelector("#account-email"));
    ui.button("Administrator sign in").click();
    await waitFor(() => ui.document.querySelector("h1").textContent === "Administrator sign in.");
    ui.input('input[type="password"]', "placeholder-operator-token");
    ui.document.querySelector("form").dispatchEvent(new ui.dom.window.Event("submit", { bubbles: true, cancelable: true }));
    await waitFor(() => ui.document.querySelector(".text-dataset-panel"));
    await waitFor(() => ui.document.querySelector(".workspace-identity").textContent.includes("Administrator"));
    assert.equal(ui.document.querySelector(".avatar").textContent, "AD");
  } finally { ui.dom.window.close(); }
});

test("public API reference shows a sign-in link without an account avatar or private navigation", async () => {
  const ui = setup(async url => { throw new Error(`Unexpected private request: ${url}`); }, "/api-reference", { required: true, authenticated: false });
  try {
    await waitFor(() => ui.document.querySelector('.workspace-identity a[href="/studio"]'));
    assert.equal(ui.document.querySelector(".avatar"), null);
    assert.equal(ui.document.querySelector(".workspace-identity").textContent, "Sign in");
    assert.equal(ui.document.querySelector(".nav-count"), null);
    assert.ok(!ui.document.querySelector(".topbar").textContent.includes("Your classifiers"));
    assert.ok(!ui.document.querySelector(".topbar").textContent.includes("New classifier"));
    assert.match(ui.document.querySelector(".workspace-breadcrumb").textContent, /Documentation/);
    assert.ok(!ui.calls.some(call => call.url === "/api/workspace"));
    assert.ok(ui.document.querySelector(".api-reference"));
  } finally { ui.dom.window.close(); }
});

test("restored account identity comes from the session before workspace data loads", async () => {
  let releaseWorkspace;
  const waiting = new Promise(resolve => { releaseWorkspace = resolve; });
  const ui = setup(async () => waiting, "/api-reference", {
    required: true, authenticated: true, user: { email: "jane.doe+studio@example.com" },
  });
  try {
    await waitFor(() => ui.document.querySelector(".avatar"));
    assert.equal(ui.document.querySelector(".avatar").textContent, "JD");
    assert.equal(ui.document.querySelector(".avatar").title, "jane.doe+studio@example.com");
    releaseWorkspace({ runs: [], models: [] });
    ui.button("Your classifiers").click();
    await waitFor(() => ui.document.querySelector('[aria-label="No classifiers yet"]'));
    assert.equal(ui.document.querySelector(".nav-count").textContent, "0");
    assert.equal(ui.document.querySelectorAll(".model-card").length, 0);
    assert.ok(!ui.document.body.textContent.includes("Credit & debit SMS"));
    ui.button("Open Builder").click();
    await waitFor(() => ui.document.querySelector(".text-dataset-panel"));
  } finally { releaseWorkspace({ runs: [], models: [] }); ui.dom.window.close(); }
});
