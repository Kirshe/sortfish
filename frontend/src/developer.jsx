import React, { useEffect, useRef, useState } from "react";

export function CodeBlock({ code, language = "python" }) {
  const [copied, setCopied] = useState(false);
  return <div className="code-block"><div className="code-heading"><span>{language}</span><button type="button" onClick={async () => {
    try { await navigator.clipboard.writeText(code); setCopied(true); setTimeout(() => setCopied(false), 2000); }
    catch { setCopied(false); }
  }}>{copied ? "Copied" : "Copy"}</button></div><pre><code>{code}</code></pre></div>;
}

function samples(modelId, origin, labels, mode, exampleText) {
  const decision = mode === "Decision API";
  const sampleText = exampleText || (modelId === "fish-text" ? "Which pellets should I feed my fish?" : "Please send me an invoice.");
  const url = decision ? `${origin}/v1/systemone` : `${origin}/v1/models/${modelId}/predict`;
  const payload = decision ? {
    model: modelId,
    state: sampleText,
    questions: { decision: { type: "choice", criteria: Object.fromEntries(labels.map(label => [label, null])) } },
  } : { texts: [sampleText] };
  const serialized = JSON.stringify(payload);
  const pythonPayload = decision
    ? `{"model": ${JSON.stringify(modelId)},\n          "state": ${JSON.stringify(sampleText)},\n          "questions": {"decision": {"type": "choice",\n                                     "criteria": dict.fromkeys(${JSON.stringify(labels)})}}}`
    : `{"texts": [${JSON.stringify(sampleText)}]}`;
  return {
    cURL: `curl '${url}' \\\n  -H "Authorization: Bearer $SORTFISH_API_KEY" \\\n  -H 'Content-Type: application/json' \\\n  -d '${serialized.replaceAll("'", "'\\''")}'`,
    Python: `import os\nimport requests\n\nresponse = requests.post(\n    "${url}",\n    headers={"Authorization": f"Bearer {os.environ['SORTFISH_API_KEY']}"},\n    json=${pythonPayload},\n    timeout=60,\n)\nresponse.raise_for_status()\nprint(response.json()["${decision ? "answers" : "predictions"}"])`,
    JavaScript: `// Run on your server to keep your API key private.\nconst response = await fetch(\n  "${url}",\n  {\n    method: "POST",\n    headers: {\n      Authorization: \`Bearer \${process.env.SORTFISH_API_KEY}\`,\n      "Content-Type": "application/json",\n    },\n    body: JSON.stringify(${JSON.stringify(payload, null, 2)}),\n  },\n);\nif (!response.ok) throw new Error(await response.text());\nconsole.log((await response.json()).${decision ? "answers" : "predictions"});`,
  };
}

function imageSamples(modelId, origin) {
  const url = `${origin}/v1/models/${modelId}/predict`;
  return {
    cURL: `curl '${url}' -H "Authorization: Bearer $SORTFISH_API_KEY" -F 'images=@image.jpg'`,
    Python: `import os\nimport requests\n\nwith open("image.jpg", "rb") as image:\n    response = requests.post(\n        "${url}",\n        headers={"Authorization": f"Bearer {os.environ['SORTFISH_API_KEY']}"},\n        files=[("images", ("image.jpg", image, "image/jpeg"))],\n        timeout=60,\n    )\nresponse.raise_for_status()\nprint(response.json()["predictions"])`,
    JavaScript: `// Run on your server to keep your API key private.\nimport { readFile } from "node:fs/promises";\n\nconst form = new FormData();\nform.append("images", new Blob([await readFile("image.jpg")], { type: "image/jpeg" }), "image.jpg");\nconst response = await fetch("${url}", {\n  method: "POST",\n  headers: { Authorization: \`Bearer \${process.env.SORTFISH_API_KEY}\` },\n  body: form,\n});\nif (!response.ok) throw new Error(await response.text());\nconsole.log((await response.json()).predictions);`,
  };
}

export function ApiSamples({ modelId = "YOUR_MODEL_ID", labels = ["billing", "shipping", "technical"], inputType = "text", exampleText }) {
  const [language, setLanguage] = useState("cURL");
  const [mode, setMode] = useState("Decision API");
  const image = inputType === "image";
  const code = image ? imageSamples(modelId, window.location.origin) : samples(modelId, window.location.origin, labels, mode, exampleText);
  return <>{!image && <div className="segmented code-tabs" aria-label="API format">{["Decision API", "Batch prediction"].map(value => <button key={value} className={value === mode ? "selected" : ""} onClick={() => setMode(value)}>{value}</button>)}</div>}<div className="segmented code-tabs" aria-label="Code language">{Object.keys(code).map(value => <button key={value} className={value === language ? "selected" : ""} onClick={() => setLanguage(value)}>{value}</button>)}</div><CodeBlock code={code[language]} language={language} /><p className="muted fine-print">{image ? "Send 1–10 images as multipart files. image_index identifies each input, starting at zero. Let your HTTP client set the multipart Content-Type and boundary." : mode === "Decision API" ? "Choice criteria keys must match all your trained labels. Instructions describe the task; training defines its behavior." : "Send up to 100 texts. Results stay in input order."}</p></>;
}

export function DeveloperPanel({ model, api, post, rateLimit = 60 }) {
  const image = model.input_type === "image";
  const [keys, setKeys] = useState([]);
  const [keyName, setKeyName] = useState("My application");
  const [newKey, setNewKey] = useState(null);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const [format, setFormat] = useState("python");
  const [exporting, setExporting] = useState(false);
  const active = useRef(true);
  useEffect(() => () => { active.current = false; }, []);
  useEffect(() => {
    let active = true;
    api(`/models/${model.id}/keys`).then(data => { if (active) setKeys(current => [...current, ...data.keys.filter(key => !current.some(item => item.id === key.id))]); }).catch(e => { if (active) setError(e.message); });
    return () => { active = false; };
  }, [model.id]);
  async function createKey(event) {
    event.preventDefault(); setBusy(true); setError("");
    try { const key = await post(`/models/${model.id}/keys`, { name: keyName }); setNewKey(key.key); const { key: secret, ...metadata } = key; setKeys(current => [metadata, ...current]); }
    catch (e) { setError(e.message); }
    finally { setBusy(false); }
  }
  async function revokeKey(key) {
    setBusy(true); setError("");
    try {
      const response = await fetch(`/api/models/${model.id}/keys/${key.id}`, { method: "DELETE" });
      if (!response.ok) throw new Error((await response.json()).detail || "Could not revoke key");
      setKeys(current => current.map(item => item.id === key.id ? { ...item, revoked_at: new Date().toISOString() } : item));
      if (newKey?.startsWith(key.prefix)) setNewKey(null);
    } catch (e) { setError(e.message); }
    finally { setBusy(false); }
  }
  async function download(event) {
    event.preventDefault(); setExporting(true); setError("");
    try {
      let job = await post(`/models/${model.id}/exports`, { format });
      while (job.status === "preparing" && active.current) {
        await new Promise(resolve => setTimeout(resolve, 1000));
        if (!active.current) return;
        job = await api(`/exports/${job.id}`);
      }
      if (!active.current) return;
      if (job.status !== "ready") throw new Error(job.error || "Could not prepare export");
      const anchor = document.createElement("a");
      anchor.href = job.download_url; anchor.download = `${model.id}-${format}.zip`;
      document.body.append(anchor); anchor.click(); anchor.remove();
    } catch (e) { setError(e.message); }
    finally { setExporting(false); }
  }
  return <section className="developer-panel panel" aria-label="Use your classifier">
    <div className="panel-heading"><div><div className="eyebrow">BUILD WITH IT</div><h2>Connect your decision model</h2><p>Get structured answers through the API, or run your model in your own application.</p></div><a href="/api-reference" className="text-link">API reference ↗</a></div>
    {error && <p className="inline-error" role="alert">{error}</p>}
    <div className="developer-grid"><div className="developer-section">
      <h3>Call the API</h3><p>Each key can call this classifier only. Keys are shown once and can be revoked at any time.</p>
      <label className="field-label">Classifier ID<input className="text-input mono" readOnly value={model.id} /></label>
      <form className="key-form" onSubmit={createKey}><label className="field-label" htmlFor="api-key-name">Key name<input id="api-key-name" className="text-input" value={keyName} onChange={event => setKeyName(event.target.value)} maxLength={80} required /></label><button className="button primary small" disabled={busy || !keyName.trim()}>{busy ? "Working…" : "Create API key"}</button></form>
      {newKey && <div className="new-key" role="status"><strong>Save your key now. It won’t be shown again.</strong><CodeBlock code={newKey} language="API key" /><button className="text-link" onClick={() => setNewKey(null)}>I’ve saved it · Hide key</button></div>}
      {keys.length > 0 && <ul className="key-list">{keys.map(key => <li key={key.id}><div><strong>{key.name}</strong><small>{key.prefix}… · {key.revoked_at ? "Revoked" : `${key.request_count || 0} requests`}</small></div>{!key.revoked_at && <button className="text-link revoke-key" disabled={busy} onClick={() => revokeKey(key)}>Revoke</button>}</li>)}</ul>}
      <p className="muted fine-print">Keep keys on your server. {image ? "Up to 10 images per request" : "Up to 100 questions or 100 batch texts per request"} · {rateLimit} requests per key per minute.</p>
      <ApiSamples modelId={model.id} labels={model.labels || model.result?.labels} inputType={model.input_type} exampleText={model.example_text} />
    </div><div className="developer-section">
      <h3>Run it yourself</h3><p>Download all prediction weights, {image ? "image preprocessing" : "the tokenizer"}, a standalone loader, and a working example. No connection to this service is needed.</p>
      <div className="segmented code-tabs" aria-label="Export format">{[["python", "Python bundle"], ["onnx", "ONNX bundle"]].map(([value, title]) => <button key={value} className={value === format ? "selected" : ""} disabled={exporting} onClick={() => setFormat(value)}>{title}</button>)}</div>
      <p className="bundle-description">{format === "python" ? "A portable folder with standard prediction weights and a Python loader." : image ? "An ONNX graph for image encoding and classification, with image preprocessing and an ONNX Runtime loader. Prediction does not require PyTorch." : "An end-to-end ONNX graph for token inputs, with a tokenizer and an ONNX Runtime loader. Python prediction does not require PyTorch."}</p>
      <a className={`button dark small ${exporting ? "disabled" : ""}`} href={`/api/models/${model.id}/download?format=${format}`} onClick={exporting ? event => event.preventDefault() : download}>{exporting ? "Preparing download…" : `Download ${format === "python" ? "Python" : "ONNX"} bundle`}</a>
      <p className="muted fine-print">Complete bundles include prediction weights and can be several hundred MB. The first export may take a few minutes.</p>
      <CodeBlock language="shell" code={"python -m pip install -r requirements.txt\npython predict.py"} />
      <CodeBlock code={`from classifier import Classifier\n\nclassifier = Classifier("/path/to/extracted-bundle")\nresults = classifier.predict([${image ? '"/path/to/image.jpg"' : JSON.stringify(model.example_text || (model.id === "fish-text" ? "Which pellets should I feed my fish?" : "Please send me an invoice."))}])\nprint(results)`} />
    </div></div>
  </section>;
}

export function ApiReference({ models = [], rateLimit = 60 }) {
  const [modelId, setModelId] = useState(models[0]?.id || "YOUR_MODEL_ID");
  const [exampleType, setExampleType] = useState("text");
  const selectedModel = models.find(model => model.id === modelId);
  const inputType = selectedModel ? (selectedModel.input_type || selectedModel.settings?.input_type || selectedModel.result?.input_type || "text") : exampleType;
  return <div className="api-reference"><div className="page-heading"><div><div className="eyebrow">DEVELOPER DOCUMENTATION · V1</div><h1>Your labels.<br />Structured decisions<span className="accent">.</span></h1><p>Send a state and typed questions. Get decisions based on your trained labels.</p></div><a className="button secondary" href="/v1/openapi.json" download="openapi.json">Download OpenAPI</a></div>
    <div className="reference-layout"><aside className="reference-toc"><a href="#quickstart">Quickstart</a><a href="#authentication">Authentication</a><a href="#decisions">Decision API</a><a href="#predict">Batch prediction</a><a href="#models">Classifiers</a><a href="#errors">Limits & errors</a><a href="#exports">Local exports</a></aside><div className="reference-content">
      <section id="quickstart" className="panel"><h2>Make your first decision</h2><ol><li>Train a classifier in the Builder.</li><li>Open its results and create an API key under “Connect your decision model”.</li><li>Set SORTFISH_API_KEY on your server, then run a sample below.</li></ol>
        {models.length > 0 && <label className="field-label">Use a classifier<select className="text-input" value={modelId} onChange={event => setModelId(event.target.value)}><option value="YOUR_MODEL_ID">Choose a classifier</option>{models.map(model => <option value={model.id} key={model.id}>{model.name}</option>)}</select></label>}
        {!selectedModel && <label className="field-label">Example input<select value={exampleType} onChange={event => setExampleType(event.target.value)}><option value="text">Text</option><option value="image">Images</option></select></label>}
        <ApiSamples modelId={modelId} labels={selectedModel?.labels || selectedModel?.result?.labels} inputType={inputType} />
      </section>
      <section id="authentication" className="panel"><h2>Authentication</h2><p>Send your classifier’s API key with every request. Each key grants prediction and metadata access to one classifier. Sign in to Studio to manage your classifiers; use a classifier API key for these endpoints.</p><CodeBlock language="http" code="Authorization: Bearer YOUR_API_KEY" /><p>Keys are shown once at creation. Store them as server environment variables. Revoke a key from the classifier’s results page to disable it immediately. API keys do not grant training, export, or workspace access.</p></section>
      <section id="decisions" className="panel"><span className="endpoint"><b>POST</b> /v1/systemone</span><h2>Typed decisions from your examples</h2><p>Send <code>model</code> (the classifier ID or name from GET /v1/models), <code>state</code>, and a map of 1–100 named <code>questions</code>. Answers use the same names. This endpoint supports text classifiers. Use the multipart prediction endpoint for images. A text state is passed directly to the classifier. Objects and arrays use compact JSON with sorted keys and literal Unicode; train on that same representation.</p>
        <div className="table-scroll"><table><thead><tr><th>Type</th><th>Criteria</th><th>Answer</th></tr></thead><tbody><tr><td>choice</td><td>An object with every trained label as a key. Descriptions are optional.</td><td>choice, probabilities, confidence</td></tr><tr><td>noul</td><td>A binary classifier. Map true and false to the two label strings; omit criteria for true/false or yes/no labels.</td><td>noul: the probability of the true label</td></tr><tr><td>score</td><td>An array listing every trained label once, in score order (2–10 levels).</td><td>score, legend, probabilities, confidence</td></tr></tbody></table></div>
        <CodeBlock language="json · example response" code={JSON.stringify({ model: modelId, answers: { decision: { type: "choice", choice: "billing", probabilities: { billing: 0.92, shipping: 0.05, technical: 0.03 }, confidence: 0.92 } }, usage: { input_tokens: 9, output_tokens: 0 } }, null, 2)} />
        <p>Labels, scores, and token counts above are illustrative. Questions are different views of one trained task. Instructions and descriptions document that task; they do not change predictions. New tasks need separately trained classifiers. Media assets and box questions are unsupported.</p><p>Score is the probability-weighted average of the ordered levels, starting at zero. For choice and score, confidence is the largest class probability. It is uncalibrated and is not a separate reliability estimate. Evaluate any action thresholds on representative data. Usage counts the encoded state’s tokens, including special tokens, once per request. Output tokens are zero because no text is generated.</p>
      </section>
      <section id="predict" className="panel"><span className="endpoint"><b>POST</b> /v1/models/&#123;model_id&#125;/predict</span><h2>Classify text or images</h2><p>For text classifiers, send JSON with 1–100 nonempty texts. For image classifiers, send 1–10 files as repeated images fields in multipart/form-data. Results preserve input order and choose one trained label. Image results contain image_index (starting at zero), label, and probabilities; text results contain text, label, and probabilities.</p><div className="table-scroll"><table><thead><tr><th>Field</th><th>Type</th><th>Description</th></tr></thead><tbody><tr><td>model_id</td><td>string · path</td><td>The classifier ID shown on its results page.</td></tr><tr><td>texts</td><td>string[] · required</td><td>Between 1 and 100 nonempty texts for a text classifier.</td></tr><tr><td>images</td><td>file[] · multipart</td><td>Between 1 and 10 JPEG, PNG, or static WebP images for an image classifier.</td></tr></tbody></table></div>
        <CodeBlock language="json · example response" code={JSON.stringify({ model_id: modelId, request_id: "b231c8d4479c42af891a1e8a2ab2e445", predictions: [{ text: "Please send me an invoice.", label: "billing", probabilities: { billing: 0.92, shipping: 0.05, technical: 0.03 } }] }, null, 2)} /><p>Labels and scores above are illustrative. Your labels come from your dataset. Probabilities are not calibrated confidence estimates. X-Request-ID identifies a request for troubleshooting.</p>
      </section>
      <section id="models" className="panel"><h2>Classifier metadata</h2><span className="endpoint"><b>GET</b> /v1/models</span><p>Returns <code>{'{"models": […]}'}</code> containing the classifier associated with your key. Each entry includes name, description, and release_date. Its name is accepted as a key-scoped alias; use id for a stable model reference.</p><span className="endpoint"><b>GET</b> /v1/models/&#123;model_id&#125;</span><p>Returns the classifier’s ID, name, labels, readiness, input_type (text or image), batch limit, and prediction endpoint. Text classifiers include max_tokens and decision_endpoint. Image classifiers include max_image_bytes, max_image_pixels, max_request_bytes, and image_formats. A key for another classifier receives 403.</p><CodeBlock language="shell" code={`curl '${window.location.origin}/v1/models' \\\n  -H "Authorization: Bearer $SORTFISH_API_KEY"`} /></section>
      <section id="errors" className="panel"><h2>Limits & errors</h2><p>Each key allows {rateLimit} requests per minute. Authenticated requests count toward this limit, including requests with invalid input. Text request bodies allow up to 256 KB of uncompressed JSON. Image requests allow 50 MiB of uncompressed multipart data, up to 5 MiB and 16 megapixels per image. Animated and corrupt images are rejected. Images are oriented using EXIF and converted to RGB with transparency on white. Each classifier uses the image preparation chosen during training: a 224 × 224 center crop or the whole photo resized to fit and padded. Compressed bodies receive 415. Inputs exceeding the classifier’s token limit are rejected without truncation.</p><div className="table-scroll"><table><thead><tr><th>Status</th><th>Meaning</th><th>What to do</th></tr></thead><tbody>{[[401,"Missing, invalid, or revoked key","Check your Authorization header."],[403,"Key belongs to another classifier","Use a key created for this classifier."],[404,"Classifier or endpoint not found","Check the path and classifier ID."],[409,"Classifier is not ready","Wait for training to finish."],[410,"Classifier has been retired","Train a new classifier."],[413,"Request body is too large","Send a smaller batch."],[415,"Unsupported content type or encoding","Use JSON for text or multipart files for images, without content compression."],[422,"Invalid input","Check fields, batch sizes, token limits, and supported image formats and dimensions."],[429,"Rate limit exceeded","Wait for the Retry-After number of seconds."],[503,"Prediction temporarily unavailable","Retry with backoff; contact the workspace owner if it persists."]].map(row => <tr key={row[0]}>{row.map((cell, index) => <td key={index}>{cell}</td>)}</tr>)}</tbody></table></div><CodeBlock language="json · error response" code={JSON.stringify({ detail: "Provide a valid API key in Authorization: Bearer YOUR_API_KEY", error: { code: "invalid_api_key", message: "Provide a valid API key in Authorization: Bearer YOUR_API_KEY" }, request_id: "b231c8d4479c42af891a1e8a2ab2e445" }, null, 2)} /></section>
      <section id="exports" className="panel"><h2>Prefer to run predictions yourself?</h2><p>Open a classifier’s results to download a Python or ONNX bundle. Each contains prediction weights, text tokenization or image preprocessing, requirements.txt, classifier.py, and predict.py. Image bundles accept a list of local image paths instead of texts and include an illustrative example.png. Install the dependencies, then use the same interface for either format.</p><CodeBlock code={'from classifier import Classifier\n\nclassifier = Classifier("/path/to/extracted-bundle")\nprint(classifier.predict(["Your text here"]))'} /><p>The ONNX graph accepts input_ids and attention_mask as int64 arrays with dynamic batch and sequence dimensions. It returns probabilities in the order of labels in classifier.json. Use the included tokenizer and loader to reproduce preprocessing. Image ONNX graphs accept float32 pixel_values shaped [batch, 3, 224, 224], with a dynamic batch dimension. The image loader handles decoding and preprocessing; ONNX image prediction requires no PyTorch.</p></section>
    </div></div>
  </div>;
}

export function WorkspaceLogin({ post, onAuthenticated, adminAvailable = false }) {
  const [mode, setMode] = useState("login");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [token, setToken] = useState("");
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const signup = mode === "signup";
  const admin = mode === "admin";
  const changeMode = value => { setMode(value); setError(""); setPassword(""); setToken(""); };
  return <main className="login-page"><form className="panel" onSubmit={async event => {
    event.preventDefault(); setBusy(true); setError("");
    try {
      const session = await post(admin ? "/session" : `/auth/${mode}`, admin ? { token } : { email, password });
      setPassword(""); setToken(""); onAuthenticated(session);
    } catch (e) { setError(e.message); } finally { setBusy(false); }
  }}>
    <a className="eyebrow" href="/">sortfish</a>
    <h1>{signup ? "Create your account." : admin ? "Administrator sign in." : "Welcome back."}</h1>
    <p>{signup ? "Save your datasets, train classifiers, and return to your work." : admin ? "Enter the workspace access token supplied by your administrator." : "Sign in to continue building your classifiers."}</p>
    {admin ? <label className="field-label">Workspace access token<input className="text-input" type="password" autoComplete="current-password" value={token} onChange={event => setToken(event.target.value)} disabled={busy} required /></label> : <>
      <label className="field-label" htmlFor="account-email">Email<input id="account-email" className="text-input" type="email" autoComplete="email" maxLength={254} value={email} onChange={event => setEmail(event.target.value)} disabled={busy} required /></label>
      <label className="field-label" htmlFor="account-password">Password<input id="account-password" className="text-input" type="password" autoComplete={signup ? "new-password" : "current-password"} minLength={signup ? 12 : undefined} maxLength={128} value={password} onChange={event => setPassword(event.target.value)} disabled={busy} required aria-describedby={signup ? "password-help" : undefined} /></label>
      {signup && <p id="password-help" className="password-help">Use 12 to 128 characters.</p>}
    </>}
    {error && <p role="alert" className="inline-error">{error}</p>}
    <button className="button primary" disabled={busy}>{busy ? (signup ? "Creating account…" : "Signing in…") : signup ? "Create account" : "Sign in"}</button>
    <button type="button" className="text-link" disabled={busy} onClick={() => changeMode(signup || admin ? "login" : "signup")}>{signup || admin ? "Back to sign in" : "Create an account"}</button>
    {adminAvailable && !admin && <button type="button" className="text-link" disabled={busy} onClick={() => changeMode("admin")}>Administrator sign in</button>}
    <a className="text-link" href="/api-reference">Read the API reference ↗</a>
  </form></main>;
}
