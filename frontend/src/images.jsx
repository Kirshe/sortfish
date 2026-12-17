import React, { useEffect, useRef, useState } from "react";
import { ClassEditor, DatasetFilePicker, DatasetHeader } from "./dataset-entry.jsx";

export function FileThumbnail({ file }) {
  const [url, setUrl] = useState("");
  useEffect(() => {
    if (!URL.createObjectURL) return;
    const next = URL.createObjectURL(file);
    setUrl(next);
    return () => URL.revokeObjectURL(next);
  }, [file]);
  return url ? <img className="image-thumbnail" src={url} alt={file.name} /> : <span>{file.name}</span>;
}

export function ImageDatasetBuilder({ name, setName, dataset, sampleLimit, onSave, onImport, onInvalidate, mode, onModeChange, working, draft, onDraftChange, exampleContent, providedDataset = false, onValidate }) {
  const [classes, setClasses] = useState(draft?.classes || [{ id: 0, name: "Class 1" }, { id: 1, name: "Class 2" }]);
  const [examples, setExamples] = useState(draft?.examples || []);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const [archive, setArchive] = useState(draft?.archive || null);
  const identity = useRef(draft?.nextId || 2);
  useEffect(() => { onDraftChange({ classes, examples, archive, nextId: identity.current }); }, [classes, examples, archive, onDraftChange]);
  function addFiles(files, labelId) {
    const additions = Array.from(files);
    setError("");
    if (examples.length + additions.length > sampleLimit) {
      setError(`Your plan allows up to ${sampleLimit} images per dataset.`); return;
    }
    if (additions.some(file => file.size > 5 * 1024 * 1024)) {
      setError("Each image must be 5 MiB or smaller."); return;
    }
    onInvalidate();
    setExamples(current => [...current, ...additions.map(file => ({ id: identity.current++, file, labelId, group: "" }))]);
  }
  function rename(id, value) {
    onInvalidate();
    setClasses(current => current.map(label => label.id === id ? { ...label, name: value } : label));
  }
  async function save() {
    setBusy(true); setError("");
    try {
      const labels = classes.map(label => label.name.trim());
      if (labels.some(label => !label) || new Set(labels).size !== labels.length) throw new Error("Give each label a different, nonempty name.");
      await onSave(examples.map(item => item.file), examples.map(item => ({
        label: classes.find(label => label.id === item.labelId).name.trim(), group_id: item.group,
      })));
    } catch (e) { setError(e.message); }
    finally { setBusy(false); }
  }
  async function importArchive() {
    setBusy(true); setError("");
    try { await onImport(archive); }
    catch (e) { setError(e.message); }
    finally { setBusy(false); }
  }
  return <section className="panel image-dataset-panel" aria-label="Image dataset">
    <DatasetHeader inputType="image" name={name} setName={setName} mode={mode} onModeChange={value => { setError(""); onModeChange(value); }} busy={busy || working} />
    {providedDataset ? <><p className="mapping-note">The example dataset is loaded below. Each photo has a label. Review the examples, then validate the dataset.</p>{!dataset?.summary && <button className="button secondary" disabled={working} onClick={onValidate}>Validate dataset</button>}</> : mode === "import" ? <>
      <DatasetFilePicker format="ZIP" filename={archive?.name} ready={Boolean(dataset?.summary)} busy={busy || working} sampleLimit={sampleLimit} onError={setError} onFile={file => { setArchive(file); setError(""); onInvalidate(); }} />
      <p className="mapping-note"><strong>Simplest ZIP: one folder per label.</strong> Put JPEG, PNG, or static WebP files directly inside each label folder. Put those folders at the ZIP root or inside one common parent folder. No CSV is needed.</p>
      <pre className="dataset-format-example">{"cat/one.jpg\ndog/two.png"}</pre>
      <p className="mapping-note"><strong>Need groups for related photos?</strong> Include one CSV with <code>filename,label</code> and optional <code>group_id</code> columns. File paths are relative to the CSV. When a CSV is present, only the listed images are imported.</p>
      {error && <p className="inline-error" role="alert">{error}</p>}
      <button className="button primary" disabled={!archive || busy || working} onClick={importArchive}>{busy ? "Checking examples…" : "Validate ZIP dataset"}</button>
    </> : <>
    <ClassEditor classes={classes} disabled={busy || working} countFor={id => examples.filter(item => item.labelId === id).length} onRename={rename}
      onRemove={id => { onInvalidate(); setExamples(current => current.filter(item => item.labelId !== id)); setClasses(current => current.filter(item => item.id !== id)); }}
      onAdd={() => { onInvalidate(); setClasses(current => [...current, { id: identity.current++, name: `Class ${current.length + 1}` }]); }}>
      {label => <label className="field-label">Add images for {label.name || "this label"}<input type="file" accept="image/jpeg,image/png,image/webp" multiple onChange={event => { addFiles(event.target.files, label.id); event.target.value = ""; }} /></label>}
    </ClassEditor>
    <p className="muted fine-print">JPEG, PNG, static WebP · 5 MiB per image · 16 megapixels · 50 MiB per upload · up to {sampleLimit} images. Related photos of the same subject should share a group.</p>
    <div className="image-grid">{examples.map(item => <div className="image-example" key={item.id}>
      <FileThumbnail file={item.file} />
      <small className="image-filename">{item.file.name}</small>
      <label className="field-label">Label<select value={item.labelId} disabled={busy} onChange={event => { onInvalidate(); setExamples(current => current.map(example => example.id === item.id ? { ...example, labelId: Number(event.target.value) } : example)); }}>{classes.map(label => <option key={label.id} value={label.id}>{label.name}</option>)}</select></label>
      <label className="field-label">Related-image group (optional)<input className="text-input" maxLength={200} value={item.group} disabled={busy} onChange={event => { onInvalidate(); setExamples(current => current.map(example => example.id === item.id ? { ...example, group: event.target.value } : example)); }} /></label>
      <button className="text-link" type="button" disabled={busy} onClick={() => { onInvalidate(); setExamples(current => current.filter(example => example.id !== item.id)); }}>Remove image</button>
    </div>)}</div>
    {error && <p className="inline-error" role="alert">{error}</p>}
    <button className="button primary" disabled={busy || examples.length === 0 || !name.trim()} onClick={save}>{busy ? "Checking images…" : "Validate image dataset"}</button>
    </>}
    {dataset?.input_type === "image" && <><h3>What your classifier sees</h3><p className="muted fine-print">Images are oriented, resized, and center-cropped. These previews show the exact crop used for training and prediction.</p><div className="image-grid">{dataset.preview.map(image => <figure className="image-example" key={image.id}><img className="image-thumbnail" src={image.url} alt={`${image.label}: ${image.id}`} loading="lazy" /><figcaption>{image.label}</figcaption></figure>)}</div></>}
    {exampleContent}
  </section>;
}

export function ImagePlayground({ modelId, send, tutorial = false, onPredicted }) {
  const [files, setFiles] = useState([]);
  const [results, setResults] = useState(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const generation = useRef(0);
  useEffect(() => () => { generation.current += 1; }, []);
  async function chooseSample(label) {
    const current = ++generation.current;
    setBusy(true); setFiles([]); setError(""); setResults(null);
    try {
      const response = await fetch(`/example-images/${label}-1.jpg`);
      if (!response.ok) throw new Error("The sample photo could not be loaded. Try again or upload an image.");
      const blob = await response.blob();
      if (current === generation.current) setFiles([new File([blob], `${label}-sample.jpg`, { type: "image/jpeg" })]);
    } catch (e) { if (current === generation.current) setError(e.message); }
    finally { if (current === generation.current) setBusy(false); }
  }
  async function predict(event) {
    event.preventDefault(); const current = generation.current;
    setBusy(true); setError(""); setResults(null);
    try {
      if (!files.length || files.length > 10) throw new Error("Choose between 1 and 10 images.");
      const form = new FormData(); files.forEach(file => form.append("images", file));
      const response = await send(`/models/${modelId}/predict`, form);
      if (current === generation.current) { setResults(response.predictions); onPredicted?.(); }
    } catch (e) { if (current === generation.current) setError(e.message); }
    finally { if (current === generation.current) setBusy(false); }
  }
  return <section className="panel playground-panel" aria-label="Image playground">
    <div className="panel-heading"><div><span className="eyebrow accent">TRY SOMETHING NEW</span><h2>Classify new images.</h2></div></div>
    {tutorial && <div className="tutorial-samples"><span>Use a photo from the tutorial dataset, or upload your own.</span><div className="tutorial-actions"><button type="button" className="button secondary small" disabled={busy} onClick={() => chooseSample("goldfish")}>Use goldfish sample</button><button type="button" className="button secondary small" disabled={busy} onClick={() => chooseSample("clownfish")}>Use clownfish sample</button></div><small>Photos: <a href="https://commons.wikimedia.org/wiki/File:Carassius_auratus_197778318.jpg" target="_blank" rel="noreferrer">Jackson Kusack · CC0</a> and <a href="https://commons.wikimedia.org/wiki/File:Amphiprion_ocellaris_(Clown_anemonefish)_by_Nick_Hobgood.jpg" target="_blank" rel="noreferrer">Nick Hobgood · CC BY-SA 3.0</a>.</small>{files.length > 0 && <p>Selected: {files.map(file => file.name).join(", ")}</p>}</div>}
    <form onSubmit={predict}><label className="field-label">Images to classify<input type="file" accept="image/jpeg,image/png,image/webp" multiple disabled={busy} onChange={event => { generation.current += 1; setFiles(Array.from(event.target.files)); setResults(null); setError(""); }} /></label>
      <p className="muted fine-print">Choose 1–10 images, up to 5 MiB and 16 megapixels each. Images are resized and center-cropped, just like your training previews.</p>
      <button className="button primary full-width" disabled={busy || !files.length}>{busy ? "Classifying…" : "Classify images"}</button></form>
    {error && <p className="inline-error" role="alert">{error}</p>}
    <div aria-live="polite">{results?.map(result => <div className="prediction-result" key={result.image_index}>
      <FileThumbnail file={files[result.image_index]} /><p>{files[result.image_index]?.name}</p><div className="prediction-label"><span>PREDICTED LABEL</span><strong>{result.label}</strong></div>
      {Object.entries(result.probabilities).sort((a, b) => b[1] - a[1]).map(([label, score]) => <div className="score-row" key={label}><div><span>{label}</span><strong>{(score * 100).toFixed(1)}%</strong></div><div className="bar-track"><i style={{ width: `${score * 100}%` }} /></div></div>)}
    </div>)}</div><p className="muted fine-print">Scores are model probabilities, not calibrated confidence estimates. Predictions always choose one of your trained labels.</p>
  </section>;
}
