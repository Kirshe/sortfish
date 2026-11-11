import React, { useEffect, useRef, useState } from "react";

const DEFAULT_EXAMPLES = [
  { id: "fish-text", name: "Fish care messages", input_type: "text", samples: 18, label_count: 3 },
  { id: "fish-images", name: "Fish types", input_type: "image", samples: 16, label_count: 2 },
  { id: "support-tickets", name: "Support tickets", input_type: "text", samples: 18, label_count: 3 },
  { id: "credit-debit", name: "Banking SMS", input_type: "text", samples: 99, label_count: 2 },
];

export function ExampleChooser({ inputType, examples = DEFAULT_EXAMPLES, models, sampleLimit, busy, onLoad, onOpen }) {
  return <div className="included-examples">
    <div className="or-divider"><span>or start with an example</span></div>
    {models.filter(item => item.input_type === inputType).map(item => <button type="button" className="ready-example" key={item.id} disabled={busy} onClick={() => onOpen(item)}>
      <span className="section-tag">READY TO TRY</span><strong>{item.name}</strong><span>{item.description}</span><b>Open example classifier ↗</b>
    </button>)}
    <div className="example-grid">{examples.filter(item => item.input_type === inputType).map(item => <button type="button" className="example-card" key={item.id} disabled={busy || item.samples > sampleLimit}
      title={item.samples > sampleLimit ? `This example has ${item.samples} samples. Your plan allows ${sampleLimit} samples per dataset; try the fish example instead.` : undefined} onClick={() => onLoad(item.id)}>
      <strong>{item.id === "support-tickets" ? "Support tickets" : item.id === "credit-debit" ? "Banking SMS" : item.name}</strong><small>{item.samples} {inputType === "image" ? "images" : "texts"} · {item.samples > sampleLimit ? "Requires Pro" : `${item.label_count} labels`}</small><small>Load example dataset →</small>
    </button>)}</div>
  </div>;
}

export function DatasetHeader({ inputType, name, setName, mode, onModeChange, busy }) {
  return <>
    <div className="panel-heading"><div><h2>Your examples, ready to learn from.</h2><p>Create classes and add examples, or import a dataset file.</p></div><span className="section-tag">{inputType === "image" ? "IMAGES" : "TEXT"}</span></div>
    <label className="field-label" htmlFor="project-name">CLASSIFIER NAME</label>
    <input id="project-name" className="text-input" value={name} maxLength={120} disabled={busy} onChange={event => setName(event.target.value)} placeholder={inputType === "image" ? "e.g. Fish types" : "e.g. Fish care messages"} />
    <div className="segmented dataset-entry-tabs" aria-label="Dataset entry method">{[["manual", "Add examples"], ["import", "Import file"]].map(([value, title]) => <button key={value} type="button" aria-pressed={mode === value} className={mode === value ? "selected" : ""} disabled={busy} onClick={() => onModeChange(value)}>{title}</button>)}</div>
  </>;
}

export function ClassEditor({ classes, onRename, onRemove, onAdd, countFor, disabled, children }) {
  return <fieldset disabled={disabled} className="image-labels sample-classes">
    <legend>Your classes · minimum 2</legend>
    {classes.map(label => <div className="image-label-card class-card" key={label.id}>
      <label className="field-label">Label name<input className="text-input" aria-label={`Label ${label.id + 1} name`} value={label.name} onChange={event => onRename(label.id, event.target.value)} maxLength={200} /></label>
      {children(label)}<small>{countFor(label.id)} examples</small>
      {classes.length > 2 && <button className="text-link" type="button" onClick={() => onRemove(label.id)}>Remove label</button>}
    </div>)}
    <button type="button" className="button secondary small" onClick={onAdd}>Add label</button>
  </fieldset>;
}

export function DatasetFilePicker({ format, filename, ready, busy, onFile, onError, sampleLimit }) {
  const input = useRef(null);
  const [dragging, setDragging] = useState(false);
  function choose(file) {
    if (!file || busy) return;
    if (file.size > (format === "ZIP" ? 50 : 5) * 1024 * 1024) {
      onError(`Choose a ${format} of ${format === "ZIP" ? "50" : "5"} MiB or smaller.`); return;
    }
    onFile(file);
  }
  return <>
    <input ref={input} type="file" accept={format === "ZIP" ? ".zip,application/zip" : ".csv,text/csv"} aria-label={`Upload ${format} file`} className="visually-hidden" disabled={busy} onChange={event => { choose(event.target.files[0]); event.target.value = ""; }} />
    <button type="button" className={`drop-zone ${dragging ? "dragging" : ""} ${filename ? "has-file" : ""}`} disabled={busy} onClick={() => input.current.click()}
      onDragOver={event => { event.preventDefault(); setDragging(true); }} onDragLeave={() => setDragging(false)} onDrop={event => { event.preventDefault(); setDragging(false); choose(event.dataTransfer.files[0]); }}>
      <span className="upload-icon" aria-hidden="true">↑</span><span className="file-content"><strong>{busy ? "Checking examples…" : filename || `Drop your ${format} dataset here`}</strong><span>{filename ? (ready ? "Examples validated · click to replace" : "Review and validate your examples") : <>or <u>browse files</u> on your computer</>}</span><small>{format} · up to {sampleLimit.toLocaleString("en-US")} examples · {format === "ZIP" ? "50" : "5"} MiB</small></span>
      {ready && <span className="file-check" aria-label="Dataset validated">✓</span>}
    </button>
  </>;
}

export function TextDatasetBuilder({ name, setName, dataset, sampleLimit, onSave, onInvalidate, mode, onModeChange, working, importContent, exampleContent, draft, onDraftChange }) {
  const [classes, setClasses] = useState(draft?.classes || [{ id: 0, name: "Class 1" }, { id: 1, name: "Class 2" }]);
  const [examples, setExamples] = useState(draft?.examples || []);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const identity = useRef(draft?.nextId || 2);
  useEffect(() => { onDraftChange({ classes, examples, nextId: identity.current }); }, [classes, examples, onDraftChange]);
  function update(id, changes) {
    onInvalidate(); setExamples(current => current.map(item => item.id === id ? { ...item, ...changes } : item));
  }
  function add(labelId) {
    setError("");
    if (examples.length >= sampleLimit) { setError(`Your plan allows up to ${sampleLimit} samples per dataset.`); return; }
    onInvalidate(); setExamples(current => [...current, { id: identity.current++, labelId, text: "", group: "" }]);
  }
  async function save() {
    setBusy(true); setError("");
    try {
      const labels = classes.map(label => label.name.trim());
      if (labels.some(label => !label) || new Set(labels).size !== labels.length) throw new Error("Give each class a different, nonempty name.");
      if (examples.some(item => !item.text.trim())) throw new Error("Write text for every sample, or remove empty samples.");
      await onSave(examples.map(item => ({ text: item.text, label: classes.find(label => label.id === item.labelId).name.trim(), group_id: item.group })));
    } catch (e) { setError(e.message); }
    finally { setBusy(false); }
  }
  return <section className="panel dataset-panel text-dataset-panel" aria-label="Text dataset">
    <DatasetHeader inputType="text" name={name} setName={setName} mode={mode} onModeChange={onModeChange} busy={busy || working} />
    {mode === "import" ? importContent : <>
      <ClassEditor classes={classes} disabled={busy || working} countFor={id => examples.filter(item => item.labelId === id).length}
        onRename={(id, value) => { onInvalidate(); setClasses(current => current.map(label => label.id === id ? { ...label, name: value } : label)); }}
        onRemove={id => { onInvalidate(); setClasses(current => current.filter(label => label.id !== id)); setExamples(current => current.filter(item => item.labelId !== id)); }}
        onAdd={() => { onInvalidate(); setClasses(current => [...current, { id: identity.current++, name: `Class ${current.length + 1}` }]); }}>
        {label => <button type="button" className="button secondary small" onClick={() => add(label.id)}>Add text sample for {label.name || "this class"}</button>}
      </ClassEditor>
      <div className="text-samples">{examples.map((item, index) => <div className="text-example" key={item.id}>
        <label className="field-label">Sample {index + 1}<textarea aria-label={`Text sample ${index + 1}`} rows={3} value={item.text} disabled={busy || working} placeholder="Write an example in your own words…" onChange={event => update(item.id, { text: event.target.value })} /></label>
        <div className="sample-fields"><label className="field-label">Label<select value={item.labelId} disabled={busy || working} onChange={event => update(item.id, { labelId: Number(event.target.value) })}>{classes.map(label => <option key={label.id} value={label.id}>{label.name}</option>)}</select></label>
        <label className="field-label">Related-sample group (optional)<input className="text-input" maxLength={200} value={item.group} disabled={busy || working} onChange={event => update(item.id, { group: event.target.value })} /></label></div>
        <button className="text-link" type="button" disabled={busy || working} onClick={() => { onInvalidate(); setExamples(current => current.filter(example => example.id !== item.id)); }}>Remove sample</button>
      </div>)}</div>
      <p className="muted fine-print">Up to {sampleLimit} examples. Use at least three independent examples per class. Give related examples the same group so they stay together during evaluation.</p>
      {error && <p className="inline-error" role="alert">{error}</p>}
      <button className="button primary" disabled={busy || working || !examples.length || !name.trim()} onClick={save}>{busy ? "Checking examples…" : "Validate text dataset"}</button>
      {dataset?.summary && <><h3>Validated examples</h3><div className="table-scroll"><table className="preview-table"><thead><tr><th>TEXT</th><th>LABEL</th></tr></thead><tbody>{dataset.preview.map((row, index) => <tr key={index}><td>{row[dataset.summary.mapping.text]}</td><td>{row[dataset.summary.mapping.label]}</td></tr>)}</tbody></table></div></>}
    </>}
    {exampleContent}
  </section>;
}
