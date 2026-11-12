import React, { useEffect, useRef, useState } from "react";
import { createRoot } from "react-dom/client";
import "./style.css";
import { ApiReference, DeveloperPanel, WorkspaceLogin } from "./developer.jsx";
import { Home } from "./home.jsx";
import { FishMark } from "./brand.jsx";
import { TutorialWelcome, TutorialGuide, tutorialWasDismissed, rememberTutorialDismissal } from "./tutorial.jsx";
import { DatasetFilePicker, ExampleChooser, TextDatasetBuilder } from "./dataset-entry.jsx";
import { ImageDatasetBuilder, ImagePlayground } from "./images.jsx";

const COLORS = ["#7185db", "#ac9bcf", "#79a999", "#d2ae73", "#83a9c4"];
const PHASES = {
  queued: "Waiting for the training worker",
  loading: "Preparing training",
  encoding: "Reading your examples",
  validation: "Finding the best settings",
  fitting: "Training the final classifier",
  evaluation: "Evaluating unseen examples",
  completed: "Your classifier is ready",
  failed: "Training needs attention",
  interrupted: "Training was interrupted",
};
const percent = (value) => `${(value * 100).toFixed(1)}%`;


function Icon({ name, size = 20, ...props }) {
  const paths = {
    plus: <path d="M12 5v14M5 12h14" />,
    arrow: <path d="M5 12h14m-5-5 5 5-5 5" />,
    upload: (
      <>
        <path d="M12 16V4m-4 4 4-4 4 4M5 15v4a1 1 0 0 0 1 1h12a1 1 0 0 0 1-1v-4" />
      </>
    ),
    file: (
      <>
        <path d="M14 3H6a1 1 0 0 0-1 1v16h14V8zM14 3v5h5M8 12h8M8 16h5" />
      </>
    ),
    grid: (
      <>
        <rect x="4" y="4" width="6" height="6" rx="1" />
        <rect x="14" y="4" width="6" height="6" rx="1" />
        <rect x="4" y="14" width="6" height="6" rx="1" />
        <rect x="14" y="14" width="6" height="6" rx="1" />
      </>
    ),
    layers: (
      <>
        <path d="m12 3 10 5-10 5L2 8zM2 12l10 5 10-5M2 16l10 5 10-5" />
      </>
    ),
    check: <path d="m5 12 4 4L19 6" />,
    download: <path d="M12 3v12m-4-4 4 4 4-4M5 16v4h14v-4" />,
    chevron: <path d="m9 5 7 7-7 7" />,
    bolt: <path d="m13 2-8 12h6l-1 8 9-13h-6z" />,
    chat: <path d="M20 4H4v12h5l4 4v-4h7zM8 8h8M8 12h5" />,
    info: (
      <>
        <circle cx="12" cy="12" r="9" />
        <path d="M12 11v6m0-10v1" />
      </>
    ),
    close: <path d="m6 6 12 12M6 18 18 6" />,
    play: <path d="m8 4 12 8-12 8z" />,
  };
  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.6"
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden="true"
      {...props}
    >
      {paths[name] || paths.file}
    </svg>
  );
}

async function api(path, options = {}) {
  const response = await fetch(`/api${path}`, {
    ...options,
    headers: { ...(options.body instanceof FormData ? {} : { "Content-Type": "application/json" }), ...options.headers },
  });
  const data = await response
    .json()
    .catch(() => ({ detail: `Server returned ${response.status}` }));
  if (response.status === 401 && path !== "/session" && !path.startsWith("/auth/")) window.dispatchEvent(new Event("workspace-expired"));
  if (!response.ok)
    throw new Error(
      typeof data.detail === "string"
        ? data.detail
        : "The request could not be completed.",
    );
  return data;
}
const post = (path, data = {}) =>
  api(path, { method: "POST", body: JSON.stringify(data) });
const sendImages = (path, data) => api(path, { method: "POST", body: data });

function accountInitials(email) {
  const parts = email.split("@")[0].match(/[\p{L}\p{N}]+/gu) || [];
  return parts.slice(0, 2).map(part => Array.from(part)[0]).join("").toUpperCase() || "U";
}

function App() {
  const [workspace, setWorkspace] = useState({ runs: [], models: [] });
  const [stage, setStage] = useState(window.location.pathname === "/api-reference" ? "docs" : "data");
  const [authenticated, setAuthenticated] = useState(null);
  const [sessionInfo, setSessionInfo] = useState({});
  const [dataset, setDataset] = useState(null);
  const [tutorial, setTutorial] = useState(null);
  const [showTutorialWelcome, setShowTutorialWelcome] = useState(() => !tutorialWasDismissed());
  const [inputType, setInputType] = useState("text");
  const [entryMode, setEntryMode] = useState("manual");
  const [textDraft, setTextDraft] = useState(null);
  const [imageDraft, setImageDraft] = useState(null);
  const [draftVersion, setDraftVersion] = useState(0);
  const [name, setName] = useState("");
  const [mapping, setMapping] = useState({
    text: "",
    label: "",
    group_id: "",
    id: "",
  });
  const [offline, setOffline] = useState(false);
  const [seed, setSeed] = useState(42);
  const [run, setRun] = useState(null);
  const [model, setModel] = useState(null);
  const [report, setReport] = useState(null);
  const [busy, setBusy] = useState("");
  const [error, setError] = useState("");
  const [metricMode, setMetricMode] = useState("seed_metrics");
  const [text, setText] = useState("");
  const [batch, setBatch] = useState(false);
  const [predictions, setPredictions] = useState(null);
  const [predictionBusy, setPredictionBusy] = useState(false);
  const [predictionError, setPredictionError] = useState("");
  const navigation = useRef(0);
  const currentInputType = useRef(inputType);
  currentInputType.current = inputType;

  useEffect(() => {
    document.title = stage === "docs" ? "API reference — sortfish" : "Studio — sortfish";
  }, [stage]);

  useEffect(() => {
    api("/session").then(data => { setSessionInfo(data); setAuthenticated(data.authenticated); })
      .catch(e => { setError(e.message); setAuthenticated(false); });
    const changed = () => setStage(window.location.pathname === "/api-reference" ? "docs" : "data");
    const expired = () => clearSession();
    window.addEventListener("popstate", changed);
    window.addEventListener("workspace-expired", expired);
    return () => { window.removeEventListener("popstate", changed); window.removeEventListener("workspace-expired", expired); };
  }, []);

  useEffect(() => {
    if (!authenticated) return;
    let active = true;
    let initialize = true;
    const refresh = () => api("/workspace").then(data => {
      if (active) { setWorkspace(data); if (initialize) { setOffline(Boolean(currentInputType.current === "image" ? data.image_encoder_cached : data.encoder_cached)); initialize = false; } }
    }).catch(e => { if (active) setError(e.message); });
    refresh();
    const timer = setInterval(refresh, 5000);
    return () => { active = false; clearInterval(timer); };
  }, [authenticated]);

  useEffect(() => {
    if (!authenticated || !run || !["queued", "running"].includes(run.status)) return;
    let stopped = false;
    const timer = setInterval(async () => {
      try {
        const next = await api(`/runs/${run.id}`);
        const result =
          next.status === "succeeded"
            ? await api(`/models/${next.id}/report`)
            : null;
        if (stopped) return;
        setRun(next);
        setWorkspace((current) => ({
          ...current,
          runs: [next, ...current.runs.filter((item) => item.id !== next.id)],
        }));
        if (next.status === "succeeded") {
          setReport(result);
          setModel({
            id: next.id,
            name: next.name,
            input_type: next.settings?.input_type || "text",
            example_text: tutorial?.inputType === "text" ? "Which pellets should I feed my fish?" : undefined,
          });
          setStage("results");
        }
      } catch (e) {
        if (!stopped) setError(e.message);
      }
    }, 900);
    return () => {
      stopped = true;
      clearInterval(timer);
    };
  }, [run?.id, run?.status, authenticated]);

  function clearSession() {
    reset();
    setAuthenticated(false);
    setSessionInfo(current => ({ ...current, authenticated: false, user: null, admin: false }));
    setWorkspace({ runs: [], models: [] });
  }

  function reset() {
    setTutorial(null);
    navigation.current += 1;
    window.history.pushState({}, "", "/studio");
    setStage("data");
    setDataset(null);
    setInputType("text");
    setEntryMode("manual");
    setTextDraft(null); setImageDraft(null); setDraftVersion(value => value + 1);
    setOffline(Boolean(workspace.encoder_cached));
    setName("");
    setRun(null);
    setModel(null);
    setReport(null);
    setError("");
    setText("");
    setPredictions(null);
    setPredictionError("");
    setPredictionBusy(false);
    setBusy("");
  }

  function receiveDataset(data, preserveName = false) {
    setDataset(data);
    setInputType(data.input_type || "text");
    if (!preserveName) setName(data.name);
    setMapping(
      data.summary?.mapping ||
        Object.fromEntries(
          ["text", "label", "group_id", "id"].map((key) => [
            key,
            data.columns.find((column) => column.toLowerCase() === key) || "",
          ]),
        ),
    );
  }

  async function saveImageDataset(files, manifest) {
    const current = navigation.current;
    setBusy("Checking images");
    const form = new FormData();
    form.append("name", name);
    form.append("manifest", JSON.stringify(manifest));
    files.forEach(file => form.append("images", file));
    try {
      const data = await sendImages("/datasets/images", form);
      if (current === navigation.current) receiveDataset(data, true);
    } finally {
      if (current === navigation.current) setBusy("");
    }
  }

  function changeEntryMode(value) {
    if (value === entryMode) return;
    setTutorial(null);
    navigation.current += 1;
    setEntryMode(value); setDataset(null); setError("");
  }

  async function saveTextDataset(examples) {
    const current = navigation.current;
    setBusy("Checking examples");
    try {
      const data = await post("/datasets/text", { name, examples });
      if (current === navigation.current) receiveDataset(data, true);
    } finally {
      if (current === navigation.current) setBusy("");
    }
  }

  async function importImageZip(file) {
    const current = navigation.current;
    setBusy("Checking examples");
    const form = new FormData();
    form.append("name", name || file.name.replace(/\.zip$/i, ""));
    form.append("archive", file);
    try {
      const data = await sendImages("/datasets/images/zip", form);
      if (current === navigation.current) receiveDataset(data);
    } finally {
      if (current === navigation.current) setBusy("");
    }
  }

  async function upload(file) {
    if (!file) return;
    if (file.size > 5 * 1024 * 1024) {
      setError("Choose a CSV smaller than 5 MB.");
      return;
    }
    const current = navigation.current;
    setError("");
    setBusy("Uploading dataset");
    try {
      const data = await post("/datasets", {
        name: name || file.name.replace(/\.csv$/i, ""),
        filename: file.name,
        csv: await file.text(),
      });
      if (current === navigation.current) receiveDataset(data);
    } catch (e) {
      if (current === navigation.current) setError(e.message);
    } finally {
      if (current === navigation.current) setBusy("");
    }
  }

  async function loadExample(id, walkthrough = false) {
    setEntryMode("import");
    const current = navigation.current;
    setBusy("Loading example");
    setError("");
    try {
      const data = await post(`/examples/${id}`);
      if (current === navigation.current) receiveDataset({ ...data, example_id: id, summary: walkthrough ? null : data.summary });
    } catch (e) {
      if (current === navigation.current) setError(e.message);
    } finally {
      if (current === navigation.current) setBusy("");
    }
  }

  function dismissTutorialWelcome() {
    rememberTutorialDismissal();
    setShowTutorialWelcome(false);
  }

  function exitTutorial() {
    navigation.current += 1;
    setTutorial(null);
    setBusy("");
    dismissTutorialWelcome();
  }

  function startTutorial(type) {
    reset();
    setInputType(type);
    setOffline(Boolean(type === "image" ? workspace.image_encoder_cached : workspace.encoder_cached));
    setTutorial({ inputType: type, reviewed: false, predicted: false });
    setShowTutorialWelcome(false);
    loadExample(type === "image" ? "fish-images" : "fish-text", true);
  }

  function reviewTutorialResults() {
    setTutorial(current => current ? { ...current, reviewed: true } : current);
    requestAnimationFrame(() => document.querySelector(".playground-panel")?.scrollIntoView?.({ behavior: "smooth", block: "start" }));
  }

  function finishTutorial(buildOwn) {
    exitTutorial();
    if (buildOwn) reset();
  }

  async function validate() {
    const current = navigation.current;
    setError("");
    setBusy("Checking examples");
    try {
      const data = await post(`/datasets/${dataset.id}/validate`, mapping);
      if (current === navigation.current) receiveDataset({ ...data, example_id: dataset.example_id }, true);
    } catch (e) {
      if (current === navigation.current) setError(e.message);
    } finally {
      if (current === navigation.current) setBusy("");
    }
  }

  async function startTraining() {
    const current = navigation.current;
    setError("");
    setBusy("Starting training");
    try {
      setTutorial(current => current ? { ...current, reviewed: false, predicted: false } : current);
      const next = await post("/runs", {
        dataset_id: dataset.id,
        name: name || dataset.name,
        offline,
        seed: Number(seed),
      });
      setWorkspace((current) => ({
        ...current,
        runs: [next, ...current.runs],
      }));
      if (current === navigation.current) {
        setRun(next);
        setModel(null);
        setReport(null);
        setPredictions(null);
        setText("");
      }
    } catch (e) {
      if (current === navigation.current) setError(e.message);
    } finally {
      if (current === navigation.current) setBusy("");
    }
  }

  async function openModel(item) {
    setTutorial(null);
    navigation.current += 1;
    const current = navigation.current;
    setError("");
    setPredictionError("");
    setPredictions(null);
    setPredictionBusy(false);
    setText("");
    setBusy("Opening classifier");
    try {
      if (item.status && !["ready", "succeeded"].includes(item.status)) {
        const data = await api(`/datasets/${item.dataset_id}`);
        if (current !== navigation.current) return;
        receiveDataset(data);
        setName(item.name);
        setOffline(item.settings.offline);
        setRun(item);
        setStage("train");
        setReport(null);
        setModel(null);
      } else {
        const result = await api(`/models/${item.id}/report`);
        if (current !== navigation.current) return;
        setRun(null);
        setModel({
          ...item,
        });
        setReport(result);
        setStage("results");
      }
    } catch (e) {
      if (current === navigation.current) setError(e.message);
    } finally {
      if (current === navigation.current) setBusy("");
    }
  }

  async function predict(event) {
    event.preventDefault();
    setPredictionBusy(true);
    setPredictionError("");
    const current = navigation.current;
    try {
      const texts = batch
        ? text
            .split("\n")
            .map((value) => value.trim())
            .filter(Boolean)
        : [text];
      const result = await post(`/models/${model.id}/predict`, { texts });
      if (current === navigation.current) {
        setPredictions(result.predictions);
        setTutorial(value => value ? { ...value, predicted: true } : value);
      }
    } catch (e) {
      if (current === navigation.current) setPredictionError(e.message);
    } finally {
      if (current === navigation.current) setPredictionBusy(false);
    }
  }

  const ready = Boolean(dataset?.summary);
  const training = run && ["queued", "running"].includes(run.status);
  const failed = run?.status === "failed";
  const activeStep = stage === "results" ? 2 : stage === "train" ? 1 : 0;
  const metrics = report?.[metricMode] || report?.seed_metrics;
  const labels = dataset?.summary?.labels || [];
  const plan = workspace.plan || { id: "free", name: "Free", sample_limit: 20 };
  const imageModel = report?.input_type === "image";
  const exampleUnit = (stage === "results" ? imageModel : inputType === "image") ? "images" : "texts";
  const accountUser = sessionInfo.user || workspace.user;
  const accountAdmin = sessionInfo.admin || workspace.admin;
  const accountLabel = accountUser?.email || (accountAdmin ? "Administrator" : "Your account");
  const avatar = accountUser?.email ? accountInitials(accountUser.email) : accountAdmin ? "AD" : "U";

  const exampleContent = !dataset && <ExampleChooser inputType={inputType} examples={workspace.examples} sampleLimit={plan.sample_limit} busy={Boolean(busy)} onLoad={loadExample} />;

  if (authenticated === false && stage !== "docs") return <WorkspaceLogin post={post} adminAvailable={sessionInfo.admin_login_available} onAuthenticated={data => { reset(); setSessionInfo(current => ({ ...current, ...data })); setAuthenticated(true); }} />;
  if (authenticated === null && stage !== "docs") return <div className="login-page" role="status">Opening your workspace…</div>;

  return (
    <div className="app-shell">
      <div className="main-shell">
        <header className="topbar">
          <div className="topbar-inner">
            <button
              className="brand"
              onClick={() => window.location.assign("/")}
              aria-label="sortfish home"
            >
              <FishMark />
              <span>
                sort<span className="brand-period">fish</span>
              </span>
            </button>
            <nav aria-label="Main navigation">
              <button
                className={`nav-item ${!["library", "docs"].includes(stage) ? "active" : ""}`}
                aria-current={!["library", "docs"].includes(stage) ? "page" : undefined}
                onClick={() => {
                  if (["library", "docs"].includes(stage)) reset();
                }}
              >
                Builder
              </button>
              {authenticated && <button
                className={`nav-item ${stage === "library" ? "active" : ""}`}
                aria-current={stage === "library" ? "page" : undefined}
                onClick={() => {
                  navigation.current += 1;
                  setTutorial(null);
                  setRun(null);
                  window.history.pushState({}, "", "/studio");
                  setStage("library");
                  setError("");
                }}
              >
                Your classifiers{" "}
                <span className="nav-count">
                  {
                    workspace.runs.filter((item) => item.status === "succeeded").length + workspace.models.length
                  }
                </span>
              </button>}
              <a href="/api-reference" className={`nav-item ${stage === "docs" ? "active" : ""}`} aria-current={stage === "docs" ? "page" : undefined} onClick={event => {
                event.preventDefault(); navigation.current += 1; setTutorial(null); setRun(null); setError("");
                window.history.pushState({}, "", "/api-reference"); setStage("docs");
              }}>API reference</a>
              {authenticated && <button className="button secondary header-new" onClick={reset}>
                <Icon name="plus" size={15} /> New classifier
              </button>}
            </nav>
            <div className="workspace-identity">
              {authenticated ? <>
                <span><span className="status-dot" /><span className="account-name">{accountLabel}</span></span>
                <button className="text-link" onClick={async () => {
                  try { await post("/auth/logout"); clearSession(); }
                  catch (e) { setError(e.message); }
                }}>Sign out</button>
                <span className="avatar" aria-label={`Signed in as ${accountLabel}`} title={accountLabel}>{avatar}</span>
              </> : authenticated === false ? <a className="button secondary small" href="/studio">Sign in</a>
                : <span role="status">Checking session…</span>}
            </div>
          </div>
        </header>
        <main>
          <div className="workspace-breadcrumb">
            <span>{stage === "docs" ? "Documentation" : "Workspace"}</span>
            <span aria-hidden="true">/</span>
            <strong>
              {stage === "docs" ? "API reference" : stage === "library"
                ? "Your classifiers"
                : stage === "results"
                  ? model?.name
                  : name || "New classifier"}
            </strong>
          </div>
          {stage !== "docs" && <div className="plan-banner"><span><strong>{plan.name} plan</strong> · Up to {plan.sample_limit.toLocaleString("en-US")} samples per dataset{dataset?.summary ? ` · ${dataset.summary.messages} used` : ""}</span><a href="/#pricing">View plans ↗</a></div>}
          {error && (
            <div className="alert" role="alert">
              <Icon name="info" size={18} />
              <span>{error}</span>
              <button onClick={() => setError("")} aria-label="Dismiss error">
                <Icon name="close" size={16} />
              </button>
            </div>
          )}
          {stage === "docs" ? <ApiReference models={[...workspace.runs.filter(item => item.status === "succeeded"), ...workspace.models]} rateLimit={workspace.rate_limit} /> : stage === "library" ? (
            <>
              <div className="page-heading library-heading">
                <div>
                  <div className="eyebrow">YOUR WORK, IN ONE PLACE</div>
                  <h1>
                    Your classifiers<span className="accent">.</span>
                  </h1>
                  <p>
                    Custom classifiers for your text and images.
                  </p>
                </div>
                <button className="button primary" onClick={reset}>
                  <Icon name="plus" size={17} /> Create a classifier
                </button>
              </div>
              {workspace.runs.length === 0 && workspace.models.length === 0 && <section className="panel" aria-label="No classifiers yet">
                <h2>Create your first classifier.</h2>
                <p>Start with your own labeled examples or choose a sample dataset in the Builder.</p>
                <button className="button secondary" onClick={reset}>Open Builder</button>
              </section>}
              <div className="library-grid">
                {[...workspace.runs, ...workspace.models].map((item) => (
                  <button
                    className="model-card"
                    key={item.id}
                    onClick={() => openModel(item)}
                  >
                    <div>
                      <span className="model-icon">
                        <Icon name="layers" size={22} />
                      </span>
                      <span
                        className={`badge ${item.status === "failed" ? "red" : ""}`}
                      >
                        {item.example
                          ? "EXAMPLE"
                          : item.status === "succeeded"
                            ? "READY"
                            : item.status?.toUpperCase()}
                      </span>
                    </div>
                    <h2>{item.name}</h2>
                    <p>
                      {item.result?.labels?.length ||
                        item.labels?.length ||
                        "—"}{" "}
                      labels · {(item.input_type || item.settings?.input_type || item.result?.input_type) === "image" ? "Images" : "Text"}
                    </p>
                    <footer>
                      {item.result
                        ? `${percent(item.result.metrics.accuracy)} group accuracy`
                        : item.example
                          ? "Included trained classifier"
                          : PHASES[item.phase]}
                      <Icon name="arrow" size={18} />
                    </footer>
                  </button>
                ))}
              </div>
            </>
          ) : (
            <>
              <div className="page-heading">
                <div>
                  <div className="eyebrow">
                    {stage === "results"
                      ? "YOUR CUSTOM DECISION MODEL"
                      : "TRAIN DECISIONS FOR YOUR SOFTWARE."}
                  </div>
                  <h1>
                    {stage === "results" ? (
                      <>
                        Meet your decision model<span className="accent">.</span>
                      </>
                    ) : (
                      <>
                        Teach it your
                        <br />
                        decision task<span className="accent">.</span>
                      </>
                    )}
                  </h1>
                  <p>
                    {stage === "results"
                      ? `${model?.name} · ${report ? Object.keys(report.seed_metrics.per_class).length : 0} labels`
                      : "Train a custom classifier on labeled text or images. Get predictions your application can use."}
                  </p>
                </div>
                <div className="hero-art" aria-hidden="true">
                  <span>{(stage === "results" ? imageModel : inputType === "image") ? "Your images" : "Your text"}</span>
                  <b>→</b>
                  <span>Your decision</span>
                </div>
              </div>
              <div className="steps" aria-label="Classifier creation progress">
                {["Dataset", "Train", "Results"].map((label, index) => (
                  <button
                    key={label}
                    className={`step ${index === activeStep ? "current" : ""} ${index < activeStep ? "complete" : ""}`}
                    disabled={
                      (index === 1 && !ready) ||
                      (index === 2 && !report) ||
                      Boolean(training) ||
                      (stage === "results" && index < 2 && !dataset)
                    }
                    onClick={() =>
                      setStage(["data", "train", "results"][index])
                    }
                  >
                    <span>
                      {index < activeStep ? (
                        <Icon name="check" size={13} />
                      ) : (
                        `0${index + 1}`
                      )}
                    </span>
                    {label}
                  </button>
                ))}
                <span className="steps-caption">
                  {stage === "data"
                    ? "Define your decision with labeled examples."
                    : stage === "train"
                      ? "Your examples teach the labels."
                      : "Made from your examples."}
                </span>
              </div>

              {tutorial ? <TutorialGuide tutorial={tutorial} stage={stage} ready={ready} loading={!dataset} busy={Boolean(busy)} training={training} failed={failed} predicted={tutorial.predicted} report={report}
                onReload={() => loadExample(tutorial.inputType === "image" ? "fish-images" : "fish-text", true)} onValidate={validate} onContinue={() => setStage("train")} onReview={reviewTutorialResults} onExit={exitTutorial} onFinish={finishTutorial} />
                : stage === "data" && !dataset && (showTutorialWelcome ? <TutorialWelcome busy={Boolean(busy) || Boolean(training)} onStart={startTutorial} onDismiss={dismissTutorialWelcome} /> : <div className="tutorial-launch"><button className="text-link" onClick={() => setShowTutorialWelcome(true)}>Training tutorial</button></div>)}

              {stage === "data" && (
                <>
                <div className="segmented modality-tabs" aria-label="Classifier input type">{[["text", "Text classification"], ["image", "Image classification"]].map(([value, title]) => <button key={value} className={inputType === value ? "selected" : ""} disabled={Boolean(busy)} onClick={() => {
                  if (inputType === value) return;
                  navigation.current += 1; setTutorial(null); setInputType(value); setDataset(null); setError("");
                  setOffline(Boolean(value === "image" ? workspace.image_encoder_cached : workspace.encoder_cached));
                }}>{title}</button>)}</div>
                <div className="workspace-grid">
                  {inputType === "image" ? <ImageDatasetBuilder key={`image-${draftVersion}`} draft={imageDraft} onDraftChange={setImageDraft} name={name} setName={setName} dataset={dataset} sampleLimit={plan.sample_limit} onSave={saveImageDataset} onImport={importImageZip} onInvalidate={() => setDataset(null)} mode={entryMode} onModeChange={changeEntryMode} working={Boolean(busy)} exampleContent={exampleContent} providedDataset={Boolean(dataset?.example_id)} onValidate={validate} /> : (
                  <TextDatasetBuilder key={`text-${draftVersion}`} draft={textDraft} onDraftChange={setTextDraft} name={name} setName={setName} dataset={dataset} sampleLimit={plan.sample_limit}
                    mode={entryMode} onModeChange={changeEntryMode} working={Boolean(busy)} onSave={saveTextDataset} onInvalidate={() => setDataset(null)}
                    importContent={<>
                    {!tutorial && <DatasetFilePicker format="CSV" filename={dataset?.filename} ready={ready} busy={Boolean(busy)} onFile={upload} onError={setError} sampleLimit={plan.sample_limit} />}
                    {dataset && (
                      <>
                        <div className="subsection-heading">
                          <h3>Match your columns</h3>
                          <span>Tell us what to read</span>
                        </div>
                        <div className="mapping-grid">
                          {[
                            ["text", "Text column"],
                            ["label", "Label column"],
                            ["group_id", "Group column (optional)"],
                            ["id", "ID column (optional)"],
                          ].map(([key, label]) => (
                            <label key={key}>
                              {label}
                              <select
                                aria-label={label}
                                value={mapping[key] || ""}
                                onChange={(e) => {
                                  setMapping({
                                    ...mapping,
                                    [key]: e.target.value,
                                  });
                                  setDataset({ ...dataset, summary: null });
                                }}
                              >
                                <option value="">
                                  {["text", "label"].includes(key)
                                    ? "Select a column"
                                    : "Generate automatically"}
                                </option>
                                {dataset.columns.map((column) => (
                                  <option key={column}>{column}</option>
                                ))}
                              </select>
                            </label>
                          ))}
                        </div>
                        <p className="mapping-note">
                          Use a shared group ID for paraphrases or template
                          variants so they stay together during evaluation.
                        </p>
                        {!ready && (
                          <button
                            className="button secondary validate-button"
                            onClick={validate}
                            disabled={Boolean(busy)}
                          >
                            <Icon name="check" size={16} />{" "}
                            {busy || "Validate dataset"}
                          </button>
                        )}
                        <div className="subsection-heading preview-heading">
                          <h3>A peek at your dataset</h3>
                          <span>
                            First {Math.min(dataset.preview.length, 5)} examples
                          </span>
                        </div>
                        <div className="table-scroll">
                          <table className="preview-table">
                            <thead>
                              <tr>
                                <th>TEXT</th>
                                <th>LABEL</th>
                              </tr>
                            </thead>
                            <tbody>
                              {dataset.preview.slice(0, 5).map((row, index) => (
                                <tr key={index}>
                                  <td>{row[mapping.text] || "—"}</td>
                                  <td>
                                    <span
                                      className="label-chip"
                                      style={{
                                        "--chip":
                                          COLORS[
                                            Math.max(
                                              0,
                                              labels.indexOf(
                                                row[mapping.label],
                                              ),
                                            ) % COLORS.length
                                          ],
                                      }}
                                    >
                                      {row[mapping.label] || "—"}
                                    </span>
                                  </td>
                                </tr>
                              ))}
                            </tbody>
                          </table>
                        </div>
                      </>
                    )}
                    </>}
                    exampleContent={exampleContent} />
                  )}
                  <aside className="right-column">
                    <section className="panel summary-panel">
                      <div className="panel-heading">
                        <h2>
                          {ready ? "Looking good." : "A simple starting point"}
                        </h2>
                        {ready ? (
                          <span className="section-tag">VALIDATED</span>
                        ) : (
                          <Icon name="layers" size={20} />
                        )}
                      </div>
                      {ready ? (
                        <>
                          <div className="dataset-numbers">
                            <div>
                              <strong>{dataset.summary.messages}</strong>
                              <span>EXAMPLES</span>
                            </div>
                            <div>
                              <strong>{labels.length}</strong>
                              <span>LABELS</span>
                            </div>
                            <div>
                              <strong>{dataset.summary.seed_groups}</strong>
                              <span>GROUPS</span>
                            </div>
                          </div>
                          <div className="distribution-title">
                            A LITTLE BALANCE CHECK
                          </div>
                          <div className="distribution">
                            {labels.map((label, i) => (
                              <div key={label}>
                                <div>
                                  <span>
                                    <i
                                      style={{
                                        background: COLORS[i % COLORS.length],
                                      }}
                                    />
                                    {label}
                                  </span>
                                  <strong>
                                    {dataset.summary.messages_by_label[label]}
                                  </strong>
                                </div>
                                <div className="bar-track">
                                  <i
                                    style={{
                                      width: `${(dataset.summary.messages_by_label[label] / dataset.summary.messages) * 100}%`,
                                      background: COLORS[i % COLORS.length],
                                    }}
                                  />
                                </div>
                              </div>
                            ))}
                          </div>
                          <div className="ready-note">
                            <Icon name="check" size={16} /> Validated and ready
                            to train
                          </div>
                          <button
                            className="button primary full-width"
                            onClick={() => setStage("train")}
                            disabled={Boolean(busy)}
                          >
                            Continue to training <Icon name="arrow" size={17} />
                          </button>
                        </>
                      ) : (
                        <>
                          <p className="summary-intro">
                            {inputType === "image" ? "Two classes are enough. Add at least three independent images per class for training and evaluation; five or more are recommended. Related images count as one group." : entryMode === "manual" ? "Create at least two classes and add text samples for each. Three independent examples per class are required for training and evaluation." : "All you need is a text column and a label column."}
                          </p>
                          {inputType !== "image" && entryMode === "import" && <div className="csv-example">
                            <div>
                              <span>text</span>
                              <span>label</span>
                            </div>
                            <div>
                              <span>Where is my order?</span>
                              <span>shipping</span>
                            </div>
                            <div>
                              <span>I need an invoice.</span>
                              <span>billing</span>
                            </div>
                            <div>
                              <span>The app won’t open.</span>
                              <span>technical</span>
                            </div>
                          </div>}
                          <div className="small-note">
                            <Icon name="info" size={16} />
                            <p>
                              {inputType === "image" ? "The image count is per class; you do not need three classes." : "Use at least 3 independent examples per label to run training and evaluation. More varied examples help your model learn."}
                            </p>
                          </div>
                          <button
                            className="button secondary full-width"
                            disabled
                          >
                            Continue to training <Icon name="arrow" size={16} />
                          </button>
                        </>
                      )}
                    </section>
                    <div className="margin-note">
                      <strong>One task. Your own decision labels.</strong>
                      <p>
                        Use categories for routing, two outcomes for yes/no checks, or ordered labels for scoring. Train one classifier for each task.
                      </p>
                    </div>
                  </aside>
                </div>
                </>
              )}

              {stage === "train" && (
                <div className="workspace-grid">
                  <section className="panel training-panel">
                    <div className="panel-heading">
                      <div>
                        <h2>
                          {training
                            ? "Learning your labels"
                            : failed
                              ? "Let’s try that again"
                              : "Train your decision model."}
                        </h2>
                        <p>
                          {training
                            ? "You can leave this view. Your run will continue in the workspace."
                            : "We’ll take care of selecting the classifier settings."}
                        </p>
                      </div>
                      <span className="section-number">02</span>
                    </div>
                    {training ? (
                      <div className="training-progress" aria-live="polite">
                        <div className="training-orbit">
                          <Icon name="layers" size={32} />
                        </div>
                        <h3>{PHASES[run.phase]}</h3>
                        <p>
                          {run.phase === "encoding" || run.phase === "loading"
                            ? "The first setup can take a few minutes."
                            : "Learning the patterns in your examples."}
                        </p>
                        <div className="progress-label">
                          <span>Automatic training</span>
                          <strong>{run.progress}%</strong>
                        </div>
                        <div
                          className="progress-track"
                          role="progressbar"
                          aria-label="Training progress"
                          aria-valuenow={run.progress}
                          aria-valuemin={0}
                          aria-valuemax={100}
                        >
                          <div style={{ width: `${run.progress}%` }} />
                        </div>
                        <div className="phase-list">
                          {[
                            "loading",
                            "encoding",
                            "validation",
                            "fitting",
                            "evaluation",
                          ].map((phase, i) => (
                            <span
                              key={phase}
                              className={
                                [
                                  "loading",
                                  "encoding",
                                  "validation",
                                  "fitting",
                                  "evaluation",
                                ].indexOf(run.phase) >= i
                                  ? "done"
                                  : ""
                              }
                            >
                              {phase === run.phase ? (
                                <span className="mini-spinner" />
                              ) : (
                                <Icon name="check" size={13} />
                              )}
                              {
                                [
                                  "Load",
                                  "Encode",
                                  "Validate",
                                  "Fit",
                                  "Evaluate",
                                ][i]
                              }
                            </span>
                          ))}
                        </div>
                      </div>
                    ) : (
                      <>
                        {failed && (
                          <div className="alert" role="alert">
                            <Icon name="info" size={18} />
                            <span>{run.error}</span>
                          </div>
                        )}
                        <div className="training-summary">
                          <span className="feature-icon"><Icon name="layers" size={23} /></span>
                          <div><h3>Ready to learn your labels</h3><p>We choose the training settings automatically and test your classifier on examples it hasn’t seen.</p></div>
                        </div>
                        <details className="advanced">
                          <summary>
                            Advanced settings <span>OPTIONAL</span>
                          </summary>
                          <label className="checkbox-field">
                            <input
                              type="checkbox"
                              checked={offline}
                              onChange={(e) => setOffline(e.target.checked)}
                            />
                            <span>
                              Use downloaded prediction files only
                              <small>
                                Enable after the first training run has downloaded the required files.
                              </small>
                            </span>
                          </label>
                          <label className="seed-field">
                            Random seed
                            <input
                              className="text-input"
                              type="number"
                              min="0"
                              max="4294967295"
                              value={seed}
                              onChange={(e) => setSeed(e.target.value)}
                            />
                          </label>
                        </details>
                        <div className="train-action">
                          <span>
                            <span className="status-dot" /> Training runs in your workspace
                          </span>
                          <button
                            className="button primary"
                            onClick={startTraining}
                            disabled={Boolean(busy)}
                          >
                            <Icon name="play" size={16} />
                            {busy ||
                              (failed ? "Retry training" : "Train classifier")}
                          </button>
                        </div>
                      </>
                    )}
                  </section>
                  <aside className="right-column">
                    <section className="panel summary-panel">
                      <div className="panel-heading">
                        <h2>Your training recipe</h2>
                        <Icon name="file" size={19} />
                      </div>
                      <dl className="recipe">
                        <div>
                          <dt>Classifier</dt>
                          <dd>{name || dataset?.name}</dd>
                        </div>
                        <div>
                          <dt>Examples</dt>
                          <dd>{dataset?.summary?.messages}</dd>
                        </div>
                        <div>
                          <dt>Labels</dt>
                          <dd>{dataset?.summary?.labels.length}</dd>
                        </div>
                        <div>
                          <dt>Training / test</dt>
                          <dd>80% / 20%*</dd>
                        </div>
                        <div>
                          <dt>Regularization</dt>
                          <dd>Selected automatically</dd>
                        </div>
                      </dl>
                      <p className="muted fine-print">
                        *Whole groups stay together, so the exact split can
                        vary. The test examples are kept out of training.
                      </p>
                    </section>
                    <div className="margin-note">
                      <strong>Your examples set the rules.</strong>
                      <p>
                        Training learns how to recognize your labels. You can review mistakes, try new {exampleUnit}, and use the result in your app.
                      </p>
                    </div>
                  </aside>
                </div>
              )}

              {stage === "results" && report && (
                <>
                  <div className="results-toolbar">
                    <div className="result-ready">
                      <span className="status-dot" /> Ready for predictions
                    </div>
                    <a className="button secondary small" href="#use-classifier">Use in your app <Icon name="arrow" size={16} /></a>
                  </div>
                  {model?.example && <p className="example-note">{model.description} This small example demonstrates the workflow; evaluate your own representative data before relying on predictions.</p>}
                  <div className="result-metrics">
                    <div className="metric-card">
                      <span>ACCURACY</span>
                      <strong>
                        {percent(metrics.accuracy)}
                        <Icon name="arrow" size={25} />
                      </strong>
                      <small>Correct predictions on the held-out set</small>
                    </div>
                    <div className="metric-card">
                      <span>MACRO F1</span>
                      <strong>{metrics.macro_f1.toFixed(3)}</strong>
                      <small>Equal weight for every label</small>
                    </div>
                    <div className="metric-card">
                      <span>TESTED ON</span>
                      <strong>
                        {metricMode === "seed_metrics"
                          ? report.test.seed_groups
                          : report.test.messages}
                        <em>
                          {metricMode === "seed_metrics" ? "groups" : exampleUnit}
                        </em>
                      </strong>
                      <small>
                        {report.train.messages} training {exampleUnit}
                      </small>
                    </div>
                  </div>
                  <div className="results-grid">
                    <section className="panel performance-panel">
                      <div className="panel-heading">
                        <div>
                          <h2>How each label performed</h2>
                          <p>How well does each label hold up?</p>
                        </div>
                        <div className="segmented" aria-label="Evaluation unit">
                          <button
                            className={
                              metricMode === "seed_metrics" ? "selected" : ""
                            }
                            onClick={() => setMetricMode("seed_metrics")}
                          >
                            By group
                          </button>
                          <button
                            className={
                              metricMode === "message_metrics" ? "selected" : ""
                            }
                            onClick={() => setMetricMode("message_metrics")}
                          >
                            By {imageModel ? "image" : "text"}
                          </button>
                        </div>
                      </div>
                      <div className="table-scroll">
                        <table className="performance-table">
                          <thead>
                            <tr>
                              <th>LABEL</th>
                              <th>PRECISION</th>
                              <th>RECALL</th>
                              <th>F1</th>
                              <th>TEST {metricMode === "seed_metrics" ? "GROUPS" : exampleUnit.toUpperCase()}</th>
                            </tr>
                          </thead>
                          <tbody>
                            {Object.entries(metrics.per_class).map(
                              ([label, values], i) => (
                                <tr key={label}>
                                  <td>
                                    <span
                                      className="table-dot"
                                      style={{
                                        background: COLORS[i % COLORS.length],
                                      }}
                                    />
                                    {label}
                                  </td>
                                  <td>{percent(values.precision)}</td>
                                  <td>{percent(values.recall)}</td>
                                  <td>
                                    <strong>{values.f1.toFixed(3)}</strong>
                                  </td>
                                  <td>{values.support}</td>
                                </tr>
                              ),
                            )}
                          </tbody>
                        </table>
                      </div>
                      <details className="result-details">
                        <summary>
                          Confusion matrix <Icon name="plus" size={15} />
                        </summary>
                        <p className="muted fine-print">
                          Rows are actual labels; columns are predicted labels.
                        </p>
                        <div className="table-scroll">
                          <table className="confusion-table">
                            <thead>
                              <tr>
                                <th>Actual ↓ / predicted →</th>
                                {metrics.confusion_matrix.labels.map(
                                  (label) => (
                                    <th key={label}>{label}</th>
                                  ),
                                )}
                              </tr>
                            </thead>
                            <tbody>
                              {metrics.confusion_matrix.values.map((row, i) => (
                                <tr key={i}>
                                  <th>{metrics.confusion_matrix.labels[i]}</th>
                                  {row.map((value, j) => (
                                    <td
                                      key={j}
                                      className={i === j ? "diagonal" : ""}
                                    >
                                      {value}
                                    </td>
                                  ))}
                                </tr>
                              ))}
                            </tbody>
                          </table>
                        </div>
                      </details>
                      <details className="result-details">
                        <summary>
                          Review mistakes{" "}
                          <span>{report.incorrect_predictions.length}</span>
                        </summary>
                        {report.incorrect_predictions.length ? (
                          <div className="mistake-list">
                            {report.incorrect_predictions.map((row, i) => (
                              <div key={i}>
                                {imageModel ? <img className="image-thumbnail" src={`/api/models/${model.id}/images/${row.id}`} alt={`${row.id}: actual ${row.label}`} loading="lazy" /> : <p>{row.text}</p>}
                                <small>
                                  Actual: <strong>{row.label}</strong> ·
                                  Predicted: <strong>{row.prediction}</strong>
                                </small>
                              </div>
                            ))}
                          </div>
                        ) : (
                          <p className="muted">
                            No mistakes on this holdout. Try more varied
                            examples to see how well it generalizes.
                          </p>
                        )}
                      </details>
                      <div className="small-note evaluation-note">
                        <Icon name="info" size={16} />
                        <p>
                          Results come from a small holdout. They describe these
                          examples, and can change with a different dataset.
                        </p>
                      </div>
                    </section>
                    {imageModel ? <ImagePlayground key={model.id} modelId={model.id} send={sendImages} tutorial={Boolean(tutorial)} onPredicted={() => setTutorial(current => current ? { ...current, predicted: true } : current)} /> : <section className="panel playground-panel">
                      <div className="panel-heading">
                        <div>
                          <span className="eyebrow accent">
                            TRY SOMETHING NEW
                          </span>
                          <h2>What would your model decide?</h2>
                        </div>
                        <Icon name="chat" size={23} />
                      </div>
                      <div className="segmented prediction-tabs">
                        <button
                          className={!batch ? "selected" : ""}
                          onClick={() => {
                            setBatch(false);
                            setPredictions(null);
                          }}
                        >
                          Single text
                        </button>
                        <button
                          className={batch ? "selected" : ""}
                          onClick={() => {
                            setBatch(true);
                            setPredictions(null);
                          }}
                        >
                          Batch
                        </button>
                      </div>
                      {tutorial && <div className="tutorial-samples"><button type="button" className="button secondary small" onClick={() => { setBatch(false); setText("Which pellets should I feed my fish?"); setPredictions(null); }}>Use sample text</button><small>Or write a message about feeding, water quality, or tank setup.</small></div>}
                      <form onSubmit={predict}>
                        <label
                          className="field-label"
                          htmlFor="prediction-text"
                        >
                          {batch
                            ? "ONE TEXT PER LINE · UP TO 100"
                            : "TEXT TO CLASSIFY"}
                        </label>
                        <textarea
                          id="prediction-text"
                          value={text}
                          onChange={(e) => setText(e.target.value)}
                          placeholder={
                            batch
                              ? "Enter your first text\nEnter another text\nAnd another…"
                              : "Write or paste a new example here…"
                          }
                          rows={5}
                        />
                        <button
                          className="button primary full-width"
                          disabled={predictionBusy || !text.trim()}
                        >
                          {predictionBusy ? (
                            <>
                              <span className="mini-spinner" /> Classifying…
                            </>
                          ) : (
                            <>
                              Classify {batch ? "texts" : "text"}
                              <Icon name="arrow" size={17} />
                            </>
                          )}
                        </button>
                      </form>
                      {predictionError && (
                        <p className="inline-error" role="alert">
                          {predictionError}
                        </p>
                      )}
                      <div aria-live="polite">
                        {predictions?.map((result, i) => (
                          <div className="prediction-result" key={i}>
                            {batch && (
                              <p className="batch-text">{result.text}</p>
                            )}
                            <div className="prediction-label">
                              <span>PREDICTED LABEL</span>
                              <strong>{result.label}</strong>
                            </div>
                            {Object.entries(result.probabilities)
                              .sort((a, b) => b[1] - a[1])
                              .map(([label, score]) => (
                                <div className="score-row" key={label}>
                                  <div>
                                    <span>{label}</span>
                                    <strong>{percent(score)}</strong>
                                  </div>
                                  <div className="bar-track">
                                    <i style={{ width: `${score * 100}%` }} />
                                  </div>
                                </div>
                              ))}
                          </div>
                        ))}
                      </div>
                      <p className="muted fine-print playground-note">
                        {predictions
                          ? "Scores are model probabilities, not calibrated confidence estimates."
                          : "Try a text the model hasn’t seen. It will choose one of its trained labels."}
                      </p>
                    </section>}
                  </div>
                  <div id="use-classifier"><DeveloperPanel key={model.id} model={{ ...model, input_type: report.input_type || "text", labels: Object.keys(report.seed_metrics.per_class) }} api={api} post={post} rateLimit={workspace.rate_limit} /></div>
                </>
              )}
            </>
          )}
          <footer className="page-footer">
            <span>
              {authenticated ? <><span className="status-dot" /> Your classifiers stay in your workspace.</> : "Train a classifier in Studio to get started."}
            </span>
            <span>sortfish · Studio</span>
          </footer>
        </main>
      </div>
    </div>
  );
}

function Root() {
  const [path, setPath] = useState(window.location.pathname);
  useEffect(() => {
    const changed = () => setPath(window.location.pathname);
    window.addEventListener("popstate", changed);
    return () => window.removeEventListener("popstate", changed);
  }, []);
  if (path === "/" || path === "/pricing") {
    return <Home onOpenStudio={() => {
      window.history.pushState({}, "", "/studio");
      setPath("/studio");
      window.scrollTo(0, 0);
    }} />;
  }
  return <App />;
}

createRoot(document.getElementById("root")).render(<Root />);
