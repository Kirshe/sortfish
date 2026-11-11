import React from "react";

const DISMISSED_KEY = "sortfish.studioTutorial.dismissed";

export function tutorialWasDismissed() {
  try { return localStorage.getItem(DISMISSED_KEY) === "true"; }
  catch { return false; }
}

export function rememberTutorialDismissal() {
  try { localStorage.setItem(DISMISSED_KEY, "true"); }
  catch { /* The tutorial also works when browser storage is unavailable. */ }
}

export function TutorialWelcome({ onStart, onDismiss, busy }) {
  return <section className="panel tutorial-welcome" aria-labelledby="tutorial-welcome-title">
    <div className="panel-heading"><div><span className="eyebrow accent">A GUIDED FIRST RUN</span><h2 id="tutorial-welcome-title">Learn to train your first classifier.</h2><p>Follow a short tutorial with a fish dataset. Then use the same steps with your own text or images, for any task.</p></div><button className="text-link" disabled={busy} onClick={onDismiss}>Skip tutorial</button></div>
    <ol className="tutorial-overview"><li>Review examples</li><li>Validate labels</li><li>Train</li><li>Evaluate</li><li>Try predictions</li></ol>
    <div className="tutorial-choices">
      <button className="tutorial-choice" disabled={busy} onClick={() => onStart("image")}><strong>Image tutorial</strong><span>Sort goldfish and clownfish photos.</span><small>16 labeled images · 2 classes · fits Free</small><b>Start image tutorial →</b></button>
      <button className="tutorial-choice" disabled={busy} onClick={() => onStart("text")}><strong>Text tutorial</strong><span>Route aquarium messages by topic.</span><small>18 labeled texts · 3 classes · fits Free</small><b>Start text tutorial →</b></button>
    </div>
    <p className="muted fine-print">You’ll create and train a classifier in this workspace. Your first run may need a few minutes to download the prediction files.</p>
  </section>;
}

export function TutorialGuide({ tutorial, stage, ready, loading, busy, training, failed, predicted, report, onReload, onValidate, onContinue, onReview, onFinish, onExit }) {
  const image = tutorial.inputType === "image";
  const step = stage === "results" ? (predicted ? 4 : tutorial.reviewed ? 3 : 2) : stage === "train" ? 1 : 0;
  const steps = ["Dataset", "Train", "Evaluate", "Predict", "Use it"];
  let title, description;
  if (step === 0) {
    title = loading ? "Load your labeled examples." : ready ? "Your dataset is ready." : "Review and validate your examples.";
    description = loading ? "The example dataset will appear below. Loading does not start training." : image
      ? "Each photo is paired with goldfish or clownfish. A label is the answer you want the classifier to learn. Review the previews below; validation checks that the examples can be split for training and evaluation."
      : "Each message has a topic: feeding, water_quality, or tank_setup. Review the text and label columns below. Validation checks the labels and keeps related examples together during evaluation.";
  } else if (step === 1) {
    title = training ? "Your classifier is learning." : failed ? "Retry the training run." : "Train your own classifier.";
    description = training ? "Watch the progress below. Training uses part of the dataset and keeps other examples aside for evaluation." : "Select Train classifier below. Studio learns from the training examples, chooses its settings automatically, and evaluates the result on held-out examples. This creates a real classifier you can keep.";
  } else if (step === 2) {
    title = "Check how well it learned.";
    description = `The results below use ${report?.test?.messages || "held-out"} ${image ? "photos" : "messages"} kept out of training. Compare per-label results and inspect mistakes. This is a small tutorial dataset; its score does not establish performance on your own data.`;
  } else if (step === 3) {
    title = "Try a prediction.";
    description = image ? "Choose a sample photo in the playground below, then select Classify images. You can also upload a photo of your own. Samples from the tutorial dataset help you learn the controls; they are not an independent quality test." : "Choose Use sample text below, then select Classify text. Try your own wording too. The result chooses one of the trained labels; probability scores are not calibrated confidence.";
  } else {
    title = "You trained and tried your first classifier.";
    description = "Your classifier is saved in Your classifiers. Use Connect your decision model below to create a scoped API key or download a Python or ONNX bundle. You can now repeat this workflow with your own labeled data.";
  }
  return <section className="panel tutorial-guide" aria-labelledby="tutorial-guide-title">
    <div className="panel-heading"><div><span className="eyebrow accent">{image ? "IMAGE" : "TEXT"} TRAINING TUTORIAL</span><h2 id="tutorial-guide-title">{title}</h2></div><button className="text-link" disabled={busy} onClick={onExit}>Exit tutorial</button></div>
    <ol className="tutorial-progress" aria-label="Tutorial progress">{steps.map((label, index) => <li key={label} aria-current={step === index ? "step" : undefined} className={index <= step ? "active" : ""}><span>{index < step ? "✓" : index + 1}</span>{label}</li>)}</ol>
    <p>{description}</p>
    <div className="tutorial-actions">
      {step === 0 && (loading ? <button className="button secondary" disabled={busy} onClick={onReload}>{busy ? "Loading examples…" : "Load example dataset"}</button> : ready ? <button className="button primary" disabled={busy} onClick={onContinue}>Continue tutorial →</button> : <button className="button primary" disabled={busy} onClick={onValidate}>{busy ? "Checking examples…" : "Validate example dataset"}</button>)}
      {step === 2 && <button className="button primary" onClick={onReview}>Try your classifier →</button>}
      {step === 4 && <><button className="button primary" onClick={() => onFinish(false)}>Finish tutorial</button><button className="button secondary" onClick={() => onFinish(true)}>Build with your own data</button></>}
    </div>
  </section>;
}
