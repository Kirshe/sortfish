import React, { useEffect, useState } from "react";
import "./home.css";
import { FishMark } from "./brand.jsx";

const FALLBACK_PLANS = [
  { id: "free", name: "Free", monthly_price_usd: 0, sample_limit: 20, description: "A small dataset. A real classifier.", available: true },
  { id: "pro", name: "Pro", monthly_price_usd: 19, sample_limit: 2000, description: "More examples for your next big idea.", available: false },
  { id: "business", name: "Business", monthly_price_usd: 79, sample_limit: 20000, description: "Room for your growing workflows.", available: false },
];

const DEMOS = {
  support: {
    title: "Support tickets", filename: "support-tickets.csv", labels: ["Billing", "Shipping", "Technical"],
    examples: [
      { text: "Could you send me the invoice for my order?", label: "Billing" },
      { text: "My parcel hasn’t arrived. Where is it?", label: "Shipping" },
      { text: "The app keeps crashing when I sign in.", label: "Technical" },
    ],
  },
  feedback: {
    title: "Customer feedback", filename: "customer-feedback.csv", labels: ["Feature request", "Praise", "Bug report"],
    examples: [
      { text: "I’d love to be able to export my reports as a PDF.", label: "Feature request" },
      { text: "This saved our team so much time. Thank you!", label: "Praise" },
      { text: "The save button stops working after I edit a name.", label: "Bug report" },
    ],
  },
  fish: {
    title: "Fish photos", filename: "fish-photos.zip", labels: ["Goldfish", "Clownfish"],
    examples: [
      { photo: "/example-images/goldfish-1.jpg", alt: "An orange goldfish", label: "Goldfish",
        credit: "Jackson Kusack", source: "https://commons.wikimedia.org/wiki/File:Carassius_auratus_197778318.jpg",
        license: "CC0", licenseUrl: "https://creativecommons.org/publicdomain/zero/1.0/" },
      { photo: "/example-images/clownfish-1.jpg", alt: "A striped clownfish", label: "Clownfish",
        credit: "Nick Hobgood", source: "https://commons.wikimedia.org/wiki/File:Amphiprion_ocellaris_(Clown_anemonefish)_by_Nick_Hobgood.jpg",
        license: "CC BY-SA 3.0", licenseUrl: "https://creativecommons.org/licenses/by-sa/3.0/" },
    ],
  },
};

function Arrow({ diagonal = false }) {
  return <span className="home-arrow" aria-hidden="true">{diagonal ? "↗" : "→"}</span>;
}

function Brand() {
  return <a className="home-brand" href="/" aria-label="sortfish home"><FishMark /><span>sort<span className="accent">fish</span></span></a>;
}

export function Home({ onOpenStudio }) {
  const [plans, setPlans] = useState(FALLBACK_PLANS);
  const [useCase, setUseCase] = useState("support");
  const [exampleIndex, setExampleIndex] = useState(0);
  const demo = DEMOS[useCase];
  const example = demo.examples[exampleIndex];
  const freeLimit = plans.find(plan => plan.id === "free")?.sample_limit || 20;
  useEffect(() => {
    let active = true;
    document.title = "sortfish — train your own text and image classifiers";
    fetch("/api/plans").then(response => {
      if (!response.ok) throw new Error("Plans unavailable");
      return response.json();
    }).then(data => { if (active && Array.isArray(data.plans) && data.plans.length) setPlans(data.plans); }).catch(() => {});
    if (window.location.pathname === "/pricing" || window.location.hash === "#pricing") {
      requestAnimationFrame(() => document.getElementById("pricing")?.scrollIntoView());
    }
    return () => { active = false; };
  }, []);
  function openStudio(event) {
    event.preventDefault();
    onOpenStudio();
  }
  function chooseUseCase(id) {
    setUseCase(id);
    setExampleIndex(0);
  }
  function openPreview(id) {
    chooseUseCase(id);
    document.getElementById(`home-demo-${id}`)?.focus();
  }
  return <div className="home">
    <a className="home-skip" href="#home-content">Skip to content</a>
    <header className="home-header"><div className="home-container home-nav">
      <Brand />
      <nav aria-label="Homepage navigation"><a href="#how-it-works">How it works</a><a href="#possibilities">Use cases</a><a href="#pricing">Pricing</a><a href="/api-reference">API docs <Arrow diagonal /></a></nav>
      <a className="home-button home-button-small" href="/studio" onClick={openStudio}>Open Studio <Arrow /></a>
    </div></header>
    <main id="home-content">
      <section className="home-container home-hero">
        <div className="home-hero-copy"><div className="home-kicker"><span /> START WITH A SMALL LABELED DATASET</div>
          <h1>Text and image classifiers.<br /><span>One task at a time.</span></h1>
          <p>Train on your own examples in Studio. Run Studio on infrastructure you control, or use the hosted workspace. Export a Python or ONNX bundle to make predictions offline on a CPU.</p>
          <div className="home-hero-actions"><a className="home-button" href="/studio" onClick={openStudio}>Build your first classifier <Arrow /></a><a className="home-text-link" href="#how-it-works">See how it works <span aria-hidden="true">↓</span></a></div>
          <p className="home-hero-fine"><span aria-hidden="true">✓</span> Start free · {freeLimit} samples per dataset · No card required</p>
        </div>
        <div className="home-demo-wrap" id="interactive-example">
          <div className="home-demo-caption"><span className="home-hand-arrow" aria-hidden="true">↙</span> A classifier made for one task</div>
          <div className="home-demo">
            <div className="home-demo-top"><span className="home-window-dots" aria-hidden="true"><i /><i /><i /></span><span>YOUR CLASSIFIER, AT WORK</span><span className="home-preview-badge">EXAMPLE</span></div>
            <div className="home-demo-body">
              <div className="home-demo-tabs" aria-label="Example use case">{Object.entries(DEMOS).map(([id, item]) => <button key={id} id={`home-demo-${id}`} className={useCase === id ? "selected" : ""} aria-pressed={useCase === id} onClick={() => chooseUseCase(id)}>{item.title}</button>)}</div>
              <div className="home-teaching-file"><span className="home-file-icon" aria-hidden="true">↥</span><div><strong>{demo.filename}</strong><small>Your examples, your categories</small></div><span className="home-file-check" aria-hidden="true">✓</span></div>
              <div className="home-demo-labels">{demo.labels.map((label, index) => <span className={`home-label home-label-${index}`} key={label}><i />{label}</span>)}</div>
              <div className="home-demo-connector" aria-hidden="true"><span />↓<span /></div>
              <div className="home-example-input"><span className="home-small-label">{example.photo ? "A NEW IMAGE COMES IN" : "A NEW TEXT COMES IN"}</span>{example.photo ? <img className="home-example-photo" src={example.photo} alt={example.alt} /> : <><p key={`${useCase}-${exampleIndex}`}>{example.text}</p><span className="home-message-icon" aria-hidden="true">↵</span></>}</div>
              <div className="home-example-result" aria-live="polite" aria-atomic="true"><span><span className="home-result-check" aria-hidden="true">✓</span> Returns a label.</span><strong>{example.label} <Arrow /></strong></div>
              <div className="home-example-choices"><span>TRY ANOTHER</span>{demo.examples.map((item, index) => <button key={item.label} aria-label={`Try ${item.label.toLowerCase()} example`} aria-pressed={index === exampleIndex} className={index === exampleIndex ? "selected" : ""} onClick={() => setExampleIndex(index)}>{item.label}</button>)}</div>
            </div>
          </div>
          <p className="home-demo-note">Illustrative preview with preset results, not live predictions.</p>
          {example.credit && <p className="home-demo-note">Photo by <a href={example.source}>{example.credit}</a> · <a href={example.licenseUrl}>{example.license}</a></p>}
          <span className="home-float-note" aria-hidden="true"><i>✦</i> Less sorting.<br /><strong>More doing.</strong></span>
        </div>
      </section>
      <div className="home-container home-proof-strip"><span>Your task. Your examples. Your labels.</span><div><span>✦ Self-host or use hosted Studio</span><span>↧ Offline CPU prediction</span><span>⌘ Optional hosted API</span></div></div>
      <section className="home-container home-how" id="how-it-works">
        <div className="home-section-heading"><div><span className="home-kicker">FROM LABELED EXAMPLES TO PREDICTIONS</span><h2>Pick a task.<br />Train and test it.</h2></div><p>Choose the labels your workflow needs, then review results on held-out examples before using the classifier in your app.</p></div>
        <div className="home-steps">
          <article><div className="home-step-top"><span>01</span><span>ADD LABELED EXAMPLES</span></div><div className="home-mini-csv"><div><span>Text CSV</span><span>Image ZIP</span></div><div><span>text,label</span><b>One folder per label</b></div><div><span>“Send an invoice”,billing</span><b>cat/one.jpg</b></div><div><span>“Where’s my parcel?”,shipping</span><b>dog/two.png</b></div></div><h3>Start with a small dataset.</h3><p>For images, zip one folder per label. For text, use a CSV with a text and label column. You can also add examples by hand.</p></article>
          <article><div className="home-step-top"><span>02</span><span>TRAIN & EVALUATE</span></div><div className="home-mini-training"><span className="home-training-ring" aria-hidden="true">✦</span><div><strong>A classifier for your task.</strong><span>Train → Evaluate → Try it out</span></div><span className="home-training-check" aria-hidden="true">✓</span></div><h3>Choose where training runs.</h3><p>Run Studio yourself to control where datasets are stored and training runs. If you use hosted Studio, your examples are uploaded to the hosted workspace.</p></article>
          <article><div className="home-step-top"><span>03</span><span>PUT IT TO WORK</span></div><div className="home-mini-shipping"><div><span aria-hidden="true">↧</span> Export</div><i>or</i><div><span aria-hidden="true">⌘</span> API</div></div><h3>Run offline or call an API.</h3><p>Use a standalone Python or ONNX bundle on your own CPU once dependencies are installed. Or send prediction inputs to the hosted API.</p></article>
        </div>
      </section>
      <section className="home-usecases" id="possibilities"><div className="home-container"><div className="home-section-heading"><div><span className="home-kicker">CLASSIFY TEXT OR IMAGES</span><h2>What could you sort?</h2></div><p>Sort photos by what they show, route support tickets, or triage feedback. Train a separate classifier for each task.</p></div>
        <div className="home-usecase-grid">{[
          ["fish", "01", "Sort photos by what they show.", "Label photos by species, product type, or any other category you can show with examples.", "image classification", "goldfish", "clownfish"],
          ["support", "02", "Route support tickets.", "Send incoming tickets to billing, shipping, or technical support.", "text classification", "billing", "shipping", "technical"],
          ["feedback", "03", "Triage customer feedback.", "Separate bug reports, feature requests, and the kind words worth keeping.", "text classification", "bug report", "feature request", "praise"],
        ].map(([id, number, title, description, ...labels]) => <button className="home-usecase" key={id} onClick={() => openPreview(id)}><span className="home-usecase-number">{number}<Arrow diagonal /></span><h3>{title}</h3><p>{description}</p><div>{labels.map(label => <span key={label}>{label}</span>)}</div><small>Explore the example <Arrow /></small></button>)}</div>
      </div></section>
      <section className="home-container home-developer"><div><span className="home-kicker">STANDALONE PYTHON AND ONNX</span><h2>Run predictions<br /><span>without a connection.</span></h2><p>Both exports include the prediction weights, preprocessing, labels, and example code. After installing dependencies, run text or image predictions on a CPU without an account or a connection to sortfish.</p><a className="home-text-link" href="/api-reference">See the hosted API option <Arrow /></a></div><div className="home-terminal"><div className="home-terminal-top"><span className="home-window-dots" aria-hidden="true"><i /><i /><i /></span><span>predict_local.py</span><span>PYTHON OR ONNX BUNDLE</span></div><pre><code><span className="home-code-purple">from</span> classifier <span className="home-code-purple">import</span> Classifier{"\n\n"}<span className="home-code-muted"># Load the extracted bundle once.</span>{"\n"}classifier = Classifier(<span className="home-code-green">"./my-classifier"</span>){"\n\n"}results = classifier.predict([{"\n"}    <span className="home-code-green">"Please send me an invoice."</span>{"\n"}]){"\n\n"}<span className="home-code-purple">print</span>(results[0][<span className="home-code-green">"label"</span>]){"\n"}<span className="home-code-muted"># billing — for this example classifier</span></code></pre><div className="home-terminal-bottom"><span>● Includes weights and preprocessing</span><span>OFFLINE AFTER SETUP</span></div></div></section>
      <section className="home-container home-pricing" id="pricing"><div className="home-pricing-heading"><span className="home-kicker">START SMALL. MAKE SOMETHING USEFUL.</span><h2>A plan for your next idea.</h2><p>Train and evaluate your first classifier for free. Larger dataset plans are coming soon.</p></div>
        <div className="home-pricing-grid">{plans.map(plan => <article className={`home-price-card ${plan.id === "pro" ? "featured" : ""}`} key={plan.id}>{plan.id === "pro" && <div className="home-price-ribbon">ROOM TO GROW</div>}<div className="home-price-title"><h3>{plan.name}</h3>{!plan.available && <span>COMING SOON</span>}</div><p>{plan.description}</p><div className="home-price"><strong>${plan.monthly_price_usd}</strong><span>/ month</span></div><div className="home-sample-limit"><strong>{plan.sample_limit.toLocaleString("en-US")}</strong> samples per dataset</div><ul><li>Custom decision labels</li><li>Training & evaluation in Studio</li><li>Hosted API with private keys</li><li>Complete Python & ONNX exports</li></ul>{plan.available ? <a className="home-button" href="/studio" onClick={openStudio}>Start building free <Arrow /></a> : <><button className="home-button" disabled>{plan.name} is coming soon</button><a className="home-plan-free-link" href="/studio" onClick={openStudio}>Start with Free in the meantime <Arrow /></a></>}</article>)}</div>
        <p className="home-pricing-note">USD per month. Paid plans are a preview; subscriptions and payments aren’t available yet. Free includes up to {freeLimit} labeled texts or images per dataset.</p>
      </section>
      <section className="home-container home-faq"><div><span className="home-kicker">A FEW THINGS YOU MIGHT BE WONDERING</span><h2>Good questions.</h2><p>Need the technical details?<br /><a href="/api-reference">They’re right over here. <Arrow /></a></p></div><div>{[
        ["What counts as a sample?", `One labeled image or one CSV record containing a text and its label is one sample. Each dataset contains text or images. Free supports up to ${freeLimit} samples in each dataset. The header and empty lines do not count. Quoted text can span multiple lines and still counts as one sample.`],
        ["Do I need to know machine learning?", "No. Bring labeled examples and start training. Studio chooses the training settings and shows you how the classifier performs on held-out examples."],
        ["How do I prepare an image dataset?", "The simplest ZIP has one folder per label with images directly inside, such as cat/one.jpg and dog/two.png. If you need to keep related photos together during evaluation, use a CSV manifest in the ZIP or assign groups when adding images by hand."],
        ["What decisions can I build?", "Train categories for routing, two outcomes for a yes/no task, or ordered labels for scoring. Each text or image has one label. For image tasks, start with at least five varied images per label. Each label needs at least three independent example groups for the default evaluation; use representative data to assess real-world quality."],
        ["Where does my training data go?", "Studio uploads examples to the deployment you connect to and runs training there. To control where datasets are stored and training runs, deploy Studio yourself."],
        ["Can I run my classifier without this service?", "Yes. Python and ONNX bundles include the weights, text tokenization or image preprocessing, and a standalone loader. After installing the dependencies, both formats run predictions offline on a CPU."],
        ["Can I change the task with instructions?", "Each model learns one task from your examples. API instructions describe that task; they do not change it. Questions must map to the trained labels. Probability scores are not calibrated confidence estimates."],
        ["Can I upgrade today?", "The Free plan is ready to use. Pro and Business pricing is a preview while paid subscriptions are being prepared. There is no payment collection or automatic upgrade yet."],
      ].map(([question, answer]) => <details key={question}><summary>{question}<span aria-hidden="true">+</span></summary><p>{answer}</p></details>)}</div></section>
      <section className="home-container home-last-call"><span className="home-spark" aria-hidden="true">✦</span><h2>Start with one task.</h2><p>Bring a few labeled examples and train a classifier for your workflow.</p><a className="home-button" href="/studio" onClick={openStudio}>Make your first classifier <Arrow /></a><small>Free to start. Yours to build on.</small></section>
    </main>
    <footer className="home-container home-footer"><Brand /><span>Text and image classifiers trained on your examples.</span><div><a href="/#pricing">Pricing</a><a href="/api-reference">API reference</a><a href="/studio" onClick={openStudio}>Open Studio <Arrow /></a></div></footer>
  </div>;
}
