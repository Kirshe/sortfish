import React, { useEffect, useState } from "react";
import "./home.css";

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
  leads: {
    title: "Sales enquiries", filename: "sales-enquiries.csv", labels: ["Pricing", "Demo request", "Partnership"],
    examples: [
      { text: "What would a subscription cost for our team?", label: "Pricing" },
      { text: "Could we book a walkthrough next Tuesday?", label: "Demo request" },
      { text: "We’d like to integrate your product with ours.", label: "Partnership" },
    ],
  },
};

function Arrow({ diagonal = false }) {
  return <span className="home-arrow" aria-hidden="true">{diagonal ? "↗" : "→"}</span>;
}

function Brand() {
  return <a className="home-brand" href="/" aria-label="sorteazy home"><span className="brand-icon" aria-hidden="true"><i /><i /><i /><i /></span><span>sort<span className="accent">eazy</span></span></a>;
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
    document.title = "sorteazy — custom decisions for your software.";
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
  return <div className="home">
    <a className="home-skip" href="#home-content">Skip to content</a>
    <header className="home-header"><div className="home-container home-nav">
      <Brand />
      <nav aria-label="Homepage navigation"><a href="#how-it-works">How it works</a><a href="#possibilities">Use cases</a><a href="#pricing">Pricing</a><a href="/api-reference">API docs <Arrow diagonal /></a></nav>
      <a className="home-button home-button-small" href="/studio" onClick={openStudio}>Open Studio <Arrow /></a>
    </div></header>
    <main id="home-content">
      <section className="home-container home-hero">
        <div className="home-hero-copy"><div className="home-kicker"><span /> CUSTOM DECISION MODELS. BUILT FROM YOUR EXAMPLES.</div>
          <h1>Your examples.<br />Your decisions.<br /><span>Ready for code.</span></h1>
          <p>Build a custom decision model for your workflow. Train it on labeled text or images, then get predictions and probability scores your software can act on.</p>
          <div className="home-hero-actions"><a className="home-button" href="/studio" onClick={openStudio}>Build your first classifier <Arrow /></a><a className="home-text-link" href="#how-it-works">See how it works <span aria-hidden="true">↓</span></a></div>
          <p className="home-hero-fine"><span aria-hidden="true">✓</span> Start free · {freeLimit} samples per dataset · No card required</p>
        </div>
        <div className="home-demo-wrap" id="interactive-example">
          <div className="home-demo-caption"><span className="home-hand-arrow" aria-hidden="true">↙</span> A decision model made for your workflow</div>
          <div className="home-demo">
            <div className="home-demo-top"><span className="home-window-dots" aria-hidden="true"><i /><i /><i /></span><span>YOUR DECISION MODEL, AT WORK</span><span className="home-preview-badge">EXAMPLE</span></div>
            <div className="home-demo-body">
              <div className="home-demo-tabs" aria-label="Example use case">{Object.entries(DEMOS).map(([id, item]) => <button key={id} className={useCase === id ? "selected" : ""} aria-pressed={useCase === id} onClick={() => chooseUseCase(id)}>{item.title}</button>)}</div>
              <div className="home-teaching-file"><span className="home-file-icon" aria-hidden="true">↥</span><div><strong>{demo.filename}</strong><small>Your examples, your categories</small></div><span className="home-file-check" aria-hidden="true">✓</span></div>
              <div className="home-demo-labels">{demo.labels.map((label, index) => <span className={`home-label home-label-${index}`} key={label}><i />{label}</span>)}</div>
              <div className="home-demo-connector" aria-hidden="true"><span />↓<span /></div>
              <div className="home-example-input"><span className="home-small-label">A NEW TEXT COMES IN</span><p key={`${useCase}-${exampleIndex}`}>{example.text}</p><span className="home-message-icon" aria-hidden="true">↵</span></div>
              <div className="home-example-result" aria-live="polite" aria-atomic="true"><span><span className="home-result-check" aria-hidden="true">✓</span> Returns a structured choice.</span><strong>{example.label} <Arrow /></strong></div>
              <div className="home-example-choices"><span>TRY ANOTHER</span>{demo.examples.map((item, index) => <button key={item.label} aria-label={`Try ${item.label.toLowerCase()} example`} aria-pressed={index === exampleIndex} className={index === exampleIndex ? "selected" : ""} onClick={() => setExampleIndex(index)}>{item.label}</button>)}</div>
            </div>
          </div>
          <p className="home-demo-note">Illustrative preview. Your classifier learns from the examples you provide.</p>
          <span className="home-float-note" aria-hidden="true"><i>✦</i> Less sorting.<br /><strong>More doing.</strong></span>
        </div>
      </section>
      <div className="home-container home-proof-strip"><span>Your task. Your labels. Your decision model.</span><div><span>✦ Structured decisions</span><span>⌘ A hosted API</span><span>↧ Python + ONNX exports</span></div></div>
      <section className="home-container home-how" id="how-it-works">
        <div className="home-section-heading"><div><span className="home-kicker">FROM LABELED EXAMPLES TO SOFTWARE DECISIONS</span><h2>Define the task.<br />Train your decision model.</h2></div><p>Your examples define the decisions. Studio handles training and evaluation so you can inspect the results before connecting your app.</p></div>
        <div className="home-steps">
          <article><div className="home-step-top"><span>01</span><span>GIVE IT EXAMPLES</span></div><div className="home-mini-csv"><div><span>text</span><span>label</span></div><div><span>“Send me an invoice”</span><b>billing</b></div><div><span>“Where’s my parcel?”</span><b>shipping</b></div><div><span>“The app won’t open”</span><b>technical</b></div></div><h3>Bring your kind of examples.</h3><p>Add labeled text or images by hand, or import a text CSV or an image ZIP. Teach the categories your workflow needs.</p></article>
          <article><div className="home-step-top"><span>02</span><span>TEACH & TRY</span></div><div className="home-mini-training"><span className="home-training-ring" aria-hidden="true">✦</span><div><strong>A decision model, made for you.</strong><span>Train → Evaluate → Try it out</span></div><span className="home-training-check" aria-hidden="true">✓</span></div><h3>See what it’s learned.</h3><p>Train with a click. Review each label, inspect mistakes, and try text or images it hasn’t seen.</p></article>
          <article><div className="home-step-top"><span>03</span><span>PUT IT TO WORK</span></div><div className="home-mini-shipping"><div><span aria-hidden="true">⌘</span> API</div><i>or</i><div><span aria-hidden="true">↧</span> Export</div></div><h3>Make it part of your app.</h3><p>Send a state and typed questions to the decision API, or run your model with a complete Python or ONNX bundle.</p></article>
        </div>
      </section>
      <section className="home-usecases" id="possibilities"><div className="home-container"><div className="home-section-heading"><div><span className="home-kicker">ROUTE, SCREEN, AND PRIORITIZE TEXT</span><h2>Decisions your<br />workflows can use.</h2></div><p>Route tickets, screen messages, or score priority. Train a separate model for each task using representative examples.</p></div>
        <div className="home-usecase-grid">{[
          ["support", "01", "A calmer support inbox.", "Route incoming tickets to billing, shipping, or technical support.", "billing", "shipping", "technical"],
          ["feedback", "02", "Feedback you can act on.", "Separate bug reports, feature requests, and the kind words worth keeping.", "bug report", "feature request", "praise"],
          ["leads", "03", "A head start on every enquiry.", "Organize pricing questions, demo requests, and partnership conversations.", "pricing", "demo", "partnership"],
        ].map(([id, number, title, description, ...labels]) => <button className="home-usecase" key={id} onClick={() => { chooseUseCase(id); document.getElementById("interactive-example")?.scrollIntoView({ behavior: "smooth", block: "center" }); }}><span className="home-usecase-number">{number}<Arrow diagonal /></span><h3>{title}</h3><p>{description}</p><div>{labels.map(label => <span key={label}>{label}</span>)}</div><small>Explore the example <Arrow /></small></button>)}</div>
      </div></section>
      <section className="home-container home-developer"><div><span className="home-kicker">FOR THE PEOPLE WHO SHIP THINGS</span><h2>Structured answers.<br />Your application.<br /><span>Your control.</span></h2><p>Get a choice, a yes/no probability, or an ordered score from your trained labels. Combine results in code and evaluate thresholds on your own data.</p><a className="home-text-link" href="/api-reference">Meet the API <Arrow /></a></div><div className="home-terminal"><div className="home-terminal-top"><span className="home-window-dots" aria-hidden="true"><i /><i /><i /></span><span>your-next-great-idea.py</span><span>PYTHON EXPORT</span></div><pre><code><span className="home-code-purple">from</span> classifier <span className="home-code-purple">import</span> Classifier{"\n\n"}<span className="home-code-muted"># Load once. Make it part of your app.</span>{"\n"}classifier = Classifier(<span className="home-code-green">"./my-classifier"</span>){"\n\n"}results = classifier.predict([{"\n"}    <span className="home-code-green">"Please send me an invoice."</span>{"\n"}]){"\n\n"}<span className="home-code-purple">print</span>(results[0][<span className="home-code-green">"label"</span>]){"\n"}<span className="home-code-muted"># billing — for this example classifier</span></code></pre><div className="home-terminal-bottom"><span>● Your weights. Your preprocessing. Your labels.</span><span>API · PYTHON · ONNX</span></div></div></section>
      <section className="home-container home-pricing" id="pricing"><div className="home-pricing-heading"><span className="home-kicker">START SMALL. MAKE SOMETHING USEFUL.</span><h2>A plan for your next idea.</h2><p>Train, evaluate, and connect your first decision model for free. Larger dataset plans are coming soon.</p></div>
        <div className="home-pricing-grid">{plans.map(plan => <article className={`home-price-card ${plan.id === "pro" ? "featured" : ""}`} key={plan.id}>{plan.id === "pro" && <div className="home-price-ribbon">ROOM TO GROW</div>}<div className="home-price-title"><h3>{plan.name}</h3>{!plan.available && <span>COMING SOON</span>}</div><p>{plan.description}</p><div className="home-price"><strong>${plan.monthly_price_usd}</strong><span>/ month</span></div><div className="home-sample-limit"><strong>{plan.sample_limit.toLocaleString("en-US")}</strong> samples per dataset</div><ul><li>Custom decision labels</li><li>Training & evaluation in Studio</li><li>Hosted API with private keys</li><li>Complete Python & ONNX exports</li></ul>{plan.available ? <a className="home-button" href="/studio" onClick={openStudio}>Start building free <Arrow /></a> : <><button className="home-button" disabled>{plan.name} is coming soon</button><a className="home-plan-free-link" href="/studio" onClick={openStudio}>Start with Free in the meantime <Arrow /></a></>}</article>)}</div>
        <p className="home-pricing-note">USD per month. Paid plans are a preview; subscriptions and payments aren’t available yet. Free includes up to {freeLimit} labeled texts or images per dataset.</p>
      </section>
      <section className="home-container home-faq"><div><span className="home-kicker">A FEW THINGS YOU MIGHT BE WONDERING</span><h2>Good questions.</h2><p>Need the technical details?<br /><a href="/api-reference">They’re right over here. <Arrow /></a></p></div><div>{[
        ["What counts as a sample?", `One labeled image or one CSV record containing a text and its label is one sample. Each dataset contains text or images. Free supports up to ${freeLimit} samples in each dataset. The header and empty lines do not count. Quoted text can span multiple lines and still counts as one sample.`],
        ["Do I need to know machine learning?", "No. Bring examples with your labels, map the columns, and start training. Studio chooses the training settings and shows you how the classifier performs on held-out examples."],
        ["What decisions can I build?", "Train categories for routing, two outcomes for a yes/no task, or ordered labels for scoring. Each text or image has one label. For image tasks, start with at least five varied images per label. Each label needs at least three independent example groups for the default evaluation; use representative data to assess real-world quality."],
        ["Can I run my classifier without this service?", "Yes. Python and ONNX exports include the prediction weights, tokenizer, standalone loader, requirements, and sample code. After installing the dependencies, predictions can run offline."],
        ["Can I change the task with instructions?", "Each model learns one task from your examples. API instructions describe that task; they do not change it. Questions must map to the trained labels. Probability scores are not calibrated confidence estimates."],
        ["Can I upgrade today?", "The Free plan is ready to use. Pro and Business pricing is a preview while paid subscriptions are being prepared. There is no payment collection or automatic upgrade yet."],
      ].map(([question, answer]) => <details key={question}><summary>{question}<span aria-hidden="true">+</span></summary><p>{answer}</p></details>)}</div></section>
      <section className="home-container home-last-call"><span className="home-spark" aria-hidden="true">✦</span><h2>Build the decision<br />your software needs.</h2><p>Start with your examples. Put the result to work.</p><a className="home-button" href="/studio" onClick={openStudio}>Make your first classifier <Arrow /></a><small>Free to start. Yours to build on.</small></section>
    </main>
    <footer className="home-container home-footer"><Brand /><span>Custom decisions. Built from your examples.</span><div><a href="/#pricing">Pricing</a><a href="/api-reference">API reference</a><a href="/studio" onClick={openStudio}>Open Studio <Arrow /></a></div></footer>
  </div>;
}
