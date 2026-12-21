"use strict";
const $ = (id) => document.getElementById(id);
const NAMES = { normal: "Normal", early: "Stage 1–2", stage3: "Stage 3", treated: "Laser-treated", rop: "ROP" };
const MEANING = {
  normal: "No sign of ROP in this photo.",
  early: "A line or ridge where the blood vessels stop.",
  stage3: "Abnormal vessels growing from the ridge.",
  treated: "Scars from earlier laser treatment.",
};
const DEPTH_TEXT = [
  "The first layers respond to edges, such as vessels and the ridge.",
  "Middle layers combine edges into larger shapes.",
  "The last layers respond to whole regions of the eye.",
];
const state = { source: "shenzhen", seed: 1, id: null, file: null, target: null, request: 0 };
const pct = (p) => (p > 0.995 && p < 1 ? ">99" : p < 0.005 && p > 0 ? "<1" : Math.round(p * 100)) + "%";

function el(tag, props = {}, ...kids) {
  const e = Object.assign(document.createElement(tag), props);
  e.append(...kids);
  return e;
}

/* choosing a photo */
async function loadThumbs(pickFirst) {
  const { photos } = await (await fetch(`/api/photos?source=${state.source}&seed=${state.seed}`)).json();
  $("thumbs").replaceChildren(...photos.map((id, i) => {
    const b = el("button", { className: "thumb", onclick: () => choose(id) },
      el("img", { src: `/api/photos/${id}.jpg`, alt: `Photo ${i + 1}` }));
    b.dataset.id = id;
    b.setAttribute("aria-pressed", id === state.id);
    return b;
  }));
  if (!photos.length) $("thumbs").replaceChildren(el("p", { className: "note", textContent: "These photos aren't on this computer. Run scripts/get_data.py, then prepare_data.py." }));
  else if (pickFirst) choose(photos[0]);
}
function markThumb() {
  document.querySelectorAll(".thumb").forEach((t) => t.setAttribute("aria-pressed", t.dataset.id === state.id));
}
function choose(id) { Object.assign(state, { id, file: null, target: null }); markThumb(); resetSliders(); analyse(true); }
function upload(file) { if (file) { Object.assign(state, { id: null, file, target: null }); markThumb(); resetSliders(); analyse(true); } }

/* asking the model */
async function analyse(isNew) {
  const ticket = ++state.request;
  const form = new FormData();
  if (state.file) form.append("file", state.file); else form.append("photo_id", state.id);
  for (const k of ["rotate", "brightness", "blur"]) form.append(k, $(k).value);
  if (state.target) form.append("target", state.target);
  $("lightbox").classList.add("busy");
  let r, problem;
  try {
    const res = await fetch("/api/analyse", { method: "POST", body: form });
    r = await res.json();
    if (!res.ok) problem = typeof r.detail === "string" ? r.detail : "The photo couldn't be examined.";
  } catch { problem = "The demo server isn't answering. Start it again with: python -m demo.app"; }
  if (ticket !== state.request) return; // a newer request replaced this one
  $("lightbox").classList.remove("busy");
  if (problem) return showProblem(problem);
  show(r, isNew);
}

function clearResult() {
  $("bars").replaceChildren(); $("truth").replaceChildren(); $("steps").replaceChildren();
  $("bars-note").hidden = true; $("heat").hidden = true;
  $("quality").className = "quality"; $("quality").textContent = "";
}
function showProblem(text) {
  clearResult();
  $("photo").hidden = true;
  $("verdict").replaceChildren(el("p", { className: "verdict-name", textContent: "No result" }), el("p", { className: "verdict-line", textContent: text }));
}

function show(r, isNew) {
  $("photo").src = r.prepared; $("photo").hidden = false;
  if (!r.probs) {
    clearResult();
    $("verdict").replaceChildren(
      el("p", { className: "verdict-name", textContent: "Not judged" }),
      el("p", { className: "verdict-line", textContent: changed()
        ? "After these changes it no longer looks like the retinal photos the model learned from, so it gives no answer. Press Reset to undo them."
        : "This doesn't look like the infant retinal photos the model learned from, so it gives no answer. Choose a retinal photo." }));
    return;
  }
  $("heat").src = r.attention; $("heat").hidden = false;
  $("heat-label").textContent = `Heatmap: areas pointing to ${NAMES[r.target]}`;

  const name = el("p", { className: "verdict-name", textContent: NAMES[r.predicted] });
  name.style.color = `var(--${r.predicted})`;
  $("verdict").replaceChildren(name,
    el("p", { className: "verdict-line", textContent: `${MEANING[r.predicted]} Chance of any ROP, treated or not: ${pct(r.any_rop)}.` }));
  if (r.low_confidence) $("verdict").append(el("p", { className: "unsure", textContent: "The model is unsure. A specialist should look at this one." }));

  renderBars(r);
  $("bars-note").hidden = false;

  const q = r.quality;
  $("quality").className = "quality" + (q.status === "good" ? "" : " warn");
  $("quality").textContent = q.status === "good"
    ? "Photo check passed: sharp enough, well lit, enough of the retina visible."
    : "Photo check: " + q.problems.join(" ");

  if (isNew) renderTruth(r);
  else if (!$("truth").childElementCount) renderTruth(r); // e.g. coming back from a refusal
  renderSteps(r);
}

function renderBars(r) {
  const names = Object.keys(r.probs);
  if (!$("bars").childElementCount) {
    $("bars").replaceChildren(...names.map((n) => {
      const fill = el("div", { className: "fill" });
      fill.style.background = `var(--${n})`;
      const b = el("button", { className: "bar", onclick: () => { state.target = n; if ($("opacity").value < 30) setOpacity(70); analyse(false); } },
        el("span", { textContent: NAMES[n] }), el("div", { className: "track" }, fill), el("span", { className: "pct" }));
      b.dataset.name = n;
      return b;
    }));
  }
  for (const b of $("bars").children) {
    const p = r.probs[b.dataset.name];
    b.querySelector(".fill").style.width = p * 100 + "%";
    b.querySelector(".pct").textContent = pct(p);
    b.setAttribute("aria-pressed", b.dataset.name === r.target);
  }
}

function renderTruth() {
  if (!state.id) return $("truth").replaceChildren(el("p", { className: "note", textContent: "Uploaded photo, so there is no specialist's label to compare with." }));
  const id = state.id;
  $("truth").replaceChildren(el("button", {
    className: "plain", textContent: "Show the specialist's label",
    onclick: async () => {
      const t = await (await fetch(`/api/photos/${id}/label`)).json();
      if (id !== state.id) return;
      const p = el("p", {}, "The specialist's label: ", el("b", { textContent: NAMES[t.label] }));
      if (t.source === "india") p.append(el("span", { className: "note", textContent: ". This set records only ROP or normal, not the stage." }));
      p.style.borderColor = t.label === "rop" ? "var(--ink)" : `var(--${t.label})`;
      $("truth").replaceChildren(p);
    },
  }));
}

function renderSteps(r) {
  const item = (src, title, text) => el("li", {}, el("img", { src, alt: "" }), el("b", { textContent: title }), el("span", { textContent: text }));
  const heat = el("li", {}, el("div", {}), el("b", { textContent: "Attention" }), el("span", { textContent: `Areas that raised the score for ${NAMES[r.target]}. Coarse: a 12 by 12 grid.` }));
  const box = heat.firstChild;
  box.style.cssText = "position:relative;aspect-ratio:1";
  const over = el("img", { src: r.attention, alt: "" });
  over.style.cssText = "position:absolute;inset:0;background:none;opacity:.85";
  box.append(el("img", { src: r.prepared, alt: "" }), over);
  $("steps").replaceChildren(
    item(r.original, "Original photo", `As supplied, ${r.original_size.join(" by ")} pixels.`),
    item(r.prepared, "Prepared", "Black border cut off, made square, resized to 384 by 384."),
    ...r.depths.map((d, i) => item(d.image, d.name, DEPTH_TEXT[i])), heat);
}

/* sliders */
const FORMAT = { rotate: (v) => `${v}°`, brightness: (v) => `${Math.round(v * 100)}%`, blur: (v) => (+v ? `${v} px` : "None") };
function label(k) { $(k + "-out").textContent = FORMAT[k]($(k).value); }
function resetSliders() { $("rotate").value = 0; $("brightness").value = 1; $("blur").value = 0; Object.keys(FORMAT).forEach(label); }
const changed = () => $("rotate").value != 0 || $("brightness").value != 1 || $("blur").value != 0;
let timer;
for (const k of Object.keys(FORMAT)) $(k).addEventListener("input", () => {
  label(k); clearTimeout(timer);
  if (state.id || state.file) timer = setTimeout(() => analyse(false), 120);
});
function setOpacity(v) { $("opacity").value = v; $("heat").style.opacity = v / 100; }
$("opacity").addEventListener("input", (e) => setOpacity(e.target.value));

/* controls */
$("reset").onclick = () => { resetSliders(); if (state.id || state.file) analyse(false); };
$("shuffle").onclick = () => { state.seed++; loadThumbs(false); };
$("source").onchange = (e) => { state.source = e.target.value; state.seed = 1; loadThumbs(true); };
$("file").onchange = (e) => { upload(e.target.files[0]); e.target.value = ""; };
let depth = 0;
addEventListener("dragenter", (e) => { e.preventDefault(); depth++; $("lightbox").classList.add("dropping"); });
addEventListener("dragover", (e) => e.preventDefault());
addEventListener("dragleave", () => { if (--depth <= 0) { depth = 0; $("lightbox").classList.remove("dropping"); } });
addEventListener("drop", (e) => { e.preventDefault(); depth = 0; $("lightbox").classList.remove("dropping"); upload(e.dataTransfer.files[0]); });

document.querySelectorAll(".tab").forEach((t) => t.onclick = () => {
  document.querySelectorAll(".tab").forEach((o) => o.removeAttribute("aria-current"));
  t.setAttribute("aria-current", "page");
  for (const v of ["examine", "results"]) $(v).hidden = v !== t.dataset.view;
  if (t.dataset.view === "results") renderResults();
});

/* results view: every number comes from the evaluation files */
const p0 = (v) => Math.round(v * 100) + "%";
const cell = ([mean, lo, hi]) => {
  const td = el("td", {}, p0(mean));
  if (p0(lo) !== p0(hi)) td.append(el("small", { textContent: `${p0(lo)} to ${p0(hi)}` }));
  return td;
};
function table(heads, rows) {
  return el("table", {}, el("thead", {}, el("tr", {}, ...heads.map((h) => el("th", { textContent: h, scope: "col" })))),
    el("tbody", {}, ...rows.map(([h, ...cells]) => el("tr", {}, el("th", { textContent: h, scope: "row" }), ...cells))));
}
const td = (t) => el("td", { textContent: t });

async function renderResults() {
  const box = $("results");
  const r = await (await fetch("/api/results")).json();
  const img = r.modes.image;
  if (!img || !r.confusion) return box.replaceChildren(el("p", { className: "claim", textContent: "No scores yet. Run scripts/run_all.py to produce them." }));
  const ext = r.external.image;
  const n = r.confusion.flat().reduce((a, b) => a + b, 0);

  const claim = el("section", {}, el("h2", { className: "claim", textContent:
    `On babies it had never seen, the model named the right stage in ${p0(img.image.accuracy[0])} of photos.` }),
    el("p", { textContent: `${n} test photos from the Shenzhen hospital. No baby appears in both training and test photos. Scores are averages over ${img.runs} separately trained models, with the lowest and highest underneath.` }));

  const head = el("tr", {}, el("th", { textContent: "Specialist said" }), ...r.labels.map((l) => el("th", { textContent: NAMES[l], scope: "col" })));
  const rows = r.confusion.map((row, i) => {
    const total = row.reduce((a, b) => a + b, 0) || 1;
    return el("tr", {}, el("th", { textContent: NAMES[r.labels[i]], scope: "row" }), ...row.map((v, j) => {
      const c = td(v), share = v / total;
      c.style.background = v ? `color-mix(in srgb, var(--${i === j ? "action" : "stage3"}) ${Math.round(15 + 75 * share)}%, white)` : "var(--mist)";
      if (share > 0.5) c.style.color = "#fff";
      return c;
    }));
  });
  const matrix = el("div", {}, el("h2", { textContent: "Where it gets mixed up" }),
    el("p", { textContent: "Each column is what the model answered. Blue is correct, red is a mistake. This is the model used in the demo." }),
    el("table", { className: "matrix" }, el("thead", {}, head), el("tbody", {}, ...rows)));

  const external = el("div", {}, el("h2", { textContent: "Photos from another hospital" }));
  if (ext) {
    const cams = { all: "both cameras", retcam: "RetCam camera", neo: "Neo camera" };
    external.append(
      el("p", { textContent: `${ext.all.n} photos from India that played no part in training. This set only says ROP or normal, so staging can't be checked here.` }),
      el("p", { textContent: img.image.any_rop_sensitivity[0] - ext.all.sensitivity[0] > 0.05
        ? `The model misses more here: it caught ${p0(ext.all.sensitivity[0])} of ROP photos, against ${p0(img.image.any_rop_sensitivity[0])} at the hospital it learned from. It would need training photos from more hospitals before real use.`
        : `It caught ${p0(ext.all.sensitivity[0])} of ROP photos here, close to the ${p0(img.image.any_rop_sensitivity[0])} at the hospital it learned from.` }),
      table(["", "ROP photos caught", "Normal photos cleared"], [
        ["Shenzhen test photos", cell(img.image.any_rop_sensitivity), cell(img.image.any_rop_specificity)],
        ...["all", "retcam", "neo"].filter((c) => ext[c]).map((c) => [`India, ${cams[c]} (${ext[c].n})`, cell(ext[c].sensitivity), cell(ext[c].specificity)]),
      ]));
  } else external.append(el("p", { textContent: "The Indian photos aren't on this computer, so this check hasn't been run." }));

  const fus = r.modes.fusion;
  const abl = el("section", {});
  if (fus) {
    const gap = fus.image.macro_f1[0] - img.image.macro_f1[0];
    const overlap = fus.image.macro_f1[1] <= img.image.macro_f1[2] && img.image.macro_f1[1] <= fus.image.macro_f1[2];
    abl.append(el("h2", { textContent: "Do birth details help?" }),
      el("p", { textContent: overlap
        ? "We also trained models that get gestational age, birth weight and sex. The two ranges overlap, so these runs don't show a real gain. The demo uses the photo-only model."
        : `We also trained models that get gestational age, birth weight and sex. They scored ${gap > 0 ? "higher" : "lower"} in every run. The demo uses the photo-only model.` }),
      table(["", "Right stage", "Average score across stages (macro-F1)", "ROP photos caught"],
        [["Photo only", img], ["Photo and birth details", fus]].map(([t, m]) => [t, cell(m.image.accuracy), cell(m.image.macro_f1), cell(m.image.any_rop_sensitivity)])));
  }

  const limits = el("section", {}, el("h2", { textContent: "What this doesn't show" }), el("ul", {}, ...[
    "The training photos come from one hospital and were chosen after the fact, so real screening will be harder.",
    "The model doesn't judge the zone or plus disease, and doctors need both to decide on treatment.",
    "Stages 1 and 2 are one group.",
    "The heatmap shows where the model looked, not proof of disease.",
  ].map((t) => el("li", { textContent: t }))));

  box.replaceChildren(claim, el("section", { className: "split" }, matrix, external), abl, limits);
}

resetSliders();
loadThumbs(true);
