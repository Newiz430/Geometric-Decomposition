const $ = selector => document.querySelector(selector);
const plots = $("#plots");
const controls = $("#controls");
const purple = "#77669d";
const reducedMotion = matchMedia("(prefers-reduced-motion: reduce)");
const config = {displayModeBar: false, responsive: true, scrollZoom: true};
const webgl = Boolean(document.createElement("canvas").getContext("webgl"));
const state = {fig: 2, source: 0, group: 0, example: 0, mode: 0, model: 0, dataset: 0, epoch: 0, statistic: 0};
let paperFigure;

const orbit = $("#orbit");
const motion = $("#motion-toggle");
let playBackground = !reducedMotion.matches;
function syncBackground() {
  if (playBackground && !document.hidden) orbit.play().catch(() => {});
  else orbit.pause();
}
function motionLabel() {
  motion.title = orbit.paused ? "Play background video" : "Pause background video";
  motion.setAttribute("aria-label", motion.title);
  motion.firstElementChild.src = orbit.paused ? "icons/play.svg" : "icons/pause.svg";
}
orbit.onplay = orbit.onpause = motionLabel;
orbit.onerror = () => { motion.hidden = true; };
motion.onclick = () => {
  playBackground = orbit.paused;
  syncBackground();
};
document.addEventListener("visibilitychange", syncBackground);
reducedMotion.addEventListener("change", () => {
  playBackground = !reducedMotion.matches;
  syncBackground();
});
syncBackground();

// Each GD score follows its answer-distillation baseline in the same row.
for (const score of document.querySelectorAll("#results tbody td:nth-child(3n+1)")) {
  const difference = Number(score.textContent) - Number(score.previousElementSibling.textContent);
  const change = document.createElement("span");
  change.className = "delta " + (difference > 0 ? "gain" : difference < 0 ? "loss" : "");
  const arrow = difference > 0 ? "↑" : difference < 0 ? "↓" : "→";
  change.textContent = `(${arrow} ${Math.abs(difference).toFixed(2)})`;
  score.append(" ", change);
}

// Fade each block independently, including rows in the expanded question list.
document.querySelectorAll("header > *, #overview > *, .section-title, .tabs, aside, figure, #browse, #results > *")
  .forEach(block => block.classList.add("scroll-fade"));
let fadeFrame;
function scheduleFade() {
  if (fadeFrame || reducedMotion.matches) return;
  fadeFrame = requestAnimationFrame(() => {
    fadeFrame = null;
    const blocks = document.querySelectorAll(".scroll-fade");
    const levels = Array.from(blocks, block => {
      const {top, bottom, height} = block.getBoundingClientRect();
      if (!height) return "1";
      const range = Math.min(220, innerHeight * .3, height * .9);
      const visible = Math.min(bottom, innerHeight - top);
      return (.18 + .82 * Math.max(0, Math.min(1, visible / range))).toFixed(2);
    });
    blocks.forEach((block, i) => block.style.setProperty("--visibility", levels[i]));
  });
}
window.addEventListener("scroll", scheduleFade, {passive: true});
window.addEventListener("resize", scheduleFade);
reducedMotion.addEventListener("change", scheduleFade);
new ResizeObserver(scheduleFade).observe(document.body);

const overviewPanels = document.querySelectorAll("#overview-panels button");
const clearOverview = $("#overview-clear");

function showPanel(panel) {
  for (const button of overviewPanels) {
    const active = button === panel;
    button.setAttribute("aria-expanded", active);
    document.getElementById(button.getAttribute("aria-controls")).hidden = !active;
  }
  $("#overview-hint").hidden = Boolean(panel);
  clearOverview.hidden = !panel;
  if (panel) {
    const note = document.getElementById(panel.getAttribute("aria-controls"));
    note.scrollIntoView({block: "nearest"});
  }
}

for (const panel of overviewPanels) {
  panel.onclick = () => showPanel(panel.getAttribute("aria-expanded") === "true" ? null : panel);
}
clearOverview.onclick = () => {
  $("#overview-panels [aria-expanded=true]")?.focus({preventScroll: true});
  showPanel(null);
};
$("#overview").addEventListener("keydown", event => {
  if (event.key === "Escape" && !clearOverview.hidden) clearOverview.click();
});

function modelLabel(element, text) {
  const model = text.match(/\b(Llama|Qwen)\b/);
  if (!model) {
    element.textContent = text;
    return;
  }
  const icon = new Image();
  icon.className = "model-icon";
  icon.alt = "";
  icon.src = `icons/${model[0].toLowerCase()}.png`;
  element.replaceChildren(text.slice(0, model.index), icon, text.slice(model.index));
}

function choose(key, label, options) {
  const select = document.createElement("select");
  select.setAttribute("aria-label", label);
  const models = ["source", "statistic", "model"].includes(key);
  const richSelect = models && CSS.supports("appearance: base-select");
  if (models) {
    select.className = "model-select";
    if (richSelect) {
      const button = document.createElement("button");
      button.type = "button";
      button.append(document.createElement("selectedcontent"));
      select.append(button);
    } else {
      const logo = options[state[key]].includes("Qwen") ? "qwen" : "llama";
      select.style.setProperty("--logo", `url("icons/${logo}.png")`);
    }
  }
  for (const text of options) {
    const option = new Option(text);
    if (richSelect) modelLabel(option, text);
    select.add(option);
  }
  select.selectedIndex = state[key];
  select.onchange = () => {
    state[key] = select.selectedIndex;
    render();
    controls.querySelector(`[aria-label="${label}"]`).focus({preventScroll: true});
  };
  controls.append(select);
}

function describe(title, summary, figure, caption) {
  paperFigure = figure;
  $("#finding").textContent = title;
  $("#description").innerHTML = summary;
  modelLabel($("figcaption"), caption);
}

function legend(items) {
  $("#legend").innerHTML = items.map(([name, colors], i) => {
    if (!Array.isArray(colors)) {
      return `<span><svg viewBox="0 0 56 12" aria-hidden="true">
        <path fill="${colors}" d="M0 4.5H39V1L56 6L39 11V7.5H0Z"/>
      </svg>${name}</span>`;
    }
    // Use the plotted first and last step colors across both the line and nodes.
    const id = "chain-key-" + i;
    return `<span><svg viewBox="0 0 86 12" aria-hidden="true">
      <linearGradient id="${id}" gradientUnits="userSpaceOnUse" x1="5" x2="81">
        <stop stop-color="${colors[0]}"/><stop offset="1" stop-color="${colors.at(-1)}"/>
      </linearGradient>
      <g fill="url(#${id})">
        <path d="M5 5H68L65 2.5L76 6L65 9.5L68 7H5Z"/>
        <circle cx="5" cy="6" r="4.5"/><circle cx="43" cy="6" r="4.5"/><circle cx="81" cy="6" r="4.5"/>
      </g>
    </svg>${name}</span>`;
  }).join("");
}

function paperImage(number, alt) {
  plots.style.setProperty("--columns", 1);
  $("#hint").textContent = "Original figure · Use the expand button to enlarge";
  $("#reset").hidden = true;
  $("#legend").textContent = `Figure ${number} · Paper original`;
  const image = new Image();
  image.src = `fig${number}.png`;
  image.alt = alt;
  plots.replaceChildren(image);
}

function taskName(id) {
  const name = id < 10 ? "Template 1" : id < 20 ? "Template 2" : "Control";
  return `${name} · Chain ${id % 10 + 1}`;
}

function stepText(text) {
  return text.replaceAll("&#x27;", "'").replaceAll("&quot;", '"')
    .replaceAll("&lt;", "<").replaceAll("&gt;", ">").replaceAll("&amp;", "&");
}

// Render the expressions in the MATH templates and controls as plain tooltip text.
function mathText(text) {
  return text.replace(/\$([^$]+)\$|\\\[(.*?)\\\]/gs, (_, inline, display) => {
    const expr = (inline ?? display)
      .replace(/\\boxed\{(.*)\}/g, "$1").replaceAll("\\frac{1}{2}", "½").replaceAll("\\frac{1}{4}", "¼")
      .replace(/\\d?frac\{([^{}]+)\}\{(\w+)\}/g, (_, a, b) => /^\w+$/.test(a) ? "("+a+"/"+b+")" : "("+a+")/"+b)
      .replaceAll("\\frac1{i}", "(1/i)").replace(/\\sqrt\[3\]\{([^{}]+)\}/g, "∛$1")
      .replace(/\^(?:\{([0-9x-]+)\}|([0-9x]))/g, (_, a, b) =>
        Array.from(a || b, c => "⁰¹²³⁴⁵⁶⁷⁸⁹ˣ⁻"["0123456789x-".indexOf(c)]).join(""))
      .replace(/_([123])/g, (_, i) => "₀₁₂₃"[i])
      .replaceAll("\\alpha", "α").replaceAll("\\beta", "β").replaceAll("\\gamma", "γ")
      .replaceAll("\\times", "×").replace(/\\leq?(?![A-Za-z])/g, "≤").replaceAll("\\cdot", "·")
      .replaceAll("\\lceil", "⌈").replaceAll("\\rceil", "⌉").replaceAll("\\%", "%")
      .replace(/\\(?:left|right)\b/g, "").replaceAll("\\dots", "…").replaceAll("\\in", "∈");
    return inline ? expr : " " + expr + " ";
  }).trim();
}

// Work on copies so hover labels and highlights never change the exported data.
function prepare(traces) {
  const copy = structuredClone(traces);
  // Fig. 5 exports the teacher segments, student segments, then both marker traces.
  const teacherSegments = state.fig === 5 ? copy.find(t => t.name === "Teacher").x.length - 1 : 0;
  for (const [index, trace] of copy.entries()) {
    let label;
    if (state.fig === 2) label = taskName(trace.meta.task_id);
    if (state.fig === 4) label = "Checkpoint " + trace.meta.checkpoint_label;
    if (state.fig === 5) label = trace.name ?? (index < teacherSegments ? "Teacher" : "Student");
    trace.meta.chainLabel = label;
    trace.hoverinfo = "text";
    if (trace.mode === "markers") {
      if (state.fig === 2) trace.hoverinfo = "none";
      trace.customdata = trace.text.map(s => {
        const step = stepText(s.match(/<br>step: (.*?)<br>student_accuracy:/s)?.[1] ?? "");
        return state.fig === 2 && state.source ? mathText(step) : step;
      });
      trace.text = trace.text.map((_, i) => `${label}<br>Step ${i+1}`);
    } else {
      trace.text = label;
    }
    if (state.fig === 2 && state.mode === 3) {
      // Tint the original control gradient while retaining its step progression.
      const tint = color => {
        const t = (parseInt(color.slice(1,3),16)-8)/150;
        return "rgb(" + [119,102,157].map(v => Math.round(v + (255-v)*.58*t)).join(",") + ")";
      };
      if (trace.marker) trace.marker.color = trace.marker.color.map(tint);
      if (trace.line) trace.line.color = trace.meta.trace_role === "segment" ? tint(trace.line.color) : purple;
      if (trace.colorscale) trace.colorscale = [[0,purple],[1,purple]];
    }
  }
  return copy;
}

const tip = $("#step-tip");
function hideStep() {
  tip.hidden = true;
  $("#readout .current")?.classList.remove("current");
}
window.addEventListener("scroll", hideStep, {passive: true});

function stepHover(plot) {
  let pointer;
  plot.addEventListener("pointermove", e => { pointer = e; }, true);
  plot.addEventListener("pointerleave", () => { pointer = null; hideStep(); });
  plot.addEventListener("pointerdown", hideStep, true);
  plot.on("plotly_unhover", hideStep);
  plot.on("plotly_hover", ({points}) => {
    hideStep();
    const point = points[0];
    if (!pointer || !point?.customdata || !plot.isConnected) return;
    const {chainLabel, task_id} = plot.data[point.curveNumber].meta;
    const step = point.pointNumber + 1;
    const title = document.createElement("strong");
    title.textContent = `${chainLabel} · Step ${step}`;
    tip.replaceChildren(title, point.customdata);
    tip.hidden = false;
    const {clientX: x, clientY: y} = pointer;
    const box = plot.getBoundingClientRect();
    const left = Math.min(Math.max(box.left, x - tip.offsetWidth / 2), box.right - tip.offsetWidth);
    const above = y - tip.offsetHeight - 14;
    const top = above >= 6 && (y < box.top + box.height / 2 || y + 16 + tip.offsetHeight > innerHeight)
      ? above : y + 16;
    tip.style.left = Math.max(6, left) + "px";
    tip.style.top = Math.max(6, top) + "px";
    const row = $("#readout [data-task='" + task_id + "'] li:nth-child(" + step + ")");
    row?.classList.add("current");
  });
}

function panel(title, traces, detail = "", scene = originalScene) {
  if (!webgl) return;
  const wrap = document.createElement("div");
  wrap.className = "panel";
  wrap.innerHTML = `<div class="plot"></div><strong>${title}</strong><small>${detail}</small>`;
  plots.append(wrap);
  const plot = wrap.firstChild;
  plot.addEventListener("pointerdown", disableRotation, true);
  plot.addEventListener("wheel", disableRotation, {capture: true, passive: true});
  // Fit each small panel without stretching individual axes.
  const view = structuredClone(scene);
  const distance = state.fig === 5 ? 1.94 : 1.57;
  view.camera = {eye: {x: distance, y: distance, z: distance}};
  for (const axis of ["xaxis", "yaxis", "zaxis"]) {
    view[axis].tickfont = {size: 10};
    view[axis].nticks = 4;
  }
  Plotly.newPlot(plot, traces, {
    scene: view, margin: {l: 0, r: 0, t: 0, b: 0}, showlegend: false,
    hovermode: "closest", hoverlabel: {font: {size: 12}, align: "left"}
  }, config).then(() => {
    if (plot.querySelector(".no-webgl")) {
      requestAnimationFrame(() => { if (plot.isConnected) fallback(); });
    }
  });
  if (state.fig === 2) {
    if (traces.some(t => t.mode === "markers")) stepHover(plot);
    return;
  }
  const caption = $("figcaption"), original = [...caption.childNodes];
  plot.on("plotly_hover", event => {
    const step = event.points[0]?.customdata;
    if (step) caption.textContent = step;
    else caption.replaceChildren(...original);
  });
  plot.on("plotly_unhover", () => { caption.replaceChildren(...original); });
}

function linkChains(onSelection) {
  const panels = plots.querySelectorAll(".plot");
  if (!panels.length) return;
  const singleEpoch = state.fig === 4 && state.epoch > 0;
  const clear = document.createElement("button");
  clear.hidden = true;
  $("#legend").append(clear);
  let selected = null;
  function highlight(label) {
    selected = label === selected ? null : label;
    onSelection?.(selected);
    clear.hidden = selected === null;
    const single = state.fig === 2 && !clear.hidden && !panels[1].data.some(t => t.meta.chainLabel === selected);
    clear.textContent = clear.hidden ? "" : `${label}${single ? " · Single state, no direction" : ""} · Clear ×`;
    for (const plot of panels) {
      if (singleEpoch) {
        // A single visible checkpoint has no other chains to dim.
        Plotly.restyle(plot, {"line.width": selected ? 8 : 5}, plot.data.flatMap((t,i) => t.mode === "lines" ? [i] : []));
      } else {
        const opacity = plot.data.map(t => selected === null || t.meta.chainLabel === selected ? 1 : .12);
        Plotly.restyle(plot, {opacity});
      }
    }
  }
  clear.onclick = () => highlight(null);
  for (const plot of panels) {
    // Plotly 3D can emit several click events on a single press, including during a drag.
    let hit, start;
    const chain = e => plot.data[e.points[0].curveNumber].meta.chainLabel;
    plot.on("plotly_hover", e => { hit = chain(e); });
    plot.on("plotly_unhover", () => { hit = null; });
    plot.on("plotly_click", e => { hit = chain(e); });
    plot.addEventListener("pointerdown", e => { start = e; });
    plot.addEventListener("click", e => {
      if (hit != null && start && Math.hypot(start.clientX-e.clientX, start.clientY-e.clientY) < 5) highlight(hit);
    });
  }
  return highlight;
}

function questionReader(chains = []) {
  const reader = $("#reader"), browse = $("#browse"), readout = $("#readout");
  const control = state.mode === 3;
  const questions = (state.source ? mathQuestions : gsmQuestions)[state.group];
  const steps = new Map(chains.filter(t => t.mode === "markers").map(t => [t.meta.task_id, t.customdata]));
  const templates = state.mode === 2 ? [0, 1] : [control ? 2 : state.mode];
  let current = 0, template = templates[0], selected, expanded = false;
  const highlight = linkChains(label => {
    const marker = chains.find(t => t.mode === "markers" && t.meta.chainLabel === label);
    selected = marker?.meta.task_id;
    if (marker) {
      current = selected % 10;
      template = Math.floor(selected / 10);
      expanded = false;
    }
    update();
    if (marker) {
      const top = reader.getBoundingClientRect().top;
      if (top < 0) reader.scrollIntoView({block: "start"});
      else if (top > innerHeight - 130) {
        window.scrollBy({top: top + Math.min(reader.offsetHeight + 12, innerHeight * .48) - innerHeight});
      }
    }
  });
  browse.innerHTML = "<span>Question</span>";
  browse.hidden = control;
  readout.replaceChildren();

  function pick(id) {
    if (highlight && selected !== id) {
      disableRotation();
      highlight(taskName(id));
    } else {
      current = id % 10;
      expanded = false;
      update();
    }
  }
  const buttons = questions.map((text, i) => {
    const button = document.createElement("button");
    button.textContent = i + 1;
    button.setAttribute("aria-label", "Question " + (i + 1));
    button.onclick = () => pick(template * 10 + i);
    browse.append(button);
    const row = document.createElement("article");
    row.className = "scroll-fade";
    readout.append(row);
    if (!control) {
      const question = document.createElement("div");
      question.innerHTML = `<strong>Question ${i+1}</strong><p></p>`;
      question.lastChild.textContent = state.source ? mathText(text) : text;
      row.append(question);
    }
    for (const t of templates) {
      const id = t * 10 + i;
      const solution = document.createElement("div");
      solution.dataset.task = id;
      const name = document.createElement(highlight ? "button" : "strong");
      name.textContent = taskName(id);
      if (highlight) {
        name.title = "Highlight this chain and its principal direction";
        name.onclick = () => pick(id);
      }
      const list = document.createElement("ol");
      const lines = chains.length ? steps.get(id) : mathSteps[state.group][id].map(mathText);
      for (const step of lines) {
        const li = document.createElement("li");
        li.textContent = step;
        list.append(li);
      }
      solution.append(name, list);
      row.append(solution);
    }
    return button;
  });
  const all = document.createElement("button");
  all.onclick = () => { expanded = !expanded; update(); };
  browse.append(all);
  function update() {
    reader.hidden = control && selected == null;
    all.textContent = expanded ? "Show one" : "Show all";
    all.setAttribute("aria-expanded", expanded);
    buttons.forEach((button, i) => {
      button.setAttribute("aria-pressed", !expanded && i === current);
      readout.children[i].hidden = !expanded && i !== current;
    });
    for (const button of readout.querySelectorAll("button")) {
      button.setAttribute("aria-pressed", Number(button.parentNode.dataset.task) === selected);
    }
    scheduleFade();
  }
  update();
}

function principal() {
  choose("source", "Dataset and model", ["GSM8K · Llama 3.1-8B-Instruct", "MATH · Llama 3.1-8B-Instruct",
    "MATH · Qwen 3-8B"]);
  choose("group", "Question group", ["Question group 1", "Question group 2", "Question group 3"]);
  choose("mode", "Comparison", ["Template 1", "Template 2", "Compare group", "Random control"]);
  const fig = [2, 7, 8][state.source];
  const group = (state.source ? mathGroups[state.source - 1] : groups)[state.group];
  const finding = "Principal directions can reflect shared reasoning logic";
  const [comparison, first, second, control] = group;
  const {chains,arrows} = [first, second, comparison, control][state.mode];
  const names = ["Reasoning template 1", "Reasoning template 2", "Random control"];
  const colors = ["#3b7ea1","#5bad8a",purple];
  const selected = [[0],[1],[0,1],[2]][state.mode];
  let summary = state.source ?
    "The mean resultant length (MRL) measures how strongly the principal vectors concentrate around a certain direction in the original high-dimensional space." :
    "In question groups #1–#3, the principal directions (green arrows) form nearly parallel clusters with high mean resultant lengths (MRL), indicating a common direction within each group.";
  if (state.mode === 2) {
    summary = "Although the two sets of chains correspond to the same questions and answers, the two principal-direction clusters point toward different directions.";
  } else if (state.mode === 3) {
    summary = "The control group contains 10 random samples from 100 jointly-PCAed questions. A principal direction requires at least two states.";
  }
  describe(finding, summary, fig,
    "Hover over a point to read a step. Click a chain or arrow to see the full reasoning below.");
  const trajectories = prepare(chains);
  const directions = prepare(arrows);
  const keys = selected.map(i => {
    const chain = trajectories.find(t => t.marker?.color.length > 1 && Math.floor(t.meta.task_id / 10) === i);
    return [state.mode < 2 ? "Latent reasoning chain" : names[i], chain.marker.color];
  });
  if (state.mode !== 2) keys.push(["Principal reasoning direction", directions.find(t => t.line).line.color]);
  legend(keys);
  panel("Latent reasoning chains", trajectories, "3D PCA projection");
  panel("Principal directions", directions,
    "Mean resultant length  " + selected.map(i => `<span style="color:${colors[i]}">${group[i+1].mrl.toFixed(2)}</span>`).join("  /  "));
  questionReader(trajectories);
}

// Sentence-level logical pivots, §2.2.
const pivotTypes = [
  ["Clarification", "#358e88", "steps that restate the goal or ground the current condition in the problem statement, including sentences with “I need to”, “the question is”, and “looking at”."],
  ["Inference", "#8962cf", "steps that derive a new intermediate consequence or carry out calculation, including sentences with “now”, “let me calculate”, “so we have”, and “this means”."],
  ["Transition", "#ca7836", "steps that redirect the reasoning path, including sentences with “but” and “however”."],
  ["Verification", "#507ddd", "steps that check, verify, or correct a previous derivation, including sentences with “check”, “double-check”, “verify”, and “make sure”."],
  ["Conclusion", "#ce4564", "the final steps that produce the answer, e.g., “I think that’s it”, “the answer should be”, and “now produce final answer”."]
];

function pivotColors() {
  const dark = document.documentElement.dataset.theme === "dark";
  return {
    bars: dark ? ["#518b86", "#a576eb", "#ae7548", "#657ed5", "#e77f9b"] : pivotTypes.map(t => t[1]),
    text: dark ? "#1d1d1d" : "#ffffff",
    ticks: dark ? "#e8e8e8" : "#2a3f5f"
  };
}

function setTheme(theme) {
  document.documentElement.dataset.theme = theme;
  const toggle = $("#theme-toggle");
  toggle.title = theme === "dark" ? "Switch to light mode" : "Switch to dark mode";
  toggle.setAttribute("aria-label", toggle.title);
  const bars = state.fig === 3 && $("#plots > .plot");
  if (bars) {
    const colors = pivotColors();
    document.querySelectorAll(".pivot-type i").forEach((icon, i) => { icon.style.background = colors.bars[i]; });
    Plotly.update(bars, {"marker.color": colors.bars, "textfont.color": colors.text}, {"font.color": colors.ticks});
  }
}

setTheme(document.documentElement.dataset.theme);
$("#theme-toggle").onclick = () => {
  themeChoice = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
  try { localStorage.setItem("reasoning-theme", themeChoice); } catch {}
  setTheme(themeChoice);
};
systemDark.addEventListener("change", e => {
  if (!themeChoice) setTheme(e.matches ? "dark" : "light");
});

function pivotLegend(colors) {
  const labels = $("#legend"), caption = $("figcaption");
  const axis = document.createElement("span");
  axis.className = "pivot-axis";
  axis.textContent = "Orthogonal displacement";
  const summary = document.createElement("span");
  summary.textContent = caption.textContent;
  const notes = pivotTypes.map(([name, , definition]) => {
    const note = document.createElement("span");
    note.innerHTML = `<strong>${name}</strong> · ${definition}`;
    return note;
  });
  caption.replaceChildren(axis, summary, ...notes);
  let pinned = -1;
  function show(index = pinned) {
    summary.setAttribute("aria-hidden", index >= 0);
    notes.forEach((note, i) => note.setAttribute("aria-hidden", i !== index));
  }
  function pin(index) {
    pinned = pinned === index ? -1 : index;
    buttons.forEach((button, i) => button.setAttribute("aria-pressed", i === pinned));
    show();
  }
  const buttons = pivotTypes.map(([name], i) => {
    const button = document.createElement("button");
    button.className = "pivot-type";
    button.setAttribute("aria-pressed", "false");
    button.innerHTML = `<i style="background:${colors.bars[i]}"></i>${name}`;
    button.onmouseenter = button.onfocus = () => show(i);
    button.onmouseleave = button.onblur = () => show();
    button.onclick = () => pin(i);
    button.onkeydown = event => { if (event.key === "Escape") pin(-1); };
    return button;
  });
  labels.replaceChildren(...buttons);
  show();
}

function orthogonal() {
  choose("statistic", "Model", ["Llama 3.1-8B-Instruct", "Qwen 3-8B"]);
  const fig = state.statistic ? 10 : 3;
  const rows = pivots[state.statistic];
  describe("Orthogonal displacement by logical pivot",
    `We rank reasoning steps by orthogonal displacement. From the top 10% to the bottom 10%, transition pivots decrease from ${rows[0][2]}% to ${rows[6][2]}%, while inference pivots increase from ${rows[0][1]}% to ${rows[6][1]}%.`,
    fig, "MATH · Proportion of pivots among reasoning steps with different levels of orthogonal displacement.");
  $("#reset").hidden = true;
  $("#hint").textContent = "Hover over a pivot type for its definition · Click to pin";
  const colors = pivotColors();
  pivotLegend(colors);
  const bars = document.createElement("div");
  bars.className = "plot";
  plots.append(bars);
  const data = pivotTypes.map(([name], i) => ({
    name, type: "bar", orientation: "h", marker: {color: colors.bars[i]},
    x: rows.map(r => r[i]), y: ["Top 10%", "Top 30%", "Top 50%", "All", "Bottom 50%", "Bottom 30%", "Bottom 10%"],
    text: rows.map(r => r[i].toFixed(1) + "%"), textposition: "inside", insidetextanchor: "middle",
    textfont: {color: colors.text}, hovertemplate: name + " · %{y}<br>%{x:.1f}%<extra></extra>"
  }));
  Plotly.newPlot(bars, data, {barmode: "stack", showlegend: false, uniformtext: {minsize: 11, mode: "hide"},
    paper_bgcolor: "transparent", plot_bgcolor: "transparent", font: {color: colors.ticks},
    xaxis: {visible: false, fixedrange: true, range: [0,100.15]},
    yaxis: {autorange: "reversed", fixedrange: true, ticksuffix: "\u2002"},
    margin: {l: 87, r: 0, b: 2, t: 12}}, {...config, scrollZoom: false}).then(() => {
    if (!reducedMotion.matches) {
      bars.querySelector(".barlayer")?.animate(
        [{clipPath: "inset(0 100% 0 0)"}, {clipPath: "inset(0 0 0 0)"}],
        {duration: 520, easing: "ease-out"});
    }
  });
}

function convergence() {
  const labels = training[0].filter(t => t.marker).map(t => t.name);
  choose("epoch", "Training epoch", ["All 10 epochs", ...labels.map((n,i) => `Epoch ${i+1} · ${n} steps`), "Epoch 10 · Zoom in on steps 2–6", "Original chains & spectra"]);
  const zoom = state.epoch === 11;
  describe("Training-time convergence of latent chains",
    "In both Latent-LM and Latent-LM + answer distillation, intermediate states <i>z</i><sub>2</sub>–<i>z</i><sub>5</sub> crowd around the exit <i>z</i><sub>6</sub>. This convergence is also visible in early SFT despite not being observed in the pretrained checkpoints.",
    4, "MATH · Llama 3.2-1B-Instruct · " + (zoom ? "Steps 2–6 only. " : "") + "Click a chain to highlight the same checkpoint in both plots.");
  if (state.epoch === 12) {
    paperImage(4, "Latent chains and spectra for Latent-LM with and without answer distillation.");
    modelLabel($("figcaption"), "MATH · Llama 3.2-1B-Instruct · Latent chains and their spectra.");
    return;
  }
  const epoch = Math.min(state.epoch,10)-1;
  const ticks = palette.split(", ").map((stop,i) => {
    const [color,pos] = stop.split(" ");
    return `<span class="${i===epoch ? "active" : ""}" style="--tick:${color};left:${pos}">${labels[i]}</span>`;
  });
  $("#legend").innerHTML = `Training step<div class="palette" style="--spectrum:linear-gradient(90deg, ${palette})">${ticks.join("")}</div>`;
  training.forEach((traces,j) => {
    const scene = structuredClone(originalScene);
    const shown = prepare(traces.filter(t => (epoch < 0 || t.meta.checkpoint_index === epoch) &&
      !(zoom && t.meta.segment_index === 0)));
    if (zoom) {
      const last = shown.find(t => t.marker);
      for (const key of ["x","y","z","text","customdata"]) last[key] = last[key].slice(1);
      last.marker.color = last.marker.color.slice(1);
    } else if (epoch >= 0) {
      // Compare individual checkpoints on the same axes as the full trajectory.
      for (const key of ["x","y","z"]) {
        const values = traces.flatMap(t => t[key]);
        const lo = Math.min(...values), hi = Math.max(...values);
        const pad = (hi-lo)/32;
        scene[key+"axis"].range = [lo-pad, hi+pad];
      }
    }
    panel(j ? "+ Answer distillation" : "Latent-LM", shown, "", scene);
  });
  linkChains();
}

function alignment() {
  choose("model", "Model", ["Llama 3.2-1B-Instruct", "Llama 3.1-8B-Instruct"]);
  choose("dataset", "Dataset", ["MATH", "NuminaMath-CoT"]);
  choose("example", "Example", Array.from({length: 10}, (_,i) => "Example " + (i+1) + " of 10"));
  const key = (state.model ? "8b_" : "1b_") + (state.dataset ? "numinamath" : "math");
  const fig = state.model ? 15 : state.example < 3 ? 5 : 14;
  describe("Principal direction alignment",
    "We apply PCA to the teacher and student chains jointly and visualize them. ℒ<sub>GD</sub> produces latent chains with richer orthogonal structure, as well as making the student principal direction more aligned with the teacher.",
    fig,
    "The formula gives the absolute cosine similarity between the teacher and student principal directions in the original space. Click either chain to highlight it across all three methods.");
  const markers = experiments[key][state.example][0].traces.filter(t => t.mode === "markers");
  legend(markers.map(t => [t.name + " chain", t.marker.color]));
  experiments[key][state.example].forEach(({traces,cos}, i) => {
    const value = cos.toFixed(2);
    const formula = `<math title="Absolute cosine similarity: ${cos.toFixed(4)}">
      <mi>cos</mi><mo>∠</mo><mo>(</mo>
      <msubsup><mi>v</mi><mi>t</mi><mo>→</mo></msubsup><mo>,</mo>
      <msubsup><mi>v</mi><mi>s</mi><mo>→</mo></msubsup><mo>)</mo><mo>=</mo>
      <mn style="font-weight:${i === 2 ? "bold" : "normal"}">${value}</mn>
    </math>`;
    panel(["Latent-LM", "+ Answer distillation", "+ ℒ<sub>GD</sub>"][i], prepare(traces), formula);
  });
  linkChains();
}

const rotationButton = $("#rotate");
const idleDelay = 3000, turnDuration = 60000;
let autoRotate = !reducedMotion.matches;
let inView = false, pointerInside = false;
let idleTimer, rotationFrame;

function stopRotation() {
  clearTimeout(idleTimer);
  cancelAnimationFrame(rotationFrame);
}

function scheduleRotation(delay = idleDelay) {
  stopRotation();
  if (!autoRotate || rotationButton.hidden || document.hidden || !inView || pointerInside) return;
  idleTimer = setTimeout(() => {
    // Plotly 2.9 can leave the layout one wheel event behind the visible camera.
    const views = [...plots.querySelectorAll(".panel .plot")].map(plot => {
      const camera = plot._fullLayout.scene._scene?.getCamera?.() ?? plot.layout.scene.camera;
      return {plot, camera};
    });
    const start = performance.now();
    let last = start;
    function tick(now) {
      rotationFrame = requestAnimationFrame(tick);
      if (now - last < 50) return;
      last = now;
      const angle = 2 * Math.PI * (now - start) / turnDuration;
      const cos = Math.cos(angle), sin = Math.sin(angle);
      for (const {plot, camera} of views) {
        const {eye, center = {x: 0, y: 0}} = camera;
        const x = eye.x - center.x, y = eye.y - center.y;
        const next = {x: center.x + x*cos - y*sin, y: center.y + x*sin + y*cos, z: eye.z};
        Plotly.relayout(plot, {"scene.camera": {...camera, eye: next}});
      }
    }
    rotationFrame = requestAnimationFrame(tick);
  }, delay);
}

function setRotation(enabled) {
  autoRotate = enabled;
  const label = enabled ? "Pause automatic rotation" : "Start automatic rotation";
  rotationButton.title = label;
  rotationButton.setAttribute("aria-label", label);
  rotationButton.firstElementChild.src = enabled ? "icons/pause.svg" : "icons/play.svg";
  scheduleRotation(0);
}

function disableRotation() {
  if (autoRotate) setRotation(false);
}

rotationButton.onclick = () => setRotation(!autoRotate);
reducedMotion.addEventListener("change", () => setRotation(!reducedMotion.matches));
setRotation(autoRotate);
new IntersectionObserver(([entry]) => {
  inView = entry.isIntersecting;
  scheduleRotation(0);
}).observe(plots);
document.addEventListener("visibilitychange", () => scheduleRotation(0));
plots.addEventListener("pointerenter", () => { pointerInside = true; stopRotation(); });
plots.addEventListener("pointerleave", () => { pointerInside = false; scheduleRotation(); });

function clearPlots() {
  stopRotation();
  hideStep();
  $("#reader").hidden = true;
  $("#browse").replaceChildren();
  $("#readout").replaceChildren();
  rotationButton.hidden = true;
  plots.querySelectorAll("div.plot").forEach(plot => Plotly.purge(plot));
  plots.replaceChildren();
}

function fallback() {
  clearPlots();
  paperImage(paperFigure, $("#finding").textContent);
  $("figcaption").textContent = "WebGL is unavailable. Showing the full figure from the paper.";
  if (state.fig === 2 && state.mode !== 3) {
    questionReader(state.source ? [] : prepare(groups[state.group][0].chains));
  }
}

function render() {
  clearPlots();
  plots.style.setProperty("--columns", state.fig === 3 ? 1 : state.fig === 5 ? 3 : 2);
  controls.replaceChildren();
  $("#reset").hidden = false;
  $("#hint").innerHTML = '<img src="icons/arrows-alt.svg" alt="">Drag to rotate · Scroll to zoom · Hover for details';
  if (!window.Plotly) {
    $("#finding").textContent = "Plotly could not load";
    $("#description").textContent = "Reload the page to try again.";
    return;
  }
  [principal, orthogonal, convergence, alignment][state.fig-2]();
  if (!plots.childElementCount) fallback();
  rotationButton.hidden = !plots.querySelector(".panel");
  scheduleFade();
  scheduleRotation(0);
}

// Recreate the scene once if the browser switches GPU contexts during startup.
let lastLoss = -Infinity;
plots.addEventListener("webglcontextlost", event => {
  event.stopImmediatePropagation();
  const now = performance.now();
  if (now - lastLoss > 4000) {
    lastLoss = now;
    render();
  } else {
    fallback();
  }
}, true);

document.querySelectorAll("[data-fig]").forEach(button => {
  button.onclick = () => {
    $(".tabs [aria-pressed=true]").setAttribute("aria-pressed","false");
    button.setAttribute("aria-pressed","true");
    state.fig = Number(button.dataset.fig);
    render();
    if (!reducedMotion.matches) {
      $(".viewer").animate([{opacity: .45, transform: "translateY(4px)"}, {opacity: 1, transform: "none"}],
        {duration: 200, easing: "ease-out"});
    }
  };
});
$("#reset").onclick = () => {
  disableRotation();
  render();
};
$("#expand").onclick = () => {
  const figure = $(".viewer figure"), reader = $("#reader");
  const before = figure.getBoundingClientRect();
  const readerTop = reader.getBoundingClientRect().top;
  for (const element of [figure, reader]) {
    element.getAnimations().filter(a => a.id === "resize-figure").forEach(a => a.cancel());
  }
  const wide = $(".viewer").classList.toggle("wide");
  const label = wide ? "Restore layout" : "Expand figure";
  $("#expand").title = label;
  $("#expand").setAttribute("aria-label",label);
  $("#expand").setAttribute("aria-pressed",wide);
  // Resize WebGL once, then animate the change in bounds on the compositor.
  plots.querySelectorAll("div.plot").forEach(plot => Plotly.relayout(plot, {autosize: true}));
  const after = figure.getBoundingClientRect();
  if (!reducedMotion.matches) {
    const timing = {id: "resize-figure", duration: 420, easing: "cubic-bezier(.25,.65,.25,1)"};
    const move = `translate(${before.left-after.left}px,${before.top-after.top}px)`;
    const scale = `scale(${before.width/after.width},${before.height/after.height})`;
    figure.animate([{transform: move + " " + scale}, {transform: "none"}], timing);
    if (!reader.hidden) {
      reader.animate([{transform: `translateY(${readerTop-reader.getBoundingClientRect().top}px)`}, {transform: "none"}], timing);
    }
    if (matchMedia("(min-width: 1061px)").matches) {
      $(".viewer aside").animate([{opacity: 0}, {opacity: 1}], {duration: 240, delay: 100, fill: "backwards"});
    }
  }
  scheduleRotation();
};
render();
