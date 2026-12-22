"use strict";

const NAMES = { full_prompt: "Full prompt", agent_search: "Agent search", keyword_rag: "Keyword RAG", vector_rag: "Vector RAG", hybrid_rag: "Hybrid RAG (small models)" };
const SHOWN = ["full_prompt", "vector_rag", "agent_search", "keyword_rag"];
const CACHE_SECONDS = { cache_write_5m: 300, cache_write_1h: 3600 };
const CONTEXT_LIMIT = 1_000_000;
const byId = (id) => document.getElementById(id);
const percent = (share) => `${Math.round(share * 100)}%`;
const cents = (dollars) => `${(dollars * 100).toFixed(dollars < 0.1 ? 1 : 0)}¢`;
const money = (dollars) => (dollars < 1 ? cents(dollars) : `$${dollars.toFixed(2)}`);
const compact = (tokens) => (tokens >= 999_500 ? `${+(tokens / 1e6).toPrecision(tokens < 1e7 ? 3 : 2)}M` : `${+(tokens / 1e3).toPrecision(tokens < 1e5 ? 2 : 3)}K`);
let data;

// Same model as costs.py: questions arrive at random, and the cheapest caching choice is used.
function fullPromptCost(tokens, perHour) {
  const { input, cache_read: read } = data.prices;
  const options = Object.entries(CACHE_SECONDS).map(([write, seconds]) => {
    const warm = 1 - Math.exp((-perHour * seconds) / 3600);
    return warm * read + (1 - warm) * data.prices[write];
  });
  return (tokens * Math.min(input, ...options) + data.fullPromptOutput * data.prices.output) / 1e6;
}

const cellsFor = (approach) => data.cells.filter((cell) => cell.approach === approach);

// Between measured sizes, cost is read off a straight line on the size chart's scale.
function searchCost(approach, tokens) {
  const points = cellsFor(approach);
  if (tokens <= points[0].size) return points[0].cost_usd;
  for (let index = 1; index < points.length; index += 1) {
    const [before, after] = [points[index - 1], points[index]];
    if (tokens <= after.size) {
      const share = Math.log(tokens / before.size) / Math.log(after.size / before.size);
      return before.cost_usd + share * (after.cost_usd - before.cost_usd);
    }
  }
  return points.at(-1).cost_usd;
}

function element(parent, name, attributes = {}, text = "") {
  const node = document.createElementNS("http://www.w3.org/2000/svg", name);
  for (const [key, value] of Object.entries(attributes)) node.setAttribute(key, value);
  node.textContent = text;
  parent.append(node);
  return node;
}

function tooltip(node, text) {
  const tip = byId("tip");
  const show = () => {
    const box = node.getBoundingClientRect();
    tip.textContent = text;
    tip.hidden = false;
    const left = box.x + box.width / 2 - tip.offsetWidth / 2;
    tip.style.left = `${Math.max(8, Math.min(innerWidth - tip.offsetWidth - 8, left))}px`;
    tip.style.top = `${box.y > tip.offsetHeight + 12 ? box.y - tip.offsetHeight - 6 : box.bottom + 6}px`;
  };
  const hide = () => { tip.hidden = true; };
  node.setAttribute("tabindex", "0");
  node.setAttribute("role", "img");
  node.setAttribute("aria-label", text.replaceAll("\n", ", "));
  for (const name of ["pointerenter", "focus", "click"]) node.addEventListener(name, show);
  for (const name of ["pointerleave", "blur"]) node.addEventListener(name, hide);
}

function canvas(id, height, label) {
  const holder = byId(id);
  holder.replaceChildren();
  const width = holder.clientWidth;
  return [element(holder, "svg", { viewBox: `0 0 ${width} ${height}`, height, role: "group", "aria-label": label }), width];
}

// The y-axis title, turned to read upward and centered beside the plot.
function axisTitle(svg, text, top, plotHeight) {
  element(svg, "text", { transform: `translate(12 ${top + plotHeight / 2}) rotate(-90)`, "text-anchor": "middle" }, text);
}

// One dot per approach at each size, side by side so the ranges don't overlap.
function dotChart(id, label, { axis, value, low, high, format, ticks, describe }) {
  const height = 270, top = 22, bottom = 48, left = 62;
  const [svg, width] = canvas(id, height, label);
  const sizes = [...new Set(data.cells.map((cell) => cell.size))];
  const [minimum, maximum] = [ticks[0], ticks.at(-1)];
  const y = (amount) => height - bottom - ((amount - minimum) / (maximum - minimum)) * (height - bottom - top);
  const band = (width - left) / sizes.length;
  const step = Math.min(18, band / 3.6);
  axisTitle(svg, axis, top, height - top - bottom);
  for (const tick of ticks) {
    element(svg, "line", { class: "grid", x1: left, x2: width, y1: y(tick), y2: y(tick) });
    element(svg, "text", { x: left - 8, y: y(tick) + 4, "text-anchor": "end" }, format(tick));
  }
  element(svg, "text", { x: left + (width - left) / 2, y: height - 4, "text-anchor": "middle" }, "Tokens of documents");
  sizes.forEach((size, column) => {
    const center = left + band * (column + 0.5);
    element(svg, "text", { x: center, y: height - bottom + 20, "text-anchor": "middle" }, compact(size));
    const present = SHOWN.filter((name) => cellsFor(name).some((cell) => cell.size === size));
    const amounts = present.map((name) => value(cellsFor(name).find((cell) => cell.size === size)));
    present.forEach((name, index) => {
      const cell = cellsFor(name).find((candidate) => candidate.size === size);
      const x = center + (index - (present.length - 1) / 2) * step;
      const color = `var(--${name})`;
      if (low) element(svg, "line", { x1: x, x2: x, y1: y(low(cell)), y2: y(high(cell)), style: `stroke:${color}`, "stroke-width": 2, "stroke-linecap": "round" });
      element(svg, "circle", { cx: x, cy: y(value(cell)), r: 5, style: `fill:${color};stroke:var(--page)`, "stroke-width": 2 });
      if (cell.questions > 100) {
        // The highest is labeled above and the lowest below. In between, only the ranges leave room for a label, and only on wider screens.
        const above = amounts[index] === Math.max(...amounts);
        const edge = above ? (high || value)(cell) : (low || value)(cell);
        if (above || (low && band > 50) || amounts[index] === Math.min(...amounts)) {
          // A label in between sits to the left, clear of the next approach's range.
          const between = !above && index < present.length - 1 && Boolean(low);
          element(svg, "text", { class: "strong", x: between ? x + 6 : x, y: y(edge) + (above ? -9 : 20), "text-anchor": between ? "end" : "middle" }, format(value(cell)));
        }
      }
      const hit = element(svg, "rect", { class: "hit", x: x - Math.max(step, 12) / 2, y: top, width: Math.max(step, 12), height: height - top - bottom });
      tooltip(hit, `${NAMES[name]} at ${compact(size)}\n${describe(cell)}`);
    });
  });
}

const rateNow = () => 10 ** Number(byId("rate").value);
const sizeNow = () => 10 ** Number(byId("size").value);

function breakEven(perHour) {
  let [low, high] = [1e3, CONTEXT_LIMIT];
  for (let round = 0; round < 40; round += 1) {
    const middle = Math.sqrt(low * high);
    if (fullPromptCost(middle, perHour) < searchCost("agent_search", middle)) low = middle; else high = middle;
  }
  return low;
}

function drawBoundary() {
  const height = 290, top = 18, bottom = 48, left = 62;
  const [svg, width] = canvas("boundary", height, "Which is cheaper, by document size and questions per hour");
  const x = (tokens) => left + ((Math.log10(tokens) - 4) / 2) * (width - left - 8);
  const y = (perHour) => height - bottom - ((Math.log10(perHour) + 1) / 3) * (height - top - bottom);
  axisTitle(svg, "Questions per hour", top, height - top - bottom);
  for (const tick of [0.1, 1, 10, 100]) {
    element(svg, "line", { class: "grid", x1: left, x2: width, y1: y(tick), y2: y(tick) });
    element(svg, "text", { x: left - 8, y: y(tick) + 4, "text-anchor": "end" }, String(tick));
  }
  for (const tick of [1e4, 3e4, 1e5, 3e5, 1e6]) element(svg, "text", { x: x(tick), y: height - bottom + 20, "text-anchor": tick === 1e6 ? "end" : "middle" }, compact(tick));
  element(svg, "text", { x: left + (width - left) / 2, y: height - 4, "text-anchor": "middle" }, "Tokens of documents");
  const path = [];
  for (let power = -1; power <= 2.001; power += 0.05) {
    const size = breakEven(10 ** power);
    if (size >= 1e4) path.push(`${x(size)},${y(10 ** power)}`);
  }
  element(svg, "polyline", { points: path.join(" "), fill: "none", style: "stroke:var(--ink)", "stroke-width": 2, "stroke-linejoin": "round" });
  element(svg, "text", { class: "strong", x: x(1.3e4), y: y(45) }, "Full prompt");
  element(svg, "text", { x: x(1.3e4), y: y(45) + 17 }, "is cheaper");
  element(svg, "text", { class: "strong", x: x(2.1e5), y: y(0.55) }, "Agent search");
  element(svg, "text", { x: x(2.1e5), y: y(0.55) + 17 }, "is cheaper");
  const here = Math.min(sizeNow(), CONTEXT_LIMIT);
  const dot = element(svg, "circle", { cx: x(here), cy: y(rateNow()), r: 7, style: "fill:var(--link);stroke:var(--page)", "stroke-width": 2 });
  tooltip(dot, `Your settings\n${compact(sizeNow())} tokens, ${rateText()} an hour`);
  dot.style.display = sizeNow() > CONTEXT_LIMIT ? "none" : "";
  byId("boundary-off").hidden = sizeNow() <= CONTEXT_LIMIT;
}

const rateText = () => { const rate = rateNow(); return rate < 1 ? rate.toFixed(1) : String(Math.round(rate * (rate < 10 ? 10 : 1)) / (rate < 10 ? 10 : 1)); };

function drawCalculator() {
  const [size, rate] = [sizeNow(), rateNow()];
  byId("size-out").textContent = `${compact(size)} tokens`;
  byId("rate-out").textContent = rateText();
  const costs = { agent_search: searchCost("agent_search", size), keyword_rag: searchCost("keyword_rag", size) };
  if (size <= CONTEXT_LIMIT) costs.full_prompt = fullPromptCost(size, rate);
  // Vector RAG was only tested from 5M up, so it isn't guessed at below that.
  const strong = size >= cellsFor("vector_rag")[0].size * 0.99;
  if (strong) costs.vector_rag = searchCost("vector_rag", size);
  const ranked = Object.keys(costs).sort((one, other) => costs[one] - costs[other]);
  const limit = breakEven(rate);
  let verdict;
  if (ranked[0] === "full_prompt") verdict = `Skip search. A full prompt is cheapest up to about ${compact(Number(limit.toPrecision(2)))} tokens at this pace.`;
  else if (ranked[0] === "agent_search") verdict = strong ? "Agent search is cheapest here, but only just. Vector RAG was about twice as fast at 5M." : "Agent search is cheapest here.";
  else verdict = strong ? "Keyword RAG is cheapest here, but only just. Vector RAG got far more answers right." : "Keyword RAG is cheapest here.";
  byId("verdict").textContent = verdict;
  const widest = Math.max(...Object.values(costs));
  byId("bars").replaceChildren(...ranked.map((name) => {
    const row = document.createElement("div");
    row.className = "bar";
    const words = document.createElement("p");
    const [label, amount] = [document.createElement("span"), document.createElement("strong")];
    label.textContent = NAMES[name];
    amount.textContent = `${money(costs[name])} per question`;
    words.append(label, amount);
    const bar = document.createElement("b");
    bar.style.cssText = `width:${(costs[name] / widest) * 100}%;background:var(--${name})`;
    row.append(words, bar);
    return row;
  }));
  drawBoundary();
  drawCost();
}

function drawCost() {
  const costOf = (cell) => (cell.approach === "full_prompt" ? fullPromptCost(cell.size, rateNow()) : cell.cost_usd);
  const highest = Math.max(...data.cells.map(costOf));
  const unit = [0.02, 0.05, 0.1, 0.25, 0.5].find((candidate) => candidate * 4 >= highest);
  dotChart("cost", "Cost per question by size", {
    axis: "Cost per question",
    value: costOf, format: (dollars) => (dollars ? money(dollars).replace(".0¢", "¢") : "0¢"), ticks: [0, 1, 2, 3, 4].map((count) => count * unit),
    describe: (cell) => `${money(costOf(cell))} per question${cell.approach === "full_prompt" ? ` at ${rateText()} an hour` : ""}`,
  });
}

function drawStatic() {
  dotChart("accuracy", "Share correct by size", {
    axis: "Questions answered right",
    value: (cell) => cell.accuracy, low: (cell) => cell.accuracy_low, high: (cell) => cell.accuracy_high,
    format: percent, ticks: [0.7, 0.8, 0.9, 1],
    describe: (cell) => `${cell.correct} of ${cell.questions} right\n95% range: ${percent(cell.accuracy_low)} to ${percent(cell.accuracy_high)}`,
  });
  dotChart("seconds", "Median seconds by size", {
    axis: "Median time to answer",
    value: (cell) => cell.median_seconds, format: (seconds) => `${Math.round(seconds)}s`, ticks: [0, 5, 10, 15, 20],
    describe: (cell) => `${cell.median_seconds.toFixed(1)} seconds (median)`,
  });
}

function drawTable() {
  const table = byId("table");
  const addRow = (kind, values) => {
    const row = table.insertRow();
    for (const value of values) { const box = document.createElement(kind); box.textContent = value; row.append(box); }
  };
  addRow("th", ["Size", "Approach", "Right", "After regrade", "Cost*", "Time"]);
  for (const cell of data.cells) {
    addRow("td", [compact(cell.size), NAMES[cell.approach], `${cell.correct} of ${cell.questions}`,
      cell.questions > 100 ? String(cell.correct_second_grader) : "n/a", money(cell.cost_usd), `${cell.median_seconds.toFixed(1)}s`]);
  }
  const note = document.createElement("p");
  note.className = "note";
  note.textContent = "*Average per question as billed during the test. Full-prompt costs are higher here than in the calculator because the 50 questions were split across six collections, and each had to be loaded into the cache.";
  table.parentElement.after(note);
}

async function start() {
  data = await (await fetch("data.json", { cache: "no-cache" })).json();
  const full = cellsFor("full_prompt");
  data.fullPromptOutput = full.reduce((total, cell) => total + cell.mean_output_tokens, 0) / full.length;
  for (const holder of document.querySelectorAll("[data-legend]")) {
    for (const name of SHOWN) {
      const key = document.createElement("span");
      key.className = "key";
      const swatch = document.createElement("i");
      swatch.style.background = `var(--${name})`;
      key.append(swatch, NAMES[name]);
      holder.append(key);
    }
  }
  drawStatic();
  drawTable();
  drawCalculator();
  for (const id of ["size", "rate"]) byId(id).addEventListener("input", drawCalculator);
  let width = innerWidth;
  addEventListener("resize", () => { if (innerWidth !== width) { width = innerWidth; drawStatic(); drawCalculator(); } });
}

start();
