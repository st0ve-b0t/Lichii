import { patchProblem, quickly } from "./actions.js";
import { append, clean, h, icon } from "./dom.js";
import { dayTime, plural } from "./format.js";
import { button, tile, time } from "./parts.js";
import { gameName, playerWords } from "./words.js";

const MAX_ANSWER = 280;
const MAX_NOTE = 2000;

// Text that isn't saved yet, for each problem, so drawing the page again doesn't lose it.
const answers = new Map();
const notes = new Map();
let channel = "nightly";

const fill = (node, ...children) => { node.replaceChildren(); append(node, children); };
const length = (text) => [...text.trim()].length;

/** Forgets the text that was sent, unless the person typed on while it was being saved. */
const forget = (drafts, id) => {
  const sent = drafts.get(id);
  return () => { if (drafts.get(id) === sent) drafts.delete(id); };
};

/** The buttons under a field. A failed save keeps the text and says why. */
function saveActions(label, kind, save, cancel) {
  const failure = h("p", { class: "failure", role: "alert", hidden: true });
  const go = button(label, { kind, on: { click: async () => {
    go.disabled = true;
    failure.hidden = true;
    try {
      await save();
    } catch (error) {
      failure.textContent = error.message;
      failure.hidden = false;
      go.disabled = false;
    }
  } } });
  return { go, nodes: [failure, h("div", { class: "actions" }, go, button("Cancel", { kind: kind.replace("primary", ""), on: { click: cancel } }))] };
}

function preview(problem, newest, text) {
  const card = h("div", { class: "player-card" });
  const draw = () => {
    const words = playerWords({ ...problem.players, answer: text() }, channel);
    fill(card,
      h("div", { class: "player-game" }, tile(problem.game, 40), h("div", { class: "two" }, h("span", { class: "display untrusted" }, gameName(problem.game)),
        newest && h("span", { class: "small soft" }, `You sent this on ${dayTime(newest.upload_started_at)}`))),
      h("div", { class: `player-status ${words.tone}` }, icon(words.icon, 20, words.tone), h("div", { class: "two" }, h("span", { class: "strong" }, words.title), words.detail && h("span", { class: "small soft" }, `${words.detail}.`))),
      text() && h("div", { class: "two" }, h("span", { class: "small quiet" }, "Answer from Lichii"), h("p", { class: "untrusted lines" }, clean(text()))));
  };
  const tabs = [["nightly", "Nightly"], ["stable", "Stable"]].map(([key, label]) => h("button", { type: "button", "aria-pressed": String(key === channel), on: { click: () => {
    channel = key;
    for (const tab of tabs) tab.setAttribute("aria-pressed", String(tab.textContent === label));
    draw();
  } } }, label));
  draw();
  return { draw, node: h("div", { class: "preview" }, h("div", { class: "preview-head" }, h("h3", {}, "What the player sees"), h("div", { class: "segments compact", role: "group", "aria-label": "The player's update channel" }, tabs)), card) };
}

/** What players can read about this problem in Lichii. It is blue and has the player's view beside it, so nobody takes it for the note. */
export function answerCard(ctx, problem, newest) {
  const published = clean(problem.players.answer);
  const section = h("section", { class: "card answer", "aria-label": "Answer for players" });
  const head = (...right) => h("div", { class: "card-head" }, icon("users", 20, "info"), h("h2", {}, "Answer for players"), h("span", { class: "chip public" }, "Players can read this"), h("span", { class: "grow" }), right);
  const edit = (text, focus) => {
    answers.set(problem.id, text);
    const field = h("textarea", { "aria-describedby": "answer-hint", rows: 5 });
    field.value = text;
    const view = preview(problem, newest, () => field.value.trim());
    const counter = h("span", { class: "quiet" });
    const { go, nodes } = saveActions(`Publish to ${plural(problem.reports, "report")}`, "primary", async () => {
      await patchProblem(ctx, problem, { answer: field.value }, "Published. Lichii shows it the next time it asks", forget(answers, problem.id));
    }, () => { answers.delete(problem.id); show(true); });
    const typed = () => {
      answers.set(problem.id, field.value);
      const n = length(field.value);
      counter.textContent = `${n} of ${MAX_ANSWER}`;
      counter.classList.toggle("tone-warning", n > MAX_ANSWER);
      go.disabled = !n || n > MAX_ANSWER || field.value.trim() === published;
      view.draw();
    };
    field.addEventListener("input", typed);
    typed();
    fill(section, head(h("span", { class: "quiet" }, published ? "Not changed yet" : "Not published yet")),
      h("div", { class: "answer-columns" }, h("div", {}, h("label", {}, h("span", { class: "strong soft" }, "What can they do, or what should they know?"), field),
        h("div", { class: "hint" }, h("span", { class: "quiet", id: "answer-hint" }, "Short and plain. No links or names."), h("span", { class: "grow" }), counter), nodes), view.node));
    if (focus) field.focus();
  };
  const show = (focus) => {
    const change = button(published ? "Change" : "Write an answer", { kind: "small-button", "data-key": "answer", on: { click: () => edit(published, true) } });
    fill(section, head(published && icon("check-circle", 20, "success")),
      h("p", { class: published ? "untrusted lines" : "soft" }, published || "None yet. Players only read the status."),
      published && h("p", { class: "quiet" }, `On ${plural(problem.reports, "report")}, published `, time(problem.answer_at)),
      h("div", { class: "actions" }, change, published && button("Take back", { kind: "small-button ghost", on: { click: quickly(() => patchProblem(ctx, problem, { answer: "" }, "Taken back. Players only read the status now")) } })));
    if (focus) change.focus();
  };
  if (answers.has(problem.id)) edit(answers.get(problem.id));
  else show();
  return section;
}

/** For maintainers only. The server has no way to give it to Lichii. */
export function noteCard(ctx, problem) {
  const section = h("section", { class: "card private", "aria-label": "Private note" });
  const saved = clean(problem.note);
  const head = (right) => h("div", { class: "card-head" }, icon("lock-simple", 19, "soft"), h("h2", {}, "Private note"), h("span", { class: "grow" }), right);
  const edit = (text, focus) => {
    notes.set(problem.id, text);
    const field = h("textarea", { "aria-label": "Private note", maxlength: MAX_NOTE, rows: 5, on: { input: () => notes.set(problem.id, field.value) } });
    field.value = text;
    const { nodes } = saveActions("Save note", "small-button", async () => {
      await patchProblem(ctx, problem, { note: field.value }, "Saved the note", forget(notes, problem.id));
    }, () => { notes.delete(problem.id); show(true); });
    fill(section, head(), h("p", { class: "strong small tone-warning" }, "Players never see this."), field, nodes);
    if (focus) field.focus();
  };
  const show = (focus) => {
    const change = button(saved ? "Edit note" : "Add a note", { kind: "small-button", "data-key": "note", on: { click: () => edit(saved, true) } });
    fill(section, head(h("span", { class: "chip" }, "Only maintainers")), h("p", { class: saved ? "body untrusted lines" : "soft" }, saved || "Nobody has added a note yet."),
      h("div", { class: "private-foot" }, h("span", { class: "quiet grow" }, "Stays on this dashboard. Lichii never gets it."), change));
    if (focus) change.focus();
  };
  if (notes.has(problem.id)) edit(notes.get(problem.id));
  else show();
  return section;
}
