// Turns API values into the words on the page. A sentence here must never say more than the data shows.
import { clean } from "./dom.js";
import { count, day, plural } from "./format.js";

/** Stored as the build with the fix when that nightly isn't out yet, so its tag isn't known. */
export const NEXT_NIGHTLY = "next-nightly";
export const VENDORS = ["NVIDIA", "AMD", "Intel", "Apple", "Qualcomm", "Arm", "Other"];

export function buildName(build) {
  const test = build?.channel === "dev" && /^build-(\d+)$/.exec(build.tag);
  if (test) return `Test build ${test[1]}`;
  const name = clean(build?.name);
  const nightly = /^Nightly · (\d{1,2} [A-Z][a-z]{2}) /.exec(name);
  if (nightly) return `Nightly ${nightly[1]}`;
  const stable = /^Lichii ([\d.]+)/.exec(name);
  return stable ? stable[1] : clean(build?.tag) || "Unknown build";
}

export const buildDetail = (build) => [clean(build?.name), clean(build?.tag)].filter(Boolean).join(", ");

/** For the middle of a sentence. */
export const inText = (name) => name.replace(/^(Nightly|Test build) /, (start) => start.toLowerCase());

export const findBuild = (builds, build) => builds.find((b) => b.tag === (build?.tag ?? build)) ?? (typeof build === "string" ? { tag: build } : build);

export function buildRange({ count: n, first, last }) {
  if (!first) return "Unknown build";
  const from = buildName(first);
  const to = buildName(last);
  if (n === 1) return from;
  if (n === 2) return `${from}, ${from.startsWith("Nightly ") ? to.replace(/^Nightly /, "") : inText(to)}`;
  return `${from} to ${inText(to)}`;
}

/** "All NVIDIA" from two reports would mean nothing, so it needs three, like the server's own reason. */
export function onlyVendor(problem) {
  const [first] = problem.gpu_vendors;
  return problem.gpu_vendors.length === 1 && first.reports === problem.reports && problem.reports >= 3 ? first.name : "";
}

export function buildNote(problem) {
  const vendor = onlyVendor(problem);
  return [problem.builds.count && plural(problem.builds.count, "build"), vendor && `${vendor} only`].filter(Boolean).join(", ");
}

export const HAPPENED_KIND = { crashed: "crash", froze: "freeze", stuck_at_loading: "stuck", failed_to_start: "launch", player_report: "player" };

/** What an automatic report is about. A Ctrl+F12 report is always "player". */
export const reportKind = (report) => ({ manual: "player", launch_failed: "launch" })[report.kind] ?? "crash";

export function issueName(url) {
  const found = /^https:\/\/github\.com\/[^/]+\/([^/]+)\/(?:issues|pull)\/(\d+)$/.exec(url ?? "");
  return found ? `${found[1]}#${found[2]}` : "";
}

export const fixedIn = (problem, builds) =>
  problem.fixed_in === NEXT_NIGHTLY ? "next nightly" : inText(buildName(findBuild(builds, problem.fixed_in)));

export const STATUS = { new: ["New", "accent-light"], investigating: ["In progress", "purple"], fixed: ["Fixed", "success"], ignored: ["Ignored", "secondary"] };

/** What Lichii tells a player, for a preview. Its own words are in src/lichii/report_status.cpp. */
export function playerWords({ status, answer, nightly, stable, reopened_in: back }, channel) {
  const name = (build) => (build.tag.startsWith("build-") ? `build ${build.tag.slice(6)}` : build.date ? `nightly ${new Date(build.date).toUTCString().slice(5, 11).replace(/^0/, "")}` : build.tag.replace("-", " "));
  const words = (title, detail, icon, tone) => ({ title, detail, icon, tone });
  const onNightly = channel === "nightly";
  if (status === "in_progress") return words("In progress", "Someone is working on it", "wrench", "purple");
  if (status === "should_be_fixed") {
    const build = onNightly ? nightly : stable;
    return build ? words(`Should be fixed in ${name(build)}`, `You have an older ${onNightly ? "nightly" : "build"}`, "arrow-circle-up", "success")
      : words(`Should be fixed in the next ${onNightly ? "nightly" : "release"}`, "Not out yet", "clock", "success");
  }
  if (status === "not_fixed") return words("Not fixed yet", `It came back in ${back && back.tag.startsWith("nightly-") === onNightly ? name(back) : "a newer version"}`, "warning-circle", "warning");
  if (status === "closed") return answer ? words("Answered", "", "chat-circle", "info") : words("Closed", "We looked at it and don’t plan a change", "minus", "soft");
  return words("Received", "Nobody has looked at it yet", "paper-plane-tilt", "soft");
}

const PLAYERS_READ = { new: "Received", investigating: "In progress", fixed: "Should be fixed in…", ignored: "Closed. With an answer: Answered" };
export const playersRead = (status) => `Players read: ${PLAYERS_READ[status]}`;

/** The label and colour in the Status column. */
export function statusOf(problem, builds, short) {
  if (problem.status === "fixed" && problem.fixed_in) {
    const build = fixedIn(problem, builds);
    return [short ? `Fixed, ${build.replace(/^nightly /, "")}` : `Fixed in ${build}`, "success"];
  }
  if (problem.status === "new" && problem.reopened_in) return [`Back in ${inText(buildName(findBuild(builds, problem.reopened_in)))}`, "warning"];
  if (problem.status === "new" && problem.issue) return [`${short ? "" : "Issue "}${issueName(problem.issue)}`, "info"];
  return STATUS[problem.status] ?? [clean(problem.status), "secondary"];
}

export const quote = (text) => `“${clean(text).replace(/\s+/g, " ").trim()}”`;

export const gameName = (game) => clean(game?.title) || clean(game?.program_id) || "No game running";

/** For the game filter. A game can have an ID per region or console, so games with the same name also show their ID. */
export function gameOptions(games) {
  const known = games.filter((g) => g.program_id);
  const names = known.map(gameName);
  return [["", "All games"], ...known.map((g, i) =>
    [g.program_id, names.indexOf(names[i]) === names.lastIndexOf(names[i]) ? names[i] : `${names[i]} (${clean(g.program_id)})`])];
}

export const gpuName = (name) => clean(name).replace(/\((R|TM)\)/g, "").replace(/^(NVIDIA|AMD) (?=\S)/, "").replace(/ (Laptop) GPU$| Graphics$/, " $1").trim();

export const barLabel = (days) => `Last ${days.length} days: ${count(days.reduce((a, b) => a + b, 0))} reports, ${count(days.at(-1))} today`;

export function sinceDay(value) {
  const d = new Date(value);
  const clock = d.toLocaleTimeString("en-GB", { hour: "2-digit", minute: "2-digit" });
  const midnight = new Date();
  midnight.setHours(0, 0, 0, 0);
  if (d >= midnight) return clock;
  return d >= midnight - 864e5 ? `yesterday, ${clock}` : `${day(d)}, ${clock}`;
}
