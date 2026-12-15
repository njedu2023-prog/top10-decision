// Run with: node --test tests/decision_dashboard.test.cjs
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const test = require("node:test");
const vm = require("node:vm");

const html = fs.readFileSync(path.join(__dirname, "../decision.html"), "utf8");
const script = html.match(/<script>([\s\S]*?)<\/script>/)[1];
const report = date => ({ report_date: date, report_file: `decision_report_${date}.md` });
const latest = report("20261216");
const prior = report("20261215");
const complete = {
  ...latest, signal_date: "20261215", exec_date: "20261216", exit_date: "20261217",
  status_code: "NO_TRADE_MODEL_NOT_PROMOTED", status_label: "不交易", candidates: [],
  model: {
    ready: true, promoted: false, prediction_matches_report: true, artifact_versions_match: true,
    artifact_fingerprints_match: true, trade_selector_artifacts_match: true
  },
  stage_watch_count: 1, stage_watch_eligible_count: 1,
  stage_watchlist: [{
    ts_code: "600719.SH", trade_rank: 1, promotion_rank: 1, observation_max_price: 7.09,
    predicted_continuation_limit_up_probability: 0, predicted_big_loss_probability: 0.43
  }]
};
const pending = { ...complete, status_code: "PENDING_AUCTION_MODEL", shadow_count: 2 };
const historical = { ...complete, ...prior, signal_date: "20261214", exec_date: "20261215", exit_date: "20261216" };

async function dashboard(pages, raw, history = historical) {
  const els = {};
  const cache = new Map();
  const classes = new Set();
  const ctx = vm.createContext({
    AbortSignal, URL, location: new URL("https://test.invalid/decision.html"),
    window: { addEventListener() {} },
    document: {
      getElementById(id) { return els[id] ??= { addEventListener() {} }; },
      querySelector() { return { classList: { add: key => classes.add(key), remove: key => classes.delete(key) } }; }
    },
    localStorage: { getItem: k => cache.get(k), setItem: (k, v) => cache.set(k, v) },
    async fetch(url) {
      const { pathname, hostname } = new URL(url);
      const value = pathname.endsWith("report_index.json") ? { reports: [latest, prior] }
        : pathname.endsWith("action_plan_20261215.json") ? history
        : hostname === "test.invalid" ? pages : raw;
      return { ok: Boolean(value), json: () => value, text: () => "- signal_date: **20260101**" };
    }
  });
  await vm.runInContext(script, ctx);
  return { els, cache, classes, ctx };
}

test("HTTP 200 pending snapshot falls through to the complete dated alternative", async () => {
  const { els, cache, ctx } = await dashboard(pending, complete);
  assert.equal(els.statusTitle.textContent, "不交易");
  assert.match(els.stageContent.innerHTML, /600719.SH/);
  assert.doesNotMatch(els.reportContent.innerHTML, /20260101/);
  assert.equal(cache.size, 1);
  await vm.runInContext("loadReport(1)", ctx);
  assert.equal(els.signalDate.textContent, "2026-12-14");
  assert.equal(JSON.parse([...cache.values()][0]).plan.signal_date, "20261215");
});

test("pending, wrong-date and partial plans never become current or enter the cache", async () => {
  for (const plan of [pending, historical, { ...complete, stage_watch_count: 2 },
    { ...complete, stage_watchlist: [{ ...complete.stage_watchlist[0], promotion_rank: null }] },
    { ...complete, model: { ...complete.model, prediction_matches_report: false } }]) {
    const { els, cache } = await dashboard(plan, plan);
    assert.match(els.statusTitle.textContent, /历史报告.*仅供复盘/);
    assert.equal(els.signalDate.textContent, "2026-12-14");
    assert.equal(cache.size, 0);
  }
});

test("zero eligible stocks is valid; missing results and risk stops never expose picks", async () => {
  const empty = { ...complete, stage_watch_count: 0, stage_watch_eligible_count: 0, stage_watchlist: [] };
  assert.equal((await dashboard(empty, null)).els.statusTitle.textContent, "不交易");
  const missing = await dashboard(pending, null, null);
  assert.match(missing.els.statusTitle.textContent, /暂不可用/);
  assert.equal(missing.classes.has("has-report"), false);
  const stop = await dashboard({ ...pending, status_code: "NO_TRADE_GUARDRAIL" }, complete);
  assert.match(stop.els.statusTitle.textContent, /停手/);
  assert.equal(stop.classes.has("has-report"), false);
});
