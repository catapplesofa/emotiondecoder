// Tests for the in-browser engine's logic: node --test frontend/tests/
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { dirname, join } from "node:path";

import {
  buildLabels, plainName, toPatterns, correctedScores, suggestionsFor, makeCrisisCheck, MAX_SUGGESTIONS, TOP_K,
} from "../engine.js";

const root = join(dirname(fileURLToPath(import.meta.url)), "..", "..");
const shared = name => JSON.parse(readFileSync(join(root, "shared", name), "utf8"));
const labelsJson = shared("labels.json");
const library = shared("suggestions.json");
const crisisCases = shared("test_cases/crisis_cases.json");
const rankingCases = shared("test_cases/ranking_cases.json");
const baselines = shared("label_baselines.json");

test("builds the same label strings as backend/model.py", () => {
  const labels = buildLabels(labelsJson);
  assert.equal(labels.length, 20);
  assert.equal(labels[0], "😨 Fear response: feeling anxious or defensive due to perceived threat or insecurity");
  assert.equal(labels[8], "🏃‍♂️ Avoidance coping: delaying or distracting oneself from stressful tasks");
});

test("every label has a suggestion", () => {
  for (const l of labelsJson.labels) assert.ok(library.labels[l.name], l.name);
});

test("plainName strips emoji", () => {
  assert.equal(plainName("⚫⚪ Black-and-white thinking"), "Black-and-white thinking");
  assert.equal(plainName("🏃‍♂️ Avoidance coping"), "Avoidance coping");
});

test("toPatterns returns the top three, ranked, without scores", () => {
  const labels = buildLabels(labelsJson);
  const scores = labels.map(() => 0.01);
  scores[8] = 0.95; scores[4] = 0.7; scores[0] = 0.5;
  const patterns = toPatterns(labels, scores);
  assert.equal(patterns.length, TOP_K);
  assert.deepEqual(patterns[0], {
    name: "🏃‍♂️ Avoidance coping", description: "delaying or distracting oneself from stressful tasks", rank: 1,
  });
  assert.deepEqual(patterns.map(p => plainName(p.name)), ["Avoidance coping", "Overwhelm", "Fear response"]);
});

test("correction worked example: the usually-low label wins", () => {
  const labels = ["😨 Fear response: a", "😳 Shame reaction: b"];
  const base = { space: "logit", baselines: { "Fear response": Math.log(4), "Shame reaction": -Math.log(4) } };
  const adjusted = correctedScores(labels, [0.85, 0.6], base);
  assert.ok(Math.abs(adjusted[labels[0]] - (Math.log(0.85 / 0.15) - Math.log(4))) < 1e-12);
  assert.ok(adjusted[labels[1]] > adjusted[labels[0]]);
  assert.deepEqual(correctedScores(labels, [0.85, 0.6], null), { [labels[0]]: 0.85, [labels[1]]: 0.6 });
});

test("ranking matches the shared cases (same as the backend)", () => {
  const labels = buildLabels(labelsJson);
  for (const model of ["none", "facebook/bart-large-mnli", "MoritzLaurer/deberta-v3-xsmall-zeroshot-v1.1-all-33"]) {
    const base = model === "none" ? null : baselines.models[model];
    for (const c of rankingCases.cases) {
      assert.deepEqual(toPatterns(labels, c.scores, base).map(p => p.name), c.expected_top3[model], model);
    }
  }
});

test("baselines cover every label for the in-browser model", () => {
  const base = baselines.models["MoritzLaurer/deberta-v3-xsmall-zeroshot-v1.1-all-33"];
  assert.equal(base.space, "logit");
  assert.deepEqual(Object.keys(base.baselines).sort(), labelsJson.labels.map(l => l.name).sort());
});

test("suggestionsFor returns the top patterns' entries, up to the limit", () => {
  const patterns = [{ name: "Not real" }, { name: "😨 Fear response" }, { name: "💣 Catastrophizing" }, { name: "🔄 Rumination" }];
  const out = suggestionsFor(patterns, library);
  assert.equal(out.length, MAX_SUGGESTIONS);
  assert.deepEqual(out.map(s => s.pattern), ["Fear response", "Catastrophizing"]);
  assert.equal(out[0].practice.title, library.labels["Fear response"].practice.title);
});

test("crisis check flags the shared cases (same as the backend)", () => {
  const mentionsCrisis = makeCrisisCheck(shared("crisis_patterns.json"));
  for (const text of crisisCases.should_flag) assert.ok(mentionsCrisis(text), text);
  for (const text of crisisCases.should_not_flag) assert.ok(!mentionsCrisis(text), text);
});
