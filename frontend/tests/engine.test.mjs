// Tests for the in-browser engine's logic: node --test frontend/tests/
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { dirname, join } from "node:path";

import {
  buildLabels, plainName, probabilityBand, toPatterns, suggestionsFor, makeCrisisCheck, MAX_SUGGESTIONS,
} from "../engine.js";

const root = join(dirname(fileURLToPath(import.meta.url)), "..", "..");
const shared = name => JSON.parse(readFileSync(join(root, "shared", name), "utf8"));
const labelsJson = shared("labels.json");
const library = shared("suggestions.json");
const crisisCases = shared("test_cases/crisis_cases.json");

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

test("probability bands match the backend boundaries", () => {
  const cases = [[0.95, "Very strong"], [0.9, "Very strong"], [0.85, "Strong"], [0.8, "Strong"],
                 [0.7, "Moderate"], [0.6, "Moderate"], [0.59, "Weak"], [0, "Weak"]];
  for (const [score, band] of cases) assert.equal(probabilityBand(score), band, String(score));
});

test("toPatterns keeps scores at least 70% of the top, sorted and rounded", () => {
  const labels = buildLabels(labelsJson);
  const scores = labels.map(() => 0.01);
  scores[8] = 0.95; scores[4] = 0.7; scores[0] = 0.5; scores[2] = 0.812345;
  const patterns = toPatterns(labels, scores);
  assert.deepEqual(patterns.map(p => plainName(p.name)), ["Avoidance coping", "Anger defense", "Overwhelm"]);
  assert.deepEqual(patterns[0], {
    name: "🏃‍♂️ Avoidance coping", description: "delaying or distracting oneself from stressful tasks",
    score: 0.95, band: "Very strong",
  });
  assert.equal(patterns[1].score, 0.8123);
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
