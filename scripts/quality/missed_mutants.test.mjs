// Tests for missed_mutants.mjs — run with: node --test "scripts/quality/*.test.mjs"
import { test } from "node:test";
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";

const SCRIPT = fileURLToPath(new URL("./missed_mutants.mjs", import.meta.url));

test("only missed mutants are listed, each matched by its own filter alone", (t) => {
  const dir = mkdtempSync(join(tmpdir(), "missed-mutants-"));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  const name = "src/a.rs:1:2: replace + with * in <impl A for B>::c -> Vec<[u8; 2]>";
  const outcome = (name, summary) => ({ scenario: { Mutant: { name } }, summary });
  const outcomes = [
    { scenario: "Baseline", summary: "Success" },
    outcome(name, "MissedMutant"),
    outcome("src/a.rs:9:9: delete ! in d", "CaughtMutant"),
  ];
  const file = join(dir, "outcomes.json");
  writeFileSync(file, JSON.stringify({ outcomes }));
  const lines = execFileSync(process.execPath, [SCRIPT, file], { encoding: "utf8" }).trim().split("\n");
  assert.equal(lines.length, 1);
  assert.match(name, new RegExp(lines[0]));
  assert.doesNotMatch(`${name}x`, new RegExp(lines[0]));
});
