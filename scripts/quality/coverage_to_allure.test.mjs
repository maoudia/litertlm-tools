// Tests for coverage_to_allure.mjs — run with: node --test "scripts/quality/*.test.mjs"
import { test } from "node:test";
import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { mkdtempSync, readdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";

const SCRIPT = fileURLToPath(new URL("./coverage_to_allure.mjs", import.meta.url));

function convert(t, lcov) {
  const dir = mkdtempSync(join(tmpdir(), "coverage-allure-"));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  writeFileSync(join(dir, "lcov.info"), lcov);
  const out = join(dir, "out");
  const args = [SCRIPT, join(dir, "lcov.info"), "/repo", out, "https://example.test/c/"];
  const run = spawnSync(process.execPath, args, { encoding: "utf8" });
  const results = run.status
    ? []
    : readdirSync(out).map((f) => JSON.parse(readFileSync(join(out, f), "utf8")));
  return { run, results: Object.fromEntries(results.map((r) => [r.name, r])) };
}

test("a covered file passes, one with uncovered lines fails and names them", (t) => {
  const { results } = convert(
    t,
    "SF:/repo/src/a.rs\nDA:1,3\nDA:2,1\nend_of_record\nSF:/repo/src/b.rs\nDA:4,0\nDA:5,2\nDA:9,0\nend_of_record\n",
  );
  assert.deepEqual(Object.keys(results).sort(), ["src/a.rs", "src/b.rs"]);
  assert.equal(results["src/a.rs"].status, "passed");
  assert.equal(results["src/a.rs"].links[0].url, "https://example.test/c/");
  const b = results["src/b.rs"];
  assert.equal(b.status, "failed");
  assert.equal(b.statusDetails.message, "1 of 3 lines covered");
  assert.match(b.statusDetails.trace, /4, 9$/);
});

test("an empty report is an error, not a clean sheet", (t) => {
  assert.equal(convert(t, "").run.status, 1);
});
