// Tests for jobs_to_allure.mjs — run with: node --test "scripts/quality/*.test.mjs"
import { test } from "node:test";
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { mkdtempSync, readdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";

const SCRIPT = fileURLToPath(new URL("./jobs_to_allure.mjs", import.meta.url));

test("each finished job becomes a result with the status of the job", (t) => {
  const dir = mkdtempSync(join(tmpdir(), "jobs-allure-"));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  const job = (name, conclusion, steps = []) => ({
    name,
    conclusion,
    steps,
    startedAt: "2027-01-01T10:00:10Z",
    completedAt: conclusion === "skipped" ? "2027-01-01T10:00:09Z" : "2027-01-01T10:01:10Z",
    url: `https://example.test/${name}`,
  });
  const jobs = [
    job("good", "success"),
    job("bad", "failure", [{ name: "Fuzz", conclusion: "failure" }]),
    job("off", "skipped"),
    job("cut", "cancelled"),
    job("going", ""),
  ];
  writeFileSync(join(dir, "run.json"), JSON.stringify({ workflowName: "Nightly", jobs }));
  const out = join(dir, "out");
  execFileSync(process.execPath, [SCRIPT, join(dir, "run.json"), out]);
  const all = readdirSync(out).map((f) => JSON.parse(readFileSync(join(out, f), "utf8")));
  const by = Object.fromEntries(all.map((r) => [r.name, r]));

  assert.deepEqual(
    Object.fromEntries(all.map((r) => [r.name, r.status])),
    { good: "passed", bad: "failed", off: "skipped", cut: "broken" },
  );
  assert.equal(by.bad.statusDetails.message, "failure: Fuzz");
  assert.equal(by.good.stop - by.good.start, 60_000);
  assert.ok(by.off.stop >= by.off.start);
  assert.equal(by.good.links[0].url, "https://example.test/good");
  assert.equal(by.good.labels[0].value, "workflow: Nightly");
});
