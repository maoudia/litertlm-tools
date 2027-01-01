#!/usr/bin/env node
// jobs_to_allure.mjs — convert the jobs of a workflow run to Allure results.
//
// Usage: gh run view <id> --json workflowName,jobs > run.json
//        node scripts/quality/jobs_to_allure.mjs <run.json> <out-dir>
//
// For what has no report of its own (lint, security scans, fuzzing) and to
// show the shards that did not finish. success => passed, failure => failed,
// skipped => skipped, anything else (cancelled, timed out) => broken. A job
// still running is left out.
import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { createHash, randomUUID } from "node:crypto";
import { join } from "node:path";

const [input, outDir] = process.argv.slice(2);
if (!outDir) {
  console.error("usage: node jobs_to_allure.mjs <run.json> <out-dir>");
  process.exit(1);
}

const STATUS = { success: "passed", failure: "failed", skipped: "skipped" };
const { workflowName, jobs } = JSON.parse(readFileSync(input, "utf8"));
const done = jobs.filter((j) => j.conclusion);

mkdirSync(outDir, { recursive: true });
for (const job of done) {
  const fullName = `job.${workflowName}.${job.name}`;
  const uuid = randomUUID();
  const status = STATUS[job.conclusion] ?? "broken";
  const start = Date.parse(job.startedAt);
  const failed = (job.steps ?? []).filter((s) => s.conclusion === "failure").map((s) => s.name);
  const result = {
    uuid,
    historyId: createHash("sha256").update(fullName).digest("hex"),
    name: job.name,
    fullName,
    status,
    stage: "finished",
    start,
    // A skipped job can end before it starts.
    stop: Math.max(start, Date.parse(job.completedAt)),
    labels: [
      { name: "suite", value: `workflow: ${workflowName}` },
      { name: "feature", value: "workflows" },
    ],
    links: [{ name: "Log", url: job.url, type: "link" }],
    ...(status === "passed"
      ? {}
      : { statusDetails: { message: [job.conclusion, ...failed].join(": ") } }),
  };
  writeFileSync(join(outDir, `${uuid}-result.json`), JSON.stringify(result, null, 2) + "\n");
}
console.log(`jobs -> allure: ${workflowName}: wrote ${done.length} results to ${outDir}`);
