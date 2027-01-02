#!/usr/bin/env node
// coverage_to_allure.mjs — convert an lcov report to Allure result files.
//
// Usage: node scripts/quality/coverage_to_allure.mjs <lcov.info> <root> <out-dir> [<html-url>]
//
// One result per source file, named relative to <root>: passed when every
// line is covered, else failed with the uncovered line numbers. <html-url>,
// the annotated report, is linked from each.
import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { createHash, randomUUID } from "node:crypto";
import { join, relative } from "node:path";

const [input, root, outDir, url] = process.argv.slice(2);
if (!outDir) {
  console.error("usage: node coverage_to_allure.mjs <lcov.info> <root> <out-dir> [<html-url>]");
  process.exit(1);
}

const files = [];
for (const line of readFileSync(input, "utf8").split(/\r?\n/)) {
  if (line.startsWith("SF:")) {
    files.push({ name: relative(root, line.slice(3)).replaceAll("\\", "/"), lines: 0, missed: [] });
  } else if (line.startsWith("DA:")) {
    const [number, hits] = line.slice(3).split(",").map(Number);
    const file = files.at(-1);
    file.lines += 1;
    if (hits === 0) file.missed.push(number);
  }
}
if (files.length === 0) {
  console.error(`error: no source file in ${input}`);
  process.exit(1);
}

mkdirSync(outDir, { recursive: true });
const now = Date.now();
for (const { name, lines, missed } of files) {
  const fullName = `coverage.${name}`;
  const uuid = randomUUID();
  const covered = `${lines - missed.length} of ${lines} lines covered`;
  const result = {
    uuid,
    historyId: createHash("sha256").update(fullName).digest("hex"),
    name,
    fullName,
    description: covered,
    status: missed.length ? "failed" : "passed",
    stage: "finished",
    start: now,
    stop: now,
    labels: [
      { name: "suite", value: "coverage" },
      { name: "feature", value: "coverage" },
    ],
    links: url ? [{ name: "Line by line", url, type: "link" }] : [],
    ...(missed.length
      ? { statusDetails: { message: covered, trace: `uncovered lines: ${missed.join(", ")}` } }
      : {}),
  };
  writeFileSync(join(outDir, `${uuid}-result.json`), JSON.stringify(result, null, 2) + "\n");
}
console.log(`coverage -> allure: wrote ${files.length} results to ${outDir}`);
