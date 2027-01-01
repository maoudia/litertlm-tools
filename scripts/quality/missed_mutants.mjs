#!/usr/bin/env node
// missed_mutants.mjs — the mutants that survived, as cargo-mutants filters.
//
// Usage: node scripts/quality/missed_mutants.mjs <outcomes.json>...
//
// Prints one anchored regex per missed mutant, for `cargo mutants --re`.
// Several files are read one by one, not merged: each mutant is in one shard.
import { readFileSync } from "node:fs";

for (const path of process.argv.slice(2)) {
  for (const o of JSON.parse(readFileSync(path, "utf8")).outcomes) {
    if (o.summary !== "MissedMutant") continue;
    console.log(`^${o.scenario.Mutant.name.replace(/[\\^$.*+?()[\]{}|]/g, "\\$&")}$`);
  }
}
