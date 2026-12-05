/**
 * Hermetic verifier evaluation. No model, no network, no API key, no database.
 *
 *   npm run evaluate:verifier
 *
 * `evaluate.mjs` measures the verifier through a live model, so its verdict figures
 * move with the model and the provider's quota. This measures `verification.ts`
 * alone, two ways:
 *
 *   replay       the fixture's expected values stand in for the model's output.
 *                Any verdict but "confirmed" on a labelled case is a false alarm,
 *                and both unverifiable documents must be flagged.
 *   adversarial  wrong extractions injected on purpose (VAT or subtotal as the
 *                total, a total from another line, off by a cent or x10, and
 *                leading digits dropped under every digit-grouping style). The
 *                number that matters is how many passed. It must be 0.
 *
 * Exits non-zero on any false alarm, any missed unverifiable document, or any
 * wrong extraction that passed. Needs `npm run build` first (the npm script does it).
 */

import { readFileSync } from "node:fs";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const here = path.dirname(fileURLToPath(import.meta.url));
const fixture = JSON.parse(
  readFileSync(path.join(here, "..", "tests", "fixtures", "eval-set.json"), "utf-8"),
);
const modulePath = path.join(here, "..", "dist", "ai-automation-system", "src", "verifierEval.js");
const { replayFixture, runAdversarial } = await import(pathToFileURL(modulePath).href);

const replay = replayFixture(fixture.invoices);
const adversarial = runAdversarial(fixture.invoices);

console.log("replay (fixture expected values as the model output)");
console.log(`  cases                 ${replay.cases}`);
console.log(`  confirmed             ${replay.confirmed}`);
console.log(`  flagged               ${replay.flagged}`);
console.log(
  `  false alarms          ${replay.falseAlarms.length} ${replay.falseAlarms.join(", ")}`,
);
console.log(`  unverifiable passed   ${replay.missed.length} ${replay.missed.join(", ")}`);
console.log("adversarial (wrong extractions injected)");
console.log(`  cases                 ${adversarial.cases}`);
console.log(`  wrong extraction passed  ${adversarial.wrongPassed.length}`);
for (const label of adversarial.wrongPassed.slice(0, 20)) console.log(`    - ${label}`);

const failures = [];
if (replay.falseAlarms.length > 0) failures.push(`${replay.falseAlarms.length} false alarm(s)`);
if (replay.missed.length > 0)
  failures.push(`${replay.missed.length} unverifiable document(s) passed`);
if (adversarial.wrongPassed.length > 0) {
  failures.push(`${adversarial.wrongPassed.length} wrong extraction(s) passed`);
}
if (failures.length > 0) {
  console.error(`\nFAIL: ${failures.join("; ")}`);
  process.exit(1);
}
console.log("\nPASS");
