import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import {
  formatAmount,
  replayFixture,
  runAdversarial,
  SEPARATOR_STYLES,
  type EvalInvoiceCase,
} from "./verifierEval.js";

/**
 * The hermetic verifier evaluation, run as part of the unit suite so the
 * "wrong extraction passed" count is gated on every build and needs no API key.
 */

const fixture = JSON.parse(
  readFileSync(new URL("../tests/fixtures/eval-set.json", import.meta.url), "utf-8"),
) as { invoices: EvalInvoiceCase[] };

describe("replaying the evaluation fixture's expected values through the verifier", () => {
  it("confirms every correct extraction and flags both unverifiable documents", () => {
    const report = replayFixture(fixture.invoices);

    // No false alarms on a perfect model, and nothing unverifiable slips through.
    expect(report.falseAlarms).toEqual([]);
    expect(report.missed).toEqual([]);
    expect(report.cases).toBe(16);
    expect(report.confirmed).toBe(14);
    expect(report.flagged).toBe(2);
  });
});

describe("adversarial wrong extractions", () => {
  it("passes none: VAT, subtotal, other lines, off-by-a-cent, x10, and truncations", () => {
    const report = runAdversarial(fixture.invoices);

    expect(report.cases).toBeGreaterThan(200);
    expect(report.wrongPassed).toEqual([]);
  });

  it("covers every separator style, including NBSP and narrow NBSP", () => {
    expect(Object.keys(SEPARATOR_STYLES).sort()).toEqual(
      [
        "apostrophe",
        "eu-dot",
        "narrow-nbsp",
        "nbsp",
        "none",
        "space",
        "typographic-apostrophe",
        "us-comma",
      ].sort(),
    );
    expect(formatAmount(1299.99, "\u00A0", ",")).toBe("1\u00A0299,99");
    expect(formatAmount(1299.99, "\u202F", ",")).toBe("1\u202F299,99");
    expect(formatAmount(1299, "'", ".")).toBe("1'299.00");
    expect(formatAmount(100000, ".", ",")).toBe("100.000,00");
    expect(formatAmount(12.5, ",", ".")).toBe("12.50");
  });
});
