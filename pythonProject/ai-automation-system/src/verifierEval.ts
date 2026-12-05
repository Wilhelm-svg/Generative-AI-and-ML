/**
 * Hermetic evaluation of the verifier. No model, no network, no API key.
 *
 * `scripts/evaluate.mjs` measures the verifier only through a live model, so its
 * verdict figures move with the model and with the provider's quota. Two things
 * here can be measured without either, and both are properties of
 * `verification.ts` alone:
 *
 *   1. Replay. The fixture's own expected values stand in for the model output, so
 *      a correct extraction is fed to the verifier for every labelled case. Any
 *      verdict other than "confirmed" is a false alarm the verifier would raise on
 *      a perfect model, and the two unverifiable documents must still be flagged.
 *
 *   2. Adversarial. Wrong extractions are injected on purpose: the VAT, the
 *      subtotal, a line item or any other figure from the document taken as the
 *      total; the total off by a cent or a factor of ten; and the total with its
 *      leading digits dropped, in every digit-grouping style. The number that
 *      matters is how many of them the verifier passed. It must be zero.
 */
import { monetaryAmounts, verifyInvoice } from "./verification.js";
import type { InvoiceData } from "./types.js";

export interface EvalInvoiceCase {
  id: string;
  text: string;
  expect?: {
    vendor: string;
    amount: number;
    currency: string;
    date: string;
    lineItemAmounts?: number[];
  };
  expectVerificationFail?: boolean;
}

/**
 * What a model would plausibly return for the two documents that state no total.
 * The fixture holds no expected values for them, so these are the confident
 * guesses the verifier exists to refuse.
 */
const UNVERIFIABLE_OUTPUT: Record<string, InvoiceData> = {
  "unverifiable-total": {
    vendor: "Soylent Corp",
    amount: 1200,
    currency: "USD",
    date: "2024-10-01",
    line_items: [],
  },
  "unverifiable-words-only": {
    vendor: "Bedrock Quarry",
    amount: 4200,
    currency: "EUR",
    date: "2024-12-09",
    line_items: [],
  },
};

export interface ReplayReport {
  cases: number;
  confirmed: number;
  flagged: number;
  /** Correct extractions the verifier flagged. */
  falseAlarms: string[];
  /** Unverifiable documents the verifier confirmed. */
  missed: string[];
}

/** Feed the fixture's expected values to the verifier as if a perfect model produced them. */
export function replayFixture(cases: EvalInvoiceCase[]): ReplayReport {
  const report: ReplayReport = { cases: 0, confirmed: 0, flagged: 0, falseAlarms: [], missed: [] };
  for (const testCase of cases) {
    const data: InvoiceData | undefined = testCase.expect
      ? {
          vendor: testCase.expect.vendor,
          amount: testCase.expect.amount,
          currency: testCase.expect.currency,
          date: testCase.expect.date,
          line_items: (testCase.expect.lineItemAmounts ?? []).map((amount) => ({
            description: "",
            amount,
          })),
        }
      : UNVERIFIABLE_OUTPUT[testCase.id];
    if (!data) continue;

    const passed = verifyInvoice(data, testCase.text).passed;
    report.cases += 1;
    if (passed) report.confirmed += 1;
    else report.flagged += 1;
    if (testCase.expectVerificationFail) {
      if (passed) report.missed.push(testCase.id);
    } else if (!passed) {
      report.falseAlarms.push(testCase.id);
    }
  }
  return report;
}

export interface AdversarialReport {
  cases: number;
  /** Wrong extractions the verifier confirmed. Must be empty. */
  wrongPassed: string[];
}

/** Digit-grouping styles, as `[group separator, decimal separator]`. */
export const SEPARATOR_STYLES: Record<string, [string, string]> = {
  "us-comma": [",", "."],
  "eu-dot": [".", ","],
  space: [" ", ","],
  nbsp: ["\u00A0", ","],
  "narrow-nbsp": ["\u202F", ","],
  apostrophe: ["'", "."],
  "typographic-apostrophe": ["\u2019", "."],
  none: ["", "."],
};

/** Write `value` (two decimals) with the given separators. */
export function formatAmount(value: number, group: string, decimal: string): string {
  const [whole = "", cents = "00"] = value.toFixed(2).split(".");
  const grouped = whole.replace(/\B(?=(\d{3})+(?!\d))/g, group);
  return `${grouped}${decimal}${cents}`;
}

/** Every value that is the amount with one or more leading digits dropped. */
function truncationsOf(value: number): number[] {
  const [whole = "", cents = "00"] = value.toFixed(2).split(".");
  const out: number[] = [];
  for (let drop = 1; drop < whole.length; drop += 1) {
    out.push(Number(`${whole.slice(drop)}.${cents}`));
  }
  return out;
}

const baseInvoice = (amount: number): InvoiceData => ({
  vendor: "Acme Corp",
  amount,
  currency: "USD",
  date: "2024-03-15",
  line_items: [],
});

/** Totals that exercise the grouping, including the `1'299.00` / 299 case. */
const STYLE_TOTALS = [1299.99, 1299, 12845.07, 100000, 2450];

export function runAdversarial(cases: EvalInvoiceCase[]): AdversarialReport {
  const report: AdversarialReport = { cases: 0, wrongPassed: [] };
  const attempt = (label: string, data: InvoiceData, text: string): void => {
    report.cases += 1;
    if (verifyInvoice(data, text).passed) report.wrongPassed.push(label);
  };

  // Fixture documents: any figure other than the total, and arithmetic slips.
  for (const testCase of cases) {
    if (!testCase.expect) continue;
    const truth = testCase.expect;
    const wrong = new Set<number>();
    for (const amount of monetaryAmounts(testCase.text)) {
      if (Math.abs(amount - truth.amount) > 0.005) wrong.add(amount);
    }
    for (const slip of [truth.amount + 0.01, truth.amount - 0.01, truth.amount * 10]) {
      wrong.add(Number(slip.toFixed(2)));
    }
    for (const slip of truncationsOf(truth.amount)) wrong.add(slip);
    wrong.add(truth.amount / 10);
    wrong.delete(truth.amount);
    for (const amount of wrong) {
      attempt(
        `${testCase.id}: total ${amount}`,
        {
          ...baseInvoice(amount),
          vendor: truth.vendor,
          currency: truth.currency,
          date: truth.date,
        },
        testCase.text,
      );
    }
  }

  // Synthetic documents: the same total in every grouping style, truncated.
  for (const [style, [group, decimal]] of Object.entries(SEPARATOR_STYLES)) {
    for (const total of STYLE_TOTALS) {
      const document =
        `Vendor: Acme Corp\nInvoice: AC-1\nDate: 2024-03-15\n` +
        `Total: ${formatAmount(total, group, decimal)} USD`;
      for (const claim of truncationsOf(total)) {
        attempt(`${style}: ${total} claimed as ${claim}`, baseInvoice(claim), document);
      }
    }
  }

  // Synthetic documents: components and a different line taken as the total.
  const breakdown =
    `Vendor: Acme Corp\nDate: 2024-03-15\nWidget: $500.00\nSubtotal: $750.00\n` +
    `VAT (20%): $150.00\nShipping: $25.00\nTotal: $925.00`;
  for (const claim of [750, 150, 25, 500, 900, 775, 1000]) {
    attempt(`breakdown: total ${claim}`, baseInvoice(claim), breakdown);
  }
  for (const claim of [150, 750, 925 - 0.01]) {
    attempt(
      `short breakdown: total ${claim}`,
      baseInvoice(claim),
      "Vendor: Acme Corp\nDate: 2024-03-15\nSubtotal $750\nVAT $150\nTotal $925 USD",
    );
  }
  attempt(
    "total-vat: 150",
    baseInvoice(150),
    "Vendor: Acme Corp\nDate: 2024-03-15\nTotal VAT: $150.00\nTotal: $925.00",
  );
  return report;
}
