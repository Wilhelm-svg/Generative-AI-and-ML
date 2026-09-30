import { describe, expect, it } from "vitest";
import * as fc from "fast-check";
import { amountAppearsIn, looksTruncated, monetaryAmounts, verifyInvoice } from "./verification.js";
import type { InvoiceData } from "./types.js";

/**
 * These tests are the reason the invoice prompt could be cut from forty lines to
 * four. The old prompt contained four worked examples of the same failure —
 * `$1,299.99` read as `299.99`, `$99.99` read as `0.99` — which is documentary
 * evidence that the model got this wrong often enough to be worth shouting about,
 * and that shouting was not fixing it. Checking against the source text is.
 */

const invoice = (overrides: Partial<InvoiceData> = {}): InvoiceData => ({
  vendor: "Acme Corp",
  amount: 3000,
  currency: "USD",
  date: "2024-03-15",
  line_items: [],
  ...overrides,
});

const SOURCE = `Vendor: Acme Corp
Invoice: INV-2024-0042
Date: 2024-03-15
Dell Laptop XPS 15: $1,299.99
Microsoft Office 365: $99.99
USB-C Hub: $45.50
Total: $1,445.48`;

describe("monetaryAmounts", () => {
  it("reads a thousands separator as one number, not two", () => {
    // This is the whole ballgame. If "1,299.99" is tokenised as 1 and 299.99, then
    // a model that returns 299.99 looks correct to the verifier and the bug this
    // module exists to catch walks straight through.
    const amounts = monetaryAmounts("Dell Laptop XPS 15: $1,299.99");
    expect(amounts).toContain(1299.99);
    expect(amounts).not.toContain(299.99);
  });

  it("reads European formatting without inflating the value a thousandfold", () => {
    // "1.299,99" means the same as "1,299.99". Applying the US convention to it
    // yields 1.299 — off by a factor of a thousand, in the direction that makes an
    // invoice look cheap.
    expect(monetaryAmounts("Gesamt: 1.299,99 EUR")).toContain(1299.99);
  });

  it("finds every amount in a multi-line document", () => {
    const amounts = monetaryAmounts(SOURCE);
    for (const expected of [1299.99, 99.99, 45.5, 1445.48]) {
      expect(amounts).toContain(expected);
    }
  });

  it("returns nothing for text with no numbers", () => {
    expect(monetaryAmounts("no digits here at all")).toEqual([]);
  });

  /**
   * The false-pass this filter closes.
   *
   * An earlier version ended its candidate pattern in a bare `\d+`, so every
   * integer anywhere in the document counted as a monetary amount. That made
   * `total_present_in_document` passable by coincidence: an invoice numbered
   * `INV-2024-0042` contributed 2024 and 42, and a date of `2024-03-15`
   * contributed three more. A model returning 2024 as the total would have been
   * reported as verified — a wrong number carrying a clean bill of health, which
   * is the single worst thing this module could produce.
   */
  it("ignores numbers embedded in identifiers and dates", () => {
    const amounts = monetaryAmounts(SOURCE);

    // From "Invoice: INV-2024-0042" and "Date: 2024-03-15".
    for (const identifierPart of [2024, 42, 3]) {
      expect(amounts, `${identifierPart} should not count as an amount`).not.toContain(
        identifierPart,
      );
    }
    // The real amounts are still found.
    expect(amounts).toContain(1445.48);
  });

  it("ignores numbers that are part of a product name", () => {
    // "Dell Laptop XPS 15" and "Microsoft Office 365" contribute 15 and 365 as
    // ordinary standalone tokens, so the identifier filter alone does not reject
    // them. A model returning 15 as the invoice total would otherwise have been
    // reported as verified, because 15 genuinely appears in the document.
    const amounts = monetaryAmounts(SOURCE);

    expect(amounts).not.toContain(15);
    expect(amounts).not.toContain(365);
    // Only the numbers written as money survive.
    expect(amounts.sort((a, b) => a - b)).toEqual([45.5, 99.99, 1299.99, 1445.48]);
  });

  it("falls back to every candidate when the document writes no number as money", () => {
    // Rejecting too much produces false alarms on ordinary documents, which is how
    // a verifier gets switched off. A bare total with no symbol still has to work.
    expect(monetaryAmounts("Total: 3000")).toContain(3000);
    expect(monetaryAmounts("Vendor: Acme\nTotal 42")).toContain(42);
  });

  it("does not treat a reference number as an amount", () => {
    for (const text of [
      "Invoice: INV-2024-0042",
      "PO-88231",
      "Order 2024/0199",
      "Ref: ACC_77410",
      "Due 2024-03-15",
      "Tel: 555-0134",
    ]) {
      expect(monetaryAmounts(text), text).toEqual([]);
    }
  });

  it("still finds a bare total with no currency symbol", () => {
    // Rejecting too much would produce false alarms on ordinary documents, which
    // is how a verifier gets switched off.
    expect(monetaryAmounts("Total: 3000")).toContain(3000);
    expect(monetaryAmounts("Amount due 1450.75 on receipt")).toContain(1450.75);
    expect(monetaryAmounts("Total: 3000.")).toContain(3000);
  });

  it("disambiguates the decimal separator by which one comes last", () => {
    // The same value written two ways. Reading the convention backwards changes it
    // by a factor of a thousand, in the direction that makes an invoice look cheap.
    expect(monetaryAmounts("1,299.99")).toContain(1299.99);
    expect(monetaryAmounts("1.299,99")).toContain(1299.99);
    // A lone comma with two trailing digits is a decimal, not grouping.
    expect(monetaryAmounts("1299,99")).toContain(1299.99);
    // A lone comma with three is grouping.
    expect(monetaryAmounts("1,299")).toContain(1299);
    // Dot grouping without a decimal part.
    expect(monetaryAmounts("1.299")).toContain(1299);
  });
});

describe("looksTruncated", () => {
  it("identifies an amount missing its leading digits", () => {
    // The documented failure, asserted directly rather than hoped for.
    expect(looksTruncated(299.99, "Dell Laptop XPS 15: $1,299.99")).toBe(1299.99);
    expect(looksTruncated(0.99, "Microsoft Office 365: $99.99")).toBeNull();
    expect(looksTruncated(5.5, "USB-C Hub: $45.50")).toBe(45.5);
  });

  it("does not flag a correct amount", () => {
    expect(looksTruncated(1299.99, SOURCE)).toBeNull();
    expect(looksTruncated(45.5, SOURCE)).toBeNull();
  });

  it("does not flag an amount larger than anything in the document", () => {
    // A truncation is always smaller than its source; a larger number is a
    // different kind of wrong and must not be misreported as this one.
    expect(looksTruncated(99999.99, SOURCE)).toBeNull();
  });
});

describe("verifyInvoice", () => {
  const checkNamed = (
    report: ReturnType<typeof verifyInvoice>,
    name: string,
  ): { passed: boolean; detail?: string } => {
    const found = report.checks.find((check) => check.name === name);
    expect(found, `expected a check named ${name}`).toBeDefined();
    return found!;
  };

  it("passes a faithful extraction", () => {
    const report = verifyInvoice(
      invoice({
        amount: 1445.48,
        line_items: [
          { description: "Dell Laptop XPS 15", amount: 1299.99 },
          { description: "Microsoft Office 365", amount: 99.99 },
          { description: "USB-C Hub", amount: 45.5 },
        ],
      }),
      SOURCE,
    );

    expect(report.passed).toBe(true);
  });

  it("fails a truncated total and names the value it should have been", () => {
    // The detail matters as much as the boolean: "445.48 looks like 1445.48 with
    // leading digits dropped" tells an operator what happened. "verification
    // failed" sends them to read the document themselves.
    const report = verifyInvoice(invoice({ amount: 445.48 }), SOURCE);

    expect(report.passed).toBe(false);
    const check = checkNamed(report, "total_not_truncated");
    expect(check.passed).toBe(false);
    expect(check.detail).toMatch(/1445\.48/);
  });

  it("fails a total that simply is not in the document", () => {
    const report = verifyInvoice(invoice({ amount: 9999 }), SOURCE);

    expect(report.passed).toBe(false);
    expect(checkNamed(report, "total_present_in_document").passed).toBe(false);
  });

  it("fails a hallucinated line item", () => {
    // A model inventing a plausible extra charge is the failure that costs money,
    // and it is invisible without checking each amount against the source.
    const report = verifyInvoice(
      invoice({
        amount: 1445.48,
        line_items: [
          { description: "Dell Laptop XPS 15", amount: 1299.99 },
          { description: "Extended Warranty", amount: 249.0 },
        ],
      }),
      SOURCE,
    );

    expect(report.passed).toBe(false);
    const check = checkNamed(report, "line_item_amounts_present");
    expect(check.passed).toBe(false);
    expect(check.detail).toMatch(/Extended Warranty/);
  });

  it("does not reconcile line items against the total at all", () => {
    /**
     * A check for this existed and was removed after the evaluation set measured
     * it producing a false alarm and catching nothing the other checks miss.
     *
     * Its premise — line items are disjoint addends of the total — is false for
     * real invoices: a document with a `Subtotal:` row invites a model to return it
     * as a line item, and then the sum double-counts while every extracted figure
     * is correct. A lost digit in the total is already caught directly by
     * `total_not_truncated`.
     *
     * Asserted as an absence so the removal is deliberate rather than a
     * regression somebody re-adds.
     */
    const report = verifyInvoice(
      invoice({
        amount: 1445.48,
        line_items: [
          { description: "Dell Laptop XPS 15", amount: 1299.99 },
          { description: "Subtotal", amount: 1445.48 },
        ],
      }),
      SOURCE,
    );

    expect(report.checks.map((check) => check.name)).not.toContain(
      "line_items_do_not_exceed_total",
    );
    // Every figure is present in the document, so nothing is flagged.
    expect(report.passed).toBe(true);
  });

  it("verifies a discount line by magnitude, not by signed value", () => {
    /**
     * A document writes a discount as `-$480.00` and a model reasonably returns
     * that line item as `-480`. The minus is the model's reading of the word
     * "discount", not a numeric fact in the document, and the amount parser
     * deliberately does not capture leading signs — a hyphen beside a number
     * usually means an identifier.
     *
     * Comparing signed values meant every credit and discount line was reported as
     * absent. On the evaluation set that was two of three false alarms.
     */
    const document = `Vendor: Tyrell Corporation
Date: 2024-09-02
Nexus Support Plan: $4,800.00
Loyalty discount: -$480.00
Amount Due: $4,320.00`;

    const report = verifyInvoice(
      {
        vendor: "Tyrell Corporation",
        amount: 4320,
        currency: "USD",
        date: "2024-09-02",
        line_items: [
          { description: "Nexus Support Plan", amount: 4800 },
          { description: "Loyalty discount", amount: -480 },
        ],
      },
      document,
    );

    expect(checkNamed(report, "line_item_amounts_present").passed).toBe(true);
    expect(report.passed).toBe(true);
  });

  it("rejects a date that is not a real ISO date", () => {
    for (const date of ["15/03/2024", "2024-13-45", "March 15 2024", ""]) {
      const report = verifyInvoice(invoice({ amount: 1445.48, date }), SOURCE);
      expect(checkNamed(report, "date_is_iso_and_valid").passed, date).toBe(false);
    }
  });

  it("fails a currency the document never mentions", () => {
    const report = verifyInvoice(invoice({ amount: 1445.48, currency: "EUR" }), SOURCE);
    expect(checkNamed(report, "currency_matches_document").passed).toBe(false);
  });

  it("skips the currency check when the document names no currency", () => {
    // Plenty of documents omit it, and defaulting is not an error.
    const report = verifyInvoice(
      invoice({ amount: 100, currency: "USD" }),
      "Vendor: Acme Corp\nDate: 2024-03-15\nTotal: 100",
    );
    expect(report.checks.some((check) => check.name === "currency_matches_document")).toBe(false);
  });

  it("fails a vendor that does not appear, and tolerates whitespace and case", () => {
    expect(
      checkNamed(
        verifyInvoice(invoice({ amount: 1445.48, vendor: "Globex" }), SOURCE),
        "vendor_present_in_document",
      ).passed,
    ).toBe(false);

    // A model normalising "ACME   CORP" to "Acme Corp" is not an error.
    expect(
      checkNamed(
        verifyInvoice(
          invoice({ amount: 100, vendor: "Acme Corp" }),
          "Vendor: ACME   CORP\nTotal: 100",
        ),
        "vendor_present_in_document",
      ).passed,
    ).toBe(true);
  });
});

describe("verification properties", () => {
  it("never reports a faithfully copied amount as absent", () => {
    // The property that matters for trust: the verifier must not produce false
    // alarms on correct extractions, or operators learn to ignore it.
    fc.assert(
      fc.property(
        fc.integer({ min: 0, max: 9_999_999 }),
        fc.integer({ min: 0, max: 99 }),
        (whole, cents) => {
          const value = Number(`${whole}.${String(cents).padStart(2, "0")}`);
          const document = `Total: ${value.toFixed(2)}`;
          expect(amountAppearsIn(value, document)).toBe(true);
        },
      ),
      { numRuns: 300 },
    );
  });

  it("always produces at least one check and a consistent verdict", () => {
    fc.assert(
      fc.property(
        fc.record({
          vendor: fc.string({ maxLength: 30 }),
          amount: fc.double({ min: 0, max: 1e6, noNaN: true }),
          currency: fc.constantFrom("USD", "EUR", "GBP"),
          date: fc.constantFrom("2024-03-15", "not-a-date", ""),
        }),
        fc.string({ maxLength: 200 }),
        (fields, document) => {
          const report = verifyInvoice({ ...fields, line_items: [] }, document);
          expect(report.checks.length).toBeGreaterThan(0);
          // `passed` is not an independent field that can drift from the checks.
          expect(report.passed).toBe(report.checks.every((check) => check.passed));
        },
      ),
      { numRuns: 200 },
    );
  });
});
