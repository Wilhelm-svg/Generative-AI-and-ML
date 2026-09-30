/**
 * Check a model's extraction against the text it came from.
 *
 * WHY THIS EXISTS
 *
 * The previous version of this service tried to solve extraction accuracy inside
 * the prompt. Its invoice system prompt ran to forty lines and contained shouty
 * capitals, tick-and-cross emoji, four worked examples of the same mistake, and a
 * closing instruction to "VERIFY: Count digits in source = Count digits in
 * result". The specific failure it was fighting is recorded in those examples:
 * the model would read `$1,299.99` and return `299.99`, or read `$99.99` and
 * return `0.99` — dropping leading digits at a comma or a boundary.
 *
 * That prompt is evidence of two things. The problem was real, and prompting was
 * not fixing it. Asking a model to check its own arithmetic is asking the
 * unreliable component to validate itself.
 *
 * So the prompt is now short and the checking happens here, in code, against the
 * source text. This is the difference between hoping for accuracy and measuring
 * it: an amount the model returned that does not appear in the document is
 * detectable without knowing the right answer in advance, which means it can be
 * caught in production and not just in an evaluation.
 *
 * A failed check does not discard the extraction. It is attached to the result as
 * a `VerificationReport`, so the caller can see both what was extracted and what
 * could not be confirmed, and decide for itself whether to route the document for
 * human review. Silently dropping a field would be worse than reporting it as
 * unverified.
 */

import type { InvoiceData, VerificationCheck, VerificationReport } from "./types.js";

/** Tolerance for comparing money, in currency units. Covers float representation. */
const MONEY_EPSILON = 0.01;

/**
 * Candidate numeric runs, longest form first so `1,299.99` wins over `1`.
 *
 * Thousands separators are handled because they are where the truncation bug
 * lived: `1,299.99` has to be read as one number, not as `1` and `299.99`.
 *
 * Both separator conventions are captured by the same pattern and disambiguated
 * afterwards, because `1,299.99` and `1.299,99` are the same value written two
 * ways and getting the convention backwards changes it by a factor of a thousand.
 */
const NUMERIC_RUN = /\d{1,3}(?:[.,]\d{3})+(?:[.,]\d{1,2})?|\d+[.,]\d{1,2}|\d+/g;

/**
 * Characters that, adjacent to a numeric run, mean it is part of an identifier
 * rather than a monetary amount.
 *
 * This is the fix for a false-pass in an earlier version of this module. The
 * candidate pattern ended in a bare `\d+`, so every integer anywhere in the
 * document counted as an amount — which meant `total_present_in_document` could
 * pass on a coincidence. An invoice numbered `INV-2024-0042` contributed `2024`
 * and `42`, and a date of `2024-03-15` contributed three more. A model returning
 * `2024` as the total would have been reported as verified.
 *
 * Hyphens, slashes, underscores and letters are the giveaway: real totals are not
 * written `-2024-`. This produces false *alarms* in the rare case of a genuinely
 * hyphenated amount, which is the safe direction — a flagged correct extraction
 * costs a human glance, an unflagged wrong one reaches an accounts-payable system.
 */
const IDENTIFIER_NEIGHBOUR = /[A-Za-z0-9\-_/]/;

/** Parse a numeric run, deciding which separator is the decimal point. */
function parseRun(raw: string): number | null {
  const lastComma = raw.lastIndexOf(",");
  const lastDot = raw.lastIndexOf(".");

  let normalised: string;
  if (lastComma >= 0 && lastDot >= 0) {
    // Both present: whichever comes last is the decimal separator.
    normalised =
      lastComma > lastDot ? raw.replace(/\./g, "").replace(",", ".") : raw.replace(/,/g, "");
  } else if (lastComma >= 0) {
    // Only commas. Exactly two trailing digits after a single comma reads as a
    // decimal (`1299,99`); anything else is thousands grouping (`1,299`).
    const decimalLike = /^\d+,\d{1,2}$/.test(raw);
    normalised = decimalLike ? raw.replace(",", ".") : raw.replace(/,/g, "");
  } else {
    // Only dots, or none. `1.299` is ambiguous; three trailing digits after a
    // single dot is read as grouping, matching how invoices are actually written.
    normalised = /^\d{1,3}(?:\.\d{3})+$/.test(raw) ? raw.replace(/\./g, "") : raw;
  }

  const value = Number(normalised);
  return Number.isFinite(value) ? value : null;
}

/** Currency symbols and codes that mark a number as money. */
const CURRENCY_MARK = /[$€£]\s*$|\b(?:USD|EUR|GBP)\s*$/;

interface Candidate {
  value: number;
  /**
   * Whether the number is *written* as money: it has a decimal part, uses
   * thousands grouping, or sits next to a currency symbol or code.
   */
  monetaryForm: boolean;
}

function candidates(text: string): Candidate[] {
  const found: Candidate[] = [];

  for (const match of text.matchAll(NUMERIC_RUN)) {
    const raw = match[0];
    const start = match.index;
    const before = start > 0 ? text[start - 1] : "";
    const after = text[start + raw.length] ?? "";

    // Embedded in an identifier or a date: not an amount at all.
    if (IDENTIFIER_NEIGHBOUR.test(before) || IDENTIFIER_NEIGHBOUR.test(after)) continue;

    const value = parseRun(raw);
    if (value === null) continue;

    const hasSeparator = /[.,]/.test(raw);
    const precededByCurrency = CURRENCY_MARK.test(text.slice(Math.max(0, start - 6), start));
    found.push({ value, monetaryForm: hasSeparator || precededByCurrency });
  }

  return found;
}

/**
 * Every number in `text` that could be a monetary amount.
 *
 * Two filters, and the second one exists because the first was not enough.
 *
 * Rejecting identifier-adjacent digits removes dates and reference numbers, but a
 * product name carries them too: "Dell Laptop XPS 15" contributes 15 and
 * "Microsoft Office 365" contributes 365, both as perfectly ordinary standalone
 * tokens. A model returning 15 as the invoice total would then have been reported
 * as verified, because 15 really does appear in the document.
 *
 * So: if a document writes *any* of its numbers as money — with a decimal part,
 * thousands grouping, or a currency symbol — then that is how amounts are written
 * in this document, and a bare product number is not a plausible total. Only the
 * monetary-form numbers count. A document that writes no number that way (a bare
 * "Total: 3000") falls back to every candidate, so the common case still works.
 *
 * This is a heuristic and it is deliberately biased toward false alarms: a flagged
 * correct extraction costs a human glance, an unflagged wrong one reaches an
 * accounts-payable process.
 */
export function monetaryAmounts(text: string): number[] {
  const found = candidates(text);
  const monetary = found.filter((candidate) => candidate.monetaryForm);
  return (monetary.length > 0 ? monetary : found).map((candidate) => candidate.value);
}

const near = (a: number, b: number): boolean => Math.abs(a - b) <= MONEY_EPSILON;

/**
 * Whether `value` appears among the numbers present in `text`.
 *
 * Compared on magnitude, not signed value. A document writes a discount as
 * `Loyalty discount: -$480.00`, and a model reasonably returns that line item as
 * `-480` — the minus is its interpretation of the word "discount", not a numeric
 * fact stated in the document. The amount parser deliberately does not capture
 * leading signs (a hyphen next to a number usually means an identifier, not a
 * negative), so comparing signed values meant every credit and discount line was
 * reported as absent. Measured on the evaluation set, that was two of three false
 * alarms the verifier produced.
 */
export function amountAppearsIn(value: number, text: string): boolean {
  const magnitude = Math.abs(value);
  return monetaryAmounts(text).some((candidate) => near(Math.abs(candidate), magnitude));
}

/**
 * Whether `value` looks like a source amount with leading digits removed.
 *
 * This is the specific regression the old prompt was written to prevent, and it
 * is checked directly rather than hoped for. `299.99` against a source containing
 * `1299.99` matches here: the decimal part is identical and the extracted value
 * is a proper numeric suffix of the original. Reported separately from "not
 * found" because the diagnosis is different and far more useful — a truncated
 * amount is a plausible-looking wrong number, which is the dangerous kind.
 */
export function looksTruncated(value: number, text: string): number | null {
  for (const candidate of monetaryAmounts(text)) {
    if (near(candidate, value) || candidate <= value) continue;
    const candidateText = candidate.toFixed(2);
    const valueText = value.toFixed(2);
    if (candidateText.length > valueText.length && candidateText.endsWith(valueText)) {
      return candidate;
    }
  }
  return null;
}

/**
 * Verify an extracted invoice against its source document.
 *
 * Each check is reported individually. A single boolean would tell an operator
 * that something is wrong without saying what, and the whole value of checking is
 * being able to say "the total is right but one line item is missing from the
 * document".
 */
export function verifyInvoice(data: InvoiceData, sourceText: string): VerificationReport {
  const checks: VerificationCheck[] = [];

  // ── The total appears in the document ──────────────────────────────────
  const truncated = looksTruncated(data.amount, sourceText);
  if (truncated !== null) {
    checks.push({
      name: "total_not_truncated",
      passed: false,
      detail:
        `extracted ${data.amount} looks like ${truncated} with leading digits dropped, ` +
        `which is the known failure mode for thousands separators`,
    });
  } else {
    const totalFound = amountAppearsIn(data.amount, sourceText);
    checks.push({
      name: "total_present_in_document",
      passed: totalFound,
      detail: totalFound
        ? undefined
        : `extracted total ${data.amount} does not appear in the document`,
    });
  }

  // ── Every line item appears in the document ────────────────────────────
  const missingItems = data.line_items.filter((item) => !amountAppearsIn(item.amount, sourceText));
  checks.push({
    name: "line_item_amounts_present",
    passed: missingItems.length === 0,
    detail:
      missingItems.length === 0
        ? undefined
        : `${missingItems.length} line item amount(s) not found in the document: ` +
          missingItems.map((item) => `${item.description} = ${item.amount}`).join("; "),
  });

  /**
   * There is deliberately no "line items must not exceed the total" check.
   *
   * There was one, and it was removed after the evaluation set measured it: it
   * accounted for one of the verifier's three false alarms and caught nothing the
   * other checks miss.
   *
   * Its premise — that line items are disjoint addends of the total — is false for
   * real invoices. A document with `Widget A: $500 / Widget B: $250 / Subtotal:
   * $750 / VAT: $150 / Total: $925` invites a model to return the subtotal row as
   * a line item, and then the sum double-counts and exceeds the total while every
   * extracted figure is correct. Tax, shipping and rounding lines do the same in
   * the other direction.
   *
   * What the check was for — a lost digit in the total — is already covered
   * directly and without ambiguity by `total_not_truncated` and
   * `total_present_in_document`. Keeping a heuristic whose failures are mostly
   * noise trains an operator to ignore the report, and then the checks that do
   * work go unread with it.
   *
   * It is recorded here rather than silently deleted, because "we tried this and
   * measured it as counterproductive" is more useful to the next reader than an
   * absence.
   */

  // ── The date is a real date, and it came from the document ─────────────
  const parsedDate = /^\d{4}-\d{2}-\d{2}$/.test(data.date) ? new Date(data.date) : null;
  const dateValid = parsedDate !== null && !Number.isNaN(parsedDate.getTime());
  checks.push({
    name: "date_is_iso_and_valid",
    passed: dateValid,
    detail: dateValid ? undefined : `"${data.date}" is not a valid YYYY-MM-DD date`,
  });

  // ── The currency matches a symbol or code in the document ──────────────
  // Skipped rather than failed when the document names no currency at all, since
  // plenty of invoices do not and a default is not a mistake.
  const symbols: Record<string, RegExp> = {
    USD: /\$|\bUSD\b/,
    EUR: /€|\bEUR\b/,
    GBP: /£|\bGBP\b/,
  };
  const documentNamesACurrency = Object.values(symbols).some((pattern) => pattern.test(sourceText));
  if (documentNamesACurrency) {
    const pattern = symbols[data.currency];
    const matches = pattern !== undefined && pattern.test(sourceText);
    checks.push({
      name: "currency_matches_document",
      passed: matches,
      detail: matches ? undefined : `document does not mention ${data.currency}`,
    });
  }

  // ── The vendor name is a substring of the document ─────────────────────
  // Compared on collapsed whitespace and case, because a model reasonably
  // normalises "ACME  CORP" to "Acme Corp" and that is not an error.
  const normalise = (value: string): string => value.toLowerCase().replace(/\s+/g, " ").trim();
  const vendorFound =
    data.vendor.trim().length > 0 && normalise(sourceText).includes(normalise(data.vendor));
  checks.push({
    name: "vendor_present_in_document",
    passed: vendorFound,
    detail: vendorFound ? undefined : `vendor "${data.vendor}" does not appear in the document`,
  });

  return { passed: checks.every((check) => check.passed), checks };
}
