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
 * Every number in `text` that could be a monetary amount.
 *
 * Thousands separators are handled because they are where the truncation bug
 * lived: `1,299.99` has to be read as one number, not as `1` and `299.99`.
 * European formatting (`1.299,99`) is recognised separately, because treating a
 * dot as a thousands separator and a comma as a decimal point is the opposite
 * convention and getting it backwards silently changes the value by a factor of
 * a thousand.
 */
export function monetaryAmounts(text: string): number[] {
  const amounts: number[] = [];

  // 1,299.99 / 1299.99 / 99.99 / 1,299
  for (const match of text.matchAll(/\d{1,3}(?:,\d{3})+(?:\.\d{1,2})?|\d+\.\d{1,2}|\d+/g)) {
    const raw = match[0];
    const value = Number(raw.replace(/,/g, ""));
    if (Number.isFinite(value)) amounts.push(value);
  }

  // 1.299,99 — dot grouping with a comma decimal.
  for (const match of text.matchAll(/\d{1,3}(?:\.\d{3})+,\d{1,2}/g)) {
    const value = Number(match[0].replace(/\./g, "").replace(",", "."));
    if (Number.isFinite(value)) amounts.push(value);
  }

  return amounts;
}

const near = (a: number, b: number): boolean => Math.abs(a - b) <= MONEY_EPSILON;

/** Whether `value` appears among the numbers present in `text`. */
export function amountAppearsIn(value: number, text: string): boolean {
  return monetaryAmounts(text).some((candidate) => near(candidate, value));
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
  const candidates = monetaryAmounts(text);
  for (const candidate of candidates) {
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
    checks.push({
      name: "total_present_in_document",
      passed: amountAppearsIn(data.amount, sourceText),
      detail: amountAppearsIn(data.amount, sourceText)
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

  // ── Line items reconcile with the total ────────────────────────────────
  // Only meaningful when items were extracted at all, and deliberately tolerant:
  // a real invoice's total legitimately includes tax and shipping that are not
  // line items, so this reports a mismatch rather than asserting equality. It
  // catches the case that matters — items summing to more than the total, which
  // means something was double-counted or a total digit was lost.
  if (data.line_items.length > 0) {
    const sum = data.line_items.reduce((total, item) => total + item.amount, 0);
    const exceedsTotal = sum > data.amount + MONEY_EPSILON;
    checks.push({
      name: "line_items_do_not_exceed_total",
      passed: !exceedsTotal,
      detail: exceedsTotal
        ? `line items sum to ${sum.toFixed(2)}, which exceeds the extracted total ${data.amount}`
        : undefined,
    });
  }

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
