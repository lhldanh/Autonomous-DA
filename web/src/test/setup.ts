import { cleanup } from "@testing-library/react";
import { afterEach, expect } from "vitest";

afterEach(() => {
  cleanup();
  localStorage.clear();
  sessionStorage.clear();
  window.location.hash = "";
});

// jsdom does not implement these
window.scrollTo = (() => {}) as typeof window.scrollTo;
Element.prototype.scrollIntoView = () => {};

// The few DOM matchers the tests use (jest-dom is not a dependency).
const text = (el: Element): string => (el.textContent ?? "").replace(/\s+/g, " ").trim();
expect.extend({
  toBeInTheDocument(el: Element | null) {
    return { pass: Boolean(el && el.ownerDocument.contains(el)), message: () => "expected element to be in the document" };
  },
  toHaveTextContent(el: Element, want: string | RegExp) {
    const got = text(el);
    const pass = typeof want === "string" ? got.includes(want) : want.test(got);
    return { pass, message: () => `expected text ${JSON.stringify(got)} ${pass ? "not " : ""}to match ${String(want)}` };
  },
  toHaveAttribute(el: Element, name: string, value?: string) {
    const got = el.getAttribute(name);
    const pass = value === undefined ? got !== null : got === value;
    return { pass, message: () => `expected attribute ${name}=${JSON.stringify(got)} ${pass ? "not " : ""}to be ${JSON.stringify(value)}` };
  },
  toHaveValue(el: HTMLInputElement, value: string) {
    return { pass: el.value === value, message: () => `expected value ${JSON.stringify(el.value)} to be ${JSON.stringify(value)}` };
  },
  toBeEnabled(el: HTMLButtonElement) {
    return { pass: !el.disabled, message: () => "expected element to be enabled" };
  },
});
