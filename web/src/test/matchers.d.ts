import "vitest";

declare module "vitest" {
  interface Assertion<T = unknown> {
    toBeInTheDocument(): T;
    toHaveTextContent(text: string | RegExp): T;
    toHaveAttribute(name: string, value?: string): T;
    toHaveValue(value: string): T;
    toBeEnabled(): T;
  }
  interface AsymmetricMatchersContaining {
    toBeInTheDocument(): unknown;
  }
}
