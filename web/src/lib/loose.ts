// Event payloads, preview cells and fixture data are server-shaped JSON that the console only
// ever shows as text (every value goes through String(), clip() or a number formatter). They are
// typed loosely on purpose: this is the one place where `any` is allowed.
// eslint-disable-next-line @typescript-eslint/no-explicit-any
export type Loose = any;
