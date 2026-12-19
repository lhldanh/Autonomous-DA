import { useSyncExternalStore } from "react";

export type Route =
  | { name: "new" }
  | { name: "runs" }
  | { name: "run"; id: string }
  | { name: "memory"; id: string | null };

const decode = (s: string): string => { try { return decodeURIComponent(s); } catch { return s; } };

export function parseHash(hash: string): Route {
  const parts = (hash.replace(/^#/, "") || "/").split("/").filter(Boolean);
  if (parts[0] === "run" && parts[1]) return { name: "run", id: decode(parts[1]) };
  if (parts[0] === "memory") return { name: "memory", id: parts[1] ? decode(parts[1]) : null };
  if (parts[0] === "runs") return { name: "runs" };
  return { name: "new" };
}

const subscribe = (fn: () => void): (() => void) => {
  window.addEventListener("hashchange", fn);
  return () => window.removeEventListener("hashchange", fn);
};
const snapshot = (): string => window.location.hash;

export function useHash(): string {
  return useSyncExternalStore(subscribe, snapshot, () => "");
}

export function useRoute(): Route {
  return parseHash(useHash());
}

export function navigate(hash: string): void {
  window.location.hash = hash;
}
