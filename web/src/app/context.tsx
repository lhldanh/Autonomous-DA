import { createContext, useContext } from "react";
import type { Client } from "../api/types";
import type { RecentStore } from "./recent";

export interface AppConfig {
  mock: boolean;
  api: string;
  speed: number;
  seed: string | null;
  auto: boolean;
}

export interface AppContextValue {
  client: Client;
  store: RecentStore;
  config: AppConfig;
}

export const AppContext = createContext<AppContextValue | null>(null);

export function useApp(): AppContextValue {
  const v = useContext(AppContext);
  if (!v) throw new Error("AppContext is missing");
  return v;
}

// `?mock=1` scripted fake backend (`&speed=fast|<n>`, `&seed=revenue|late|fanout`, `&auto=1`),
// `?api=<origin>` talks to an API on another origin.
export function parseConfig(search: string): AppConfig {
  const q = new URLSearchParams(search);
  const speedParam = q.get("speed");
  const n = Number(speedParam);
  return {
    mock: q.get("mock") === "1",
    api: q.get("api") || "",
    speed: speedParam === "fast" ? 0.15 : n > 0 ? n : 1,
    seed: q.get("mock") === "1" ? q.get("seed") : null,
    auto: q.get("auto") === "1",
  };
}
