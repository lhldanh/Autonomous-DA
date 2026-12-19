import { useSyncExternalStore } from "react";
import type { RecentRun, RecentStore } from "./recent";

export function useRecent(store: RecentStore): RecentRun[] {
  return useSyncExternalStore(store.subscribe, store.getSnapshot);
}
