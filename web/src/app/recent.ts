// Recent runs: localStorage per API base (memory only on the mock backend).
export interface RecentRun {
  id: string;
  objective?: string;
  ts?: number;
  status?: string;
  auto?: boolean;
}

const MAX = 40;

export class RecentStore {
  private readonly key: string;
  private readonly memoryOnly: boolean;
  private memory: RecentRun[] = [];
  private listeners = new Set<() => void>();
  private cache: RecentRun[] | null = null;

  constructor(label: string, memoryOnly = false) {
    this.key = `dw.runs.v1:${label}`;
    this.memoryOnly = memoryOnly;
  }

  subscribe = (fn: () => void): (() => void) => {
    this.listeners.add(fn);
    return () => { this.listeners.delete(fn); };
  };

  // Stable between changes (useSyncExternalStore compares by identity).
  getSnapshot = (): RecentRun[] => {
    if (!this.cache) this.cache = this.read();
    return this.cache;
  };

  all(): RecentRun[] {
    return this.getSnapshot();
  }

  private read(): RecentRun[] {
    if (this.memoryOnly) return this.memory;
    try {
      const v: unknown = JSON.parse(localStorage.getItem(this.key) || "[]");
      return Array.isArray(v) ? (v as RecentRun[]).filter((r) => r && typeof r.id === "string") : [];
    } catch { return []; }
  }

  private save(list: RecentRun[]): void {
    const trimmed = list.slice(0, MAX);
    if (this.memoryOnly) this.memory = trimmed;
    else {
      try { localStorage.setItem(this.key, JSON.stringify(trimmed)); } catch { /* storage full or blocked */ }
    }
    this.cache = trimmed;
    this.listeners.forEach((l) => l());
  }

  upsert(entry: RecentRun): void {
    const list = [...this.all()];
    const i = list.findIndex((r) => r.id === entry.id);
    if (i >= 0) {
      const next = { ...list[i], ...entry };
      if (JSON.stringify(next) === JSON.stringify(list[i])) return; // nothing changed: no repaint
      list[i] = next;
    } else list.unshift(entry);
    this.save(list);
  }

  remove(id: string): void { this.save(this.all().filter((r) => r.id !== id)); }
  clear(): void { this.save([]); }
}
