// Wire types come from web/contract.json (generated into contract.gen.ts, see contractTypes.ts).
// Only what the contract leaves open (extra keys the console reads) is declared here.
import type { MemoryPage } from "../lib/memory";
import type {
  Agent,
  ArtifactDetail,
  ArtifactSummary,
  CancelResponse,
  Event as ContractEvent,
  RunAccepted,
  RunView as ContractRunView,
} from "./contract.gen";

export * from "./contract.gen";
export type { Event as RunEvent } from "./contract.gen";

export type RunView = ContractRunView & {
  created_at?: string | null;
  started_at?: string | null;
  finished_at?: string | null;
};

export interface RunOptions {
  max_steps?: number;
  max_tokens?: number;
  max_seconds?: number;
  datasource_id?: string;
}

export interface End {
  status: string;
  reason: string;
  last_seq: number;
}

export type ConnState = "live" | "reconnecting" | "polling" | "disconnected" | "idle";

export interface Subscription {
  close(): void;
}

export interface SubscribeOptions {
  after?: number;
  onEvent: (ev: ContractEvent) => void;
  onState: (s: ConnState) => void;
  onEnd?: (end: End) => void;
}

export interface DatasourceTable {
  name: string;
  rows?: number | null;
}
export interface Datasource {
  id: string;
  name: string;
  tables: DatasourceTable[];
}
export interface Relationship {
  key: string;
  left: string;
  right: string;
  confidence: number;
  cardinality: string;
  status: string;
  used?: boolean;
}

export interface DatasourceApi {
  list(): Promise<{ items: Datasource[]; live_enabled?: boolean }>;
  connectLive(name: string, connection: Record<string, unknown>): Promise<Datasource>;
  relationships(id: string): Promise<{ items: Relationship[] }>;
  decide(id: string, key: string, decision: string | null): Promise<unknown>;
  upload(file: File): Promise<Datasource>;
  remove(id: string): Promise<unknown>;
  hasToken(): boolean;
  setToken(t: string): void;
}

export interface MemoryApi {
  list(query: string): Promise<MemoryPage>;
  get(id: string): Promise<unknown>;
  approve(id: string): Promise<unknown>;
  reject(id: string): Promise<unknown>;
  edit(id: string, content: string): Promise<unknown>;
  remove(id: string): Promise<unknown>;
  hasToken(): boolean;
  setToken(t: string): void;
}

export interface DemoFixture {
  id: string;
  title: string;
  objective: string;
  description: string;
  tags: string[];
  note?: string | null;
  outcome?: string | null;
  event_count: number;
  duration_ms: number;
  has_clarification: boolean;
}
export type ReplaySpeed = "1x" | "4x" | "instant";

export interface DemoApi {
  catalog(): Promise<{ fixtures: DemoFixture[] }>;
  start(fixtureId: string, speed: ReplaySpeed): Promise<RunAccepted>;
  pause(runId: string): Promise<unknown>;
  resume(runId: string): Promise<unknown>;
}

export interface Client {
  kind: "live" | "mock";
  label: string;
  datasources?: DatasourceApi;
  memory?: MemoryApi;
  demo?: DemoApi;
  createRun(objective: string, options?: RunOptions): Promise<RunAccepted>;
  getRun(id: string): Promise<RunView>;
  cancel(id: string): Promise<CancelResponse>;
  answer(id: string, answer: string): Promise<CancelResponse>;
  resume(id: string): Promise<CancelResponse>;
  agents(id: string): Promise<Agent[]>;
  artifacts(id: string): Promise<ArtifactSummary[]>;
  artifact(id: string, artifactId: string): Promise<ArtifactDetail>;
  subscribe(id: string, opts: SubscribeOptions): Subscription;
}

export class ApiError extends Error {
  code: string;
  status: number;
  constructor(message: string, { code = "error", status = 0 }: { code?: string; status?: number } = {}) {
    super(message);
    this.name = "ApiError";
    this.code = code;
    this.status = status;
  }
}
