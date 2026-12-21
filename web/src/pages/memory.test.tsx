import { fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { describe, expect, test, vi } from "vitest";
import { App } from "../app/App";
import { createClient } from "../api/client";
import type { MemoryItem } from "../lib/memory";
import type { Loose } from "../lib/loose";
import { fakeClient } from "../test/fakeClient";

const item = (over: Partial<MemoryItem> = {}): MemoryItem => ({ id: "m1", key: "orders.status", kind: "data_quirk", content: "status is lower case", status: "candidate", version: 1, confidence: 0.8, hit_count: 3, source_run_id: "run_src", source_agent_run_id: "ar_1", evidence: [{ kind: "finding", id: "f1", run_id: "run_src" }], ...over });
const page = (items: MemoryItem[], total = items.length, offset = 0) => ({ items, total, limit: 50, offset });

function memoryClient(items: MemoryItem[], over: Loose = {}) {
  const fake = fakeClient();
  const memory = {
    list: vi.fn(async () => page(items)),
    get: vi.fn(), approve: vi.fn(async () => ({})), reject: vi.fn(async () => ({})), edit: vi.fn(async () => ({})), remove: vi.fn(async () => ({})),
    hasToken: vi.fn(() => false), setToken: vi.fn(), ...over,
  };
  fake.client.memory = memory as Loose;
  return { fake, memory };
}
const open = (client: ReturnType<typeof fakeClient>["client"], hash = "#/memory") => { window.location.hash = hash; return render(<App search="" client={client} />); };

describe("memory review page", () => {
  test("lists memories with status, provenance link and counts", async () => {
    const { fake } = memoryClient([item(), item({ id: "m2", key: "tz", status: "approved", source_run_id: null })]);
    open(fake.client);
    const card = (await screen.findByText("orders.status")).closest("li")!;
    expect(card).toHaveTextContent("status is lower case");
    expect(card).toHaveTextContent("Candidate");
    expect(card).toHaveTextContent("data quirk · v1 · confidence 0.80 · used 3×");
    expect(within(card).getByRole("link", { name: "run run_src" })).toHaveAttribute("href", "#/run/run_src");
    expect(card).toHaveTextContent("1 evidence ref");
    expect(screen.getByText("2 memories")).toBeInTheDocument();
  });

  test("status filter and search reach the API query", async () => {
    const { fake, memory } = memoryClient([item()]);
    open(fake.client);
    await screen.findByText("orders.status");
    fireEvent.change(screen.getByLabelText("Statuses"), { target: { value: "stale" } });
    await waitFor(() => expect(memory.list).toHaveBeenLastCalledWith("status=stale&limit=50&offset=0"));
    fireEvent.change(screen.getByLabelText("Search memories"), { target: { value: "rev" } });
    fireEvent.click(screen.getByRole("button", { name: "Search" }));
    await waitFor(() => expect(memory.list).toHaveBeenLastCalledWith("status=stale&text=rev&limit=50&offset=0"));
  });

  test("actions follow the status: candidate can approve/reject/edit, approved only edit, all can delete", async () => {
    const { fake } = memoryClient([item(), item({ id: "m2", key: "b", status: "approved" }), item({ id: "m3", key: "c", status: "rejected" }), item({ id: "m4", key: "d", status: "stale" })]);
    open(fake.client);
    await screen.findByText("orders.status");
    const names = (key: string): string[] => within(screen.getByText(key).closest("li")!).getAllByRole("button").map((b) => b.textContent ?? "");
    expect(names("orders.status")).toEqual(["Approve", "Reject", "Edit", "Delete"]);
    expect(names("b")).toEqual(["Edit", "Delete"]);
    expect(names("c")).toEqual(["Delete"]);
    expect(names("d")).toEqual(["Re-approve", "Reject", "Delete"]);
  });

  test("approve, reject, edit and delete call the API and reload; delete asks first", async () => {
    const { fake, memory } = memoryClient([item()]);
    open(fake.client);
    await screen.findByText("orders.status");
    const card = () => screen.getByText("orders.status").closest("li")!;
    fireEvent.click(within(card()).getByRole("button", { name: "Approve" }));
    await waitFor(() => expect(memory.approve).toHaveBeenCalledWith("m1"));
    fireEvent.click(within(card()).getByRole("button", { name: "Reject" }));
    await waitFor(() => expect(memory.reject).toHaveBeenCalledWith("m1"));
    fireEvent.click(within(card()).getByRole("button", { name: "Edit" }));
    fireEvent.change(within(card()).getByLabelText("Edit orders.status"), { target: { value: "  new text " } });
    fireEvent.click(within(card()).getByRole("button", { name: "Save" }));
    await waitFor(() => expect(memory.edit).toHaveBeenCalledWith("m1", "new text"));
    const calls = memory.list.mock.calls.length;
    const confirm = vi.spyOn(window, "confirm").mockReturnValueOnce(false).mockReturnValueOnce(true);
    fireEvent.click(within(card()).getByRole("button", { name: "Delete" }));
    expect(memory.remove).not.toHaveBeenCalled();
    fireEvent.click(within(card()).getByRole("button", { name: "Delete" }));
    await waitFor(() => expect(memory.remove).toHaveBeenCalledWith("m1"));
    expect(confirm).toHaveBeenCalledTimes(2);
    await waitFor(() => expect(memory.list.mock.calls.length).toBeGreaterThan(calls));
  });

  test("an API refusal is shown in words", async () => {
    const { fake } = memoryClient([item()], { approve: vi.fn(async () => { throw Object.assign(new Error("x"), { code: "illegal_transition" }); }) });
    open(fake.client);
    await screen.findByText("orders.status");
    fireEvent.click(screen.getByRole("button", { name: "Approve" }));
    expect(await screen.findByRole("alert")).toHaveTextContent("That change is not allowed for this memory's status.");
  });

  test.each([["memory_admin_disabled", /MEMORY_ADMIN_TOKEN is unset/], ["demo_replay_only", /read-only replay demo/], ["memory_unavailable", /No memory store/]])("%s shows the unavailable state", async (code, text) => {
    const { fake } = memoryClient([], { list: vi.fn(async () => { throw Object.assign(new Error("off"), { code }); }) });
    open(fake.client);
    expect(await screen.findByText("Memory review is unavailable")).toBeInTheDocument();
    expect(screen.getByText(text)).toBeInTheDocument();
  });

  test("a rejected token is reported and entering a token reloads with it", async () => {
    let allowed = false;
    const list = vi.fn(async () => { if (!allowed) throw Object.assign(new Error("401"), { code: "unauthorized" }); return page([item()]); });
    const setToken = vi.fn(() => { allowed = true; });
    const { fake } = memoryClient([], { list, setToken });
    open(fake.client);
    expect(await screen.findByRole("alert")).toHaveTextContent("That admin token was not accepted.");
    fireEvent.change(screen.getByLabelText("Memory admin token"), { target: { value: " tok " } });
    fireEvent.click(screen.getByRole("button", { name: "Unlock" }));
    await screen.findByText("orders.status");
    expect(setToken).toHaveBeenCalledWith("tok");
    expect((screen.getByLabelText("Memory admin token") as HTMLInputElement).value).toBe(""); // not kept in the field
  });

  test("the token travels as X-Memory-Admin-Token through the real client", async () => {
    const seen: Array<Record<string, string>> = [];
    vi.stubGlobal("fetch", vi.fn(async (_u: string, init: RequestInit) => { seen.push(init.headers as Record<string, string>); return new Response(JSON.stringify(page([item()])), { status: 200 }); }));
    const client = createClient({ base: "http://api.test" });
    window.location.hash = "#/memory";
    render(<App search="" client={client} />);
    await screen.findByText("orders.status");
    fireEvent.change(screen.getByLabelText("Memory admin token"), { target: { value: "tok" } });
    fireEvent.click(screen.getByRole("button", { name: "Unlock" }));
    await waitFor(() => expect(seen.at(-1)?.["X-Memory-Admin-Token"]).toBe("tok"));
    expect(seen[0]["X-Memory-Admin-Token"]).toBeUndefined();
    vi.unstubAllGlobals();
  });

  test("next page continues from the offset", async () => {
    const list = vi.fn(async (q: string) => (q.includes("offset=50") ? { items: [item({ id: "m9", key: "second.page" })], total: 51, limit: 50, offset: 50 } : { items: [item()], total: 51, limit: 50, offset: 0 }));
    const { fake } = memoryClient([], { list });
    open(fake.client);
    await screen.findByText("orders.status");
    fireEvent.click(screen.getByRole("button", { name: "Next page" }));
    expect(await screen.findByText("second.page")).toBeInTheDocument();
  });

  test("#/memory/<id> highlights that memory", async () => {
    const { fake } = memoryClient([item(), item({ id: "m2", key: "other" })]);
    open(fake.client, "#/memory/m2");
    const li = (await screen.findByText("other")).closest("li")!;
    expect(li.className).toContain("is-hit");
    expect(screen.getByText("orders.status").closest("li")!.className).not.toContain("is-hit");
  });

  test("the mock backend has no memory store and says so", async () => {
    window.location.hash = "#/memory";
    render(<App search="?mock=1" />);
    expect(await screen.findByText("Memory review is unavailable")).toBeInTheDocument();
  });

  test("hostile memory text is text", async () => {
    const evil = "<img src=x onerror=alert(1)>";
    const { fake } = memoryClient([item({ key: evil, content: evil, status_reason: evil })]);
    const { container } = open(fake.client);
    await screen.findByText(evil, { selector: "b" });
    expect(container.querySelector("img")).toBeNull();
  });
});
