import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { describe, expect, test, vi } from "vitest";
import { App } from "../app/App";
import type { Loose } from "../lib/loose";
import { fakeClient } from "../test/fakeClient";

const ds = (over: Loose = {}) => ({ id: "ds1", name: "sales.csv", tables: [{ name: "sales", rows: 1200 }], ...over });
function withSources(list: Loose, extra: Loose = {}) {
  const fake = fakeClient();
  fake.client.datasources = { list: vi.fn(list), connectLive: vi.fn(async () => ds({ id: "live1", name: "warehouse" })), relationships: vi.fn(async () => ({ items: [] })), decide: vi.fn(), upload: vi.fn(async () => ds()), remove: vi.fn(async () => ({})), hasToken: () => false, setToken: vi.fn(), ...extra } as Loose;
  return fake;
}

describe("data source picker", () => {
  test("is hidden when the server has the feature off (404)", async () => {
    const fake = withSources(async () => { throw Object.assign(new Error("nf"), { status: 404 }); });
    render(<App search="" client={fake.client} />);
    await screen.findByLabelText("Objective");
    await waitFor(() => expect(fake.client.datasources!.list).toHaveBeenCalled());
    expect(screen.queryByLabelText("Data source")).toBeNull();
  });

  test("a selected source goes into the run options as datasource_id", async () => {
    const fake = withSources(async () => ({ items: [ds()], live_enabled: false }));
    render(<App search="" client={fake.client} />);
    const select = await screen.findByLabelText("Data source");
    fireEvent.change(select, { target: { value: "ds1" } });
    expect(await screen.findByText(/sales \(1,200 rows\)/)).toBeInTheDocument();
    fireEvent.change(screen.getByLabelText("Objective"), { target: { value: "q" } });
    fireEvent.click(screen.getByRole("button", { name: /Start run/ }));
    await waitFor(() => expect(fake.client.createRun).toHaveBeenCalledWith("q", { datasource_id: "ds1" }));
  });

  test("upload adds and selects the new source", async () => {
    const fake = withSources(async () => ({ items: [], live_enabled: false }));
    const { container } = render(<App search="" client={fake.client} />);
    await screen.findByLabelText("Data source");
    const input = container.querySelector<HTMLInputElement>("#source-file")!;
    const file = new File(["a,b\n1,2"], "sales.csv", { type: "text/csv" });
    fireEvent.change(input, { target: { files: [file] } });
    await waitFor(() => expect(fake.client.datasources!.upload).toHaveBeenCalledWith(file));
    await waitFor(() => expect((screen.getByLabelText("Data source") as HTMLSelectElement).value).toBe("ds1"));
  });

  test("403 asks for the token and unlocks with it", async () => {
    let unlocked = false;
    const fake = withSources(async () => { if (!unlocked) throw Object.assign(new Error("forbidden"), { status: 403 }); return { items: [ds()] }; }, { setToken: vi.fn(() => { unlocked = true; }) });
    render(<App search="" client={fake.client} />);
    fireEvent.change(await screen.findByLabelText("Objective"), { target: { value: "Draft" } });
    fireEvent.change(await screen.findByLabelText("Data source token"), { target: { value: " tok " } });
    fireEvent.click(screen.getByRole("button", { name: "Unlock" }));
    await waitFor(() => expect(fake.client.datasources!.setToken).toHaveBeenCalledWith("tok"));
    await waitFor(() => expect((screen.getByLabelText("Data source") as HTMLSelectElement).disabled).toBe(false));
    expect(screen.queryByLabelText("Data source token")).toBeNull();
    expect(fake.client.createRun).not.toHaveBeenCalled();
  });

  test("live database form appears only when the server enables it", async () => {
    const off = withSources(async () => ({ items: [], live_enabled: false }));
    const first = render(<App search="" client={off.client} />);
    await screen.findByLabelText("Data source");
    expect(screen.queryByText("Connect a database")).toBeNull();
    first.unmount();
    const on = withSources(async () => ({ items: [], live_enabled: true }));
    render(<App search="" client={on.client} />);
    expect(await screen.findByText("Connect a database")).toBeInTheDocument();
  });
});
