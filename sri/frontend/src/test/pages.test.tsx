import { describe, expect, it, vi, beforeEach } from "vitest";
import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { MemoryRouter } from "react-router-dom";
import { AppRoutes } from "../App";
import { ThemeProvider } from "../context/ThemeContext";
import { HardwareStatusPanel, DeviceIndicator } from "../components/HardwareStatus";
import { chatResponse, cpuHw, dashboard, fallbackHw, gpuHw } from "./fixtures";

vi.mock("../components/GraphCanvas", () => ({ GraphCanvas: () => <div data-testid="graph-canvas" />, LABEL_COLORS: {} }));

const apiMock = vi.hoisted(() => ({
  hardware: vi.fn(), dashboard: vi.fn(), overview: vi.fn(), papers: vi.fn(), paper: vi.fn(), facets: vi.fn(), history: vi.fn(),
  comparison: vi.fn(), ingestionStatus: vi.fn(), ingestionReport: vi.fn(), ingestionRuns: vi.fn(), evalMetrics: vi.fn(),
  graphStats: vi.fn(), graphSearch: vi.fn(), explore: vi.fn(), namedQueries: vi.fn(), graphQuery: vi.fn(), upload: vi.fn(),
  startIngestion: vi.fn(), runEval: vi.fn(), deleteConversation: vi.fn(),
}));
const streamMock = vi.hoisted(() => vi.fn());
vi.mock("../services/api", () => ({ api: apiMock, chatStream: streamMock, errorMessage: (e: any) => String(e?.message ?? e), setAdminToken: vi.fn(), API_BASE: "" }));

function renderAt(path: string) {
  const qc = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  return render(<ThemeProvider><QueryClientProvider client={qc}><MemoryRouter initialEntries={[path]}><AppRoutes /></MemoryRouter></QueryClientProvider></ThemeProvider>);
}

beforeEach(() => {
  Object.values(apiMock).forEach((f) => f.mockReset());
  apiMock.hardware.mockResolvedValue(cpuHw);
  apiMock.dashboard.mockResolvedValue(dashboard);
  apiMock.overview.mockResolvedValue({ measurements_by_type: { overpotential: 2459 } });
  apiMock.history.mockResolvedValue({ items: [] });
  apiMock.facets.mockResolvedValue({ Material: [{ name: "Ni3S2", papers: 282 }], SynthesisMethod: [], ResearchTopic: [] });
  apiMock.graphStats.mockResolvedValue({ backend: "neo4j", total_nodes: 10, total_relationships: 20 });
  apiMock.namedQueries.mockResolvedValue({ queries: [{ name: "papers_reporting_material", params: ["formula"] }] });
  apiMock.ingestionRuns.mockResolvedValue({ items: [] });
  apiMock.ingestionReport.mockRejectedValue(new Error("none"));
});

describe("hardware display", () => {
  it("shows CPU mode", () => {
    render(<HardwareStatusPanel hw={cpuHw} />);
    expect(screen.getByTestId("active-mode")).toHaveTextContent("Active: CPU");
    expect(screen.queryByText(/GPU requested but running on CPU/)).toBeNull();
  });
  it("shows GPU mode with memory", () => {
    render(<HardwareStatusPanel hw={gpuHw} />);
    expect(screen.getByTestId("active-mode")).toHaveTextContent("Active: GPU");
    expect(screen.getByText("NVIDIA RTX Test")).toBeInTheDocument();
    expect(screen.getByText(/2 \/ 8 GB/)).toBeInTheDocument();
    expect(screen.getByText("on")).toBeInTheDocument();
  });
  it("shows a visible fallback warning", () => {
    render(<HardwareStatusPanel hw={fallbackHw} />);
    expect(screen.getByRole("status")).toHaveTextContent(/GPU requested but running on CPU/);
    render(<DeviceIndicator hw={fallbackHw} />);
    expect(screen.getByText("GPU fallback")).toBeInTheDocument();
  });
});

describe("pages", () => {
  it("dashboard renders stats and hardware", async () => {
    renderAt("/");
    expect(await screen.findByText("413")).toBeInTheDocument();
    expect(screen.getByText("Unique DOIs")).toBeInTheDocument();
    expect(await screen.findByTestId("active-mode")).toHaveTextContent("CPU");
    expect(screen.getByText("What is the overpotential of NiS@CNTs?")).toBeInTheDocument();
  });

  it("research chat streams an answer with citations", async () => {
    streamMock.mockImplementation(async (_q: string, _c: unknown, onStage: (s: any) => void) => {
      onStage({ node: "query_analyzer", label: "Analyzing question", query_type: "numerical_measurement" });
      return chatResponse;
    });
    renderAt("/chat");
    const user = userEvent.setup();
    await user.type(screen.getByLabelText("Question"), "What is the overpotential of NiS@CNTs?");
    await user.click(screen.getByLabelText("Send"));
    expect(await screen.findByText("Verified against evidence")).toBeInTheDocument();
    const cites = screen.getAllByText(/Multi-walled carbon nanotubes/);
    expect(cites.length).toBeGreaterThan(0);
    expect(streamMock).toHaveBeenCalledWith("What is the overpotential of NiS@CNTs?", undefined, expect.any(Function));
  });

  it("chat shows insufficient-evidence warning", async () => {
    streamMock.mockResolvedValue({ ...chatResponse, status: "insufficient_evidence", status_text: "The available research dataset does not contain sufficient evidence to answer this question reliably.", answer_markdown: "The available research dataset does not contain sufficient evidence to answer this question reliably.", citations: [], evidence_coverage: null });
    renderAt("/chat");
    const user = userEvent.setup();
    await user.type(screen.getByLabelText("Question"), "Unknown thing?");
    await user.click(screen.getByLabelText("Send"));
    expect(await screen.findByText("Insufficient evidence", { selector: "div" })).toBeInTheDocument();
  });

  it("paper explorer lists and filters", async () => {
    apiMock.papers.mockResolvedValue({ items: [{ paper_id: "P1", sr_no: "1", excel_row: 2, title: "NiS@CNT paper", doi: "10.1/x", duplicate_doi: true, layout: "standard_ISP", year: 2024, materials: ["NiS"], methods: ["precipitation"], topics: [], n_samples: 4, n_measurements: 8 }], total: 1, page: 1, page_size: 25 });
    renderAt("/papers");
    expect(await screen.findByText("NiS@CNT paper")).toBeInTheDocument();
    expect(screen.getByText("shared DOI")).toBeInTheDocument();
    await userEvent.setup().selectOptions(await screen.findByLabelText("Material"), "Ni3S2");
    await waitFor(() => expect(apiMock.papers).toHaveBeenLastCalledWith(expect.objectContaining({ material: "Ni3S2" })));
  });

  it("graph explorer searches and expands", async () => {
    apiMock.graphSearch.mockResolvedValue({ backend: "neo4j", items: [{ id: "MAT:Ni3S2", label: "Material", name: "Ni3S2" }] });
    apiMock.explore.mockResolvedValue({ backend: "neo4j", node: { id: "MAT:Ni3S2", label: "Material", name: "Ni3S2", props: {} }, edges: [{ type: "MENTIONS_MATERIAL", direction: "in", props: {}, node: { id: "P1", label: "Paper", name: "Paper one", props: {} } }] });
    renderAt("/graph");
    const user = userEvent.setup();
    await user.type(screen.getByLabelText("Search entities"), "Ni3S2");
    const hit = await screen.findByText("Ni3S2", { selector: "span" });
    await user.click(hit.closest("button")!);
    await waitFor(() => expect(apiMock.explore).toHaveBeenCalledWith("MAT:Ni3S2", 30));
    expect(await screen.findByText("Paper one", { exact: false })).toBeInTheDocument();
  });

  it("comparison groups by conditions and warns on mixed iR", async () => {
    apiMock.comparison.mockResolvedValue({
      rows: [{ measurement_id: "M1", paper_id: "P1", title: "T", doi: "d", sample: "NiS@CNTs", value: 330, unit: "mV", current_density: 10, electrolyte: "1 M KOH", ir_compensation: "95% iR-compensated", confidence: 0.75, source_text: "330 mV", excel_row: 2, group: "overpotential | j=10 mA cm-2 | 1 M KOH" }],
      groups: [{ group: "overpotential | j=10 mA cm-2 | 1 M KOH", count: 1, ir_status: { a: 1, b: 2 }, comparable: true, warning: "iR-correction status differs within this group" }],
      total: 1, note: "note",
    });
    renderAt("/compare");
    expect(await screen.findByText("NiS@CNTs")).toBeInTheDocument();
    expect(screen.getByText("Mixed iR correction")).toBeInTheDocument();
  });

  it("ingestion shows progress", async () => {
    apiMock.ingestionStatus.mockResolvedValue({ run_id: "run_1", status: "running", stage: "embedding", progress: { papers_total: 413, stored: 413, extracted: 413, graphed: 200, embed_done: 1000, embed_total: 5911 }, errors: [] });
    renderAt("/ingestion");
    const box = await screen.findByTestId("ingestion-progress");
    expect(await within(box).findByText("embedding")).toBeInTheDocument();
    expect(within(box).getByText("1,000 / 5,911")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /Running/ })).toBeDisabled();
  });

  it("evaluation renders results and unavailable configs", async () => {
    apiMock.evalMetrics.mockResolvedValue({ latest: { run_id: "e", created_at: "", results: { graph_backend: "sqlite_mirror", note: "n", configs: {
      A_bm25: { label: "A. BM25 only", status: "completed", overall: { "recall@5": 0.78, "precision@5": 0.19, mrr: 0.74, latency_ms: 12 }, by_category: { direct_factual: { "recall@5": 1 } } },
      B_vector: { label: "B. Vector RAG only", status: "unavailable", error: "FAISS index is empty", overall: {}, by_category: {} } } } },
      runs: [], llm_usage: [], api_failures: 0, query_latency: [], configs: {}, benchmark_size: 77 });
    renderAt("/evaluation");
    expect(await screen.findByText("A. BM25 only")).toBeInTheDocument();
    expect(screen.getByText("unavailable")).toBeInTheDocument();
    expect(screen.getByText("0.78")).toBeInTheDocument();
  });

  it("hardware page shows status", async () => {
    apiMock.hardware.mockResolvedValue(gpuHw);
    renderAt("/hardware");
    expect(await screen.findByTestId("active-mode")).toHaveTextContent("GPU");
  });
});
