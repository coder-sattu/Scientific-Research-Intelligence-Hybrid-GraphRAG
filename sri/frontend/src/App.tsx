import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { BrowserRouter, Route, Routes } from "react-router-dom";
import AppLayout from "./layouts/AppLayout";
import { ThemeProvider } from "./context/ThemeContext";
import Dashboard from "./pages/Dashboard";
import Chat from "./pages/Chat";
import Papers from "./pages/Papers";
import PaperDetailPage from "./pages/PaperDetail";
import GraphExplorer from "./pages/GraphExplorer";
import Comparison from "./pages/Comparison";
import Ingestion from "./pages/Ingestion";
import Evaluation from "./pages/Evaluation";
import Hardware from "./pages/Hardware";

const qc = new QueryClient({ defaultOptions: { queries: { retry: 1, refetchOnWindowFocus: false } } });

export function AppRoutes() {
  return (
    <Routes>
      <Route element={<AppLayout />}>
        <Route index element={<Dashboard />} />
        <Route path="chat" element={<Chat />} />
        <Route path="papers" element={<Papers />} />
        <Route path="papers/:paperId" element={<PaperDetailPage />} />
        <Route path="graph" element={<GraphExplorer />} />
        <Route path="compare" element={<Comparison />} />
        <Route path="ingestion" element={<Ingestion />} />
        <Route path="evaluation" element={<Evaluation />} />
        <Route path="hardware" element={<Hardware />} />
      </Route>
    </Routes>
  );
}

export default function App() {
  return (
    <ThemeProvider>
      <QueryClientProvider client={qc}>
        <BrowserRouter>
          <AppRoutes />
        </BrowserRouter>
      </QueryClientProvider>
    </ThemeProvider>
  );
}
