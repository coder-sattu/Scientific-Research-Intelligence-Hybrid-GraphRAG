import { NavLink, Outlet } from "react-router-dom";
import { BarChart3, Beaker, Cpu, Database, FileText, FlaskConical, LayoutDashboard, MessageSquare, Moon, Network, Sun } from "lucide-react";
import { useHardware } from "../hooks/queries";
import { useTheme } from "../context/ThemeContext";
import { DeviceIndicator } from "../components/HardwareStatus";

const NAV = [
  { to: "/", label: "Dashboard", icon: LayoutDashboard },
  { to: "/chat", label: "Research Chat", icon: MessageSquare },
  { to: "/papers", label: "Research Papers", icon: FileText },
  { to: "/graph", label: "Knowledge Graph", icon: Network },
  { to: "/compare", label: "Comparison", icon: BarChart3 },
  { to: "/ingestion", label: "Ingestion", icon: Database },
  { to: "/evaluation", label: "Evaluation", icon: Beaker },
  { to: "/hardware", label: "System Hardware", icon: Cpu },
];

export default function AppLayout() {
  const { data: hw } = useHardware(10000);
  const { theme, toggle } = useTheme();
  return (
    <div className="flex h-full">
      <aside className="hidden w-60 shrink-0 flex-col border-r border-slate-200 bg-white dark:border-slate-800 dark:bg-slate-900 md:flex">
        <div className="flex items-center gap-2 px-5 py-5">
          <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-accent-700 text-white"><FlaskConical className="h-4 w-4" /></div>
          <div className="leading-tight">
            <div className="text-sm font-semibold text-slate-900 dark:text-white">Research Intelligence</div>
            <div className="text-[11px] text-slate-500">NiS · OER GraphRAG</div>
          </div>
        </div>
        <nav className="flex-1 space-y-0.5 px-3">
          {NAV.map(({ to, label, icon: Icon }) => (
            <NavLink key={to} to={to} end={to === "/"}
              className={({ isActive }) => `flex items-center gap-2.5 rounded-lg px-3 py-2 text-sm ${isActive
                ? "bg-accent-50 font-medium text-accent-800 dark:bg-accent-800/30 dark:text-accent-100"
                : "text-slate-600 hover:bg-slate-50 dark:text-slate-400 dark:hover:bg-slate-800"}`}>
              <Icon className="h-4 w-4" /> {label}
            </NavLink>
          ))}
        </nav>
        <div className="border-t border-slate-100 p-4 text-[11px] text-slate-500 dark:border-slate-800">
          Answers are generated only from the ingested dataset and validated against cited evidence.
        </div>
      </aside>
      <div className="flex min-w-0 flex-1 flex-col">
        <header className="flex h-14 shrink-0 items-center justify-between gap-3 border-b border-slate-200 bg-white/80 px-5 backdrop-blur dark:border-slate-800 dark:bg-slate-900/80">
          <nav className="flex gap-1 overflow-x-auto md:hidden">
            {NAV.map(({ to, icon: Icon, label }) => (
              <NavLink key={to} to={to} end={to === "/"} title={label} className="rounded p-1.5 text-slate-600"><Icon className="h-4 w-4" /></NavLink>
            ))}
          </nav>
          <div className="hidden text-sm text-slate-500 md:block">Scientific Research Intelligence</div>
          <div className="flex items-center gap-2">
            <DeviceIndicator hw={hw} />
            <button className="btn-ghost !px-2" onClick={toggle} aria-label="Toggle dark mode">
              {theme === "dark" ? <Sun className="h-4 w-4" /> : <Moon className="h-4 w-4" />}
            </button>
          </div>
        </header>
        <main className="min-h-0 flex-1 overflow-y-auto">
          <Outlet />
        </main>
      </div>
    </div>
  );
}
