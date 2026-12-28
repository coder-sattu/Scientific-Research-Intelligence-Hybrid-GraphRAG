import { useEffect, useRef } from "react";
import cytoscape, { type Core, type ElementDefinition } from "cytoscape";

export const LABEL_COLORS: Record<string, string> = {
  Paper: "#0f766e", Sample: "#0284c7", Catalyst: "#2563eb", Material: "#7c3aed", CrystalPhase: "#c026d3",
  SynthesisMethod: "#ea580c", Morphology: "#d97706", DopingStrategy: "#dc2626", Component: "#65a30d",
  Measurement: "#475569", ExperimentalCondition: "#0891b2", ResearchFinding: "#9333ea", Evidence: "#94a3b8",
  ResearchTopic: "#16a34a", ChemicalCompound: "#a16207",
};

export function GraphCanvas({ elements, onSelect, onExpand, selected }: {
  elements: ElementDefinition[]; onSelect: (id: string) => void; onExpand: (id: string) => void; selected?: string;
}) {
  const ref = useRef<HTMLDivElement>(null);
  const cy = useRef<Core | null>(null);
  const handlers = useRef({ onSelect, onExpand });
  handlers.current = { onSelect, onExpand };

  useEffect(() => {
    if (!ref.current) return;
    cy.current = cytoscape({
      container: ref.current,
      wheelSensitivity: 0.25,
      style: [
        { selector: "node", style: { "background-color": "data(color)", label: "data(short)", "font-size": 9, color: "#334155", "text-valign": "bottom", "text-margin-y": 3, width: 18, height: 18, "text-wrap": "ellipsis", "text-max-width": "110px" } },
        { selector: "node[kind = 'Paper']", style: { shape: "round-rectangle", width: 26, height: 20 } },
        { selector: "node:selected", style: { "border-width": 3, "border-color": "#f59e0b" } },
        { selector: "edge", style: { width: 1, "line-color": "#cbd5e1", "target-arrow-color": "#cbd5e1", "target-arrow-shape": "triangle", "curve-style": "bezier", label: "data(type)", "font-size": 6, color: "#94a3b8", "text-rotation": "autorotate" } },
      ],
    });
    cy.current.on("tap", "node", (e) => handlers.current.onSelect(e.target.id()));
    cy.current.on("dbltap", "node", (e) => handlers.current.onExpand(e.target.id()));
    return () => cy.current?.destroy();
  }, []);

  useEffect(() => {
    const c = cy.current;
    if (!c) return;
    const known = new Set(c.elements().map((e) => e.id()));
    const fresh = elements.filter((e) => !known.has(String(e.data.id)));
    if (fresh.length) {
      c.add(fresh);
      c.layout({ name: "cose", animate: false, nodeRepulsion: () => 9000, idealEdgeLength: () => 90, fit: true, padding: 30 } as any).run();
    }
    if (!elements.length) c.elements().remove();
  }, [elements]);

  useEffect(() => {
    const c = cy.current;
    if (!c || !selected) return;
    c.nodes().unselect();
    c.getElementById(selected).select();
  }, [selected]);

  return <div ref={ref} className="h-full w-full" data-testid="graph-canvas" />;
}
