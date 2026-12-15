"use client";

import { useEffect, useMemo, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { Background, Controls, ReactFlow, type Edge, type Node } from "@xyflow/react";
import "@xyflow/react/dist/style.css";
import { api, type WorkflowEvent } from "@/lib/api";
import { useLang } from "@/components/lang";
import { Badge, Card, Empty, ErrorNote, Row, Skeleton } from "@/components/ui";

function graphFrom(events: WorkflowEvent[]): { nodes: Node[]; edges: Edge[] } {
  const nodes: Node[] = events.map((event, index) => ({
    id: `stage-${event.sequence}`,
    position: { x: 0, y: index * 90 },
    data: {
      label: `${event.stage} · ${event.status} · ${event.duration_ms?.toFixed(0) ?? "?"} ms`,
    },
    style: {
      width: 300,
      fontSize: 12,
      borderRadius: 10,
      border: `1px solid ${event.status === "succeeded" ? "#0f9d7655" : event.status === "failed" ? "#b4231855" : "#e6e8ec"}`,
      background: "#ffffff",
      color: "#14181f",
    },
  }));
  const edges: Edge[] = events.slice(1).map((event, index) => ({
    id: `edge-${index}`,
    source: `stage-${events[index].sequence}`,
    target: `stage-${event.sequence}`,
    animated: false,
  }));
  return { nodes, edges };
}

export default function WorkflowPage() {
  const { t } = useLang();
  const [selected, setSelected] = useState<string | null>(null);
  const runs = useQuery({ queryKey: ["runs"], queryFn: api.runs });
  const detail = useQuery({
    queryKey: ["run", selected],
    queryFn: () => api.run(selected as string),
    enabled: Boolean(selected),
  });
  const graph = useMemo(() => graphFrom(detail.data?.events ?? []), [detail.data]);

  // open the newest run automatically, so the inspector shows a real execution on arrival
  useEffect(() => {
    if (!selected && runs.data && runs.data.length > 0) setSelected(runs.data[0].id);
  }, [runs.data, selected]);

  if (runs.isLoading) return <Skeleton lines={5} />;
  if (runs.isError) return <ErrorNote message={(runs.error as Error).message} />;

  return (
    <div className="space-y-6">
      <Card>
        <h1 className="mb-3 text-lg font-semibold">{t.workflow}</h1>
        {runs.data && runs.data.length === 0 ? <Empty>{t.empty}</Empty> : null}
        <ul className="divide-y divide-[var(--line)]">
          {runs.data?.map((run) => (
            <li key={run.id}>
              <button onClick={() => setSelected(run.id)} className="flex w-full flex-wrap items-center gap-3 py-3 text-start">
                <Badge tone={run.status === "completed" ? "good" : run.status === "refused" ? "warn" : "bad"}>{run.status}</Badge>
                <span className="text-sm" dir="auto">{run.query}</span>
                <span className="text-xs text-[var(--muted)]" dir="ltr">
                  {run.duration_ms?.toFixed(0) ?? "?"} ms
                </span>
              </button>
            </li>
          ))}
        </ul>
      </Card>

      {detail.data ? (
        <div className="grid gap-4 lg:grid-cols-[1fr_320px]">
          <Card className="h-[520px] p-0">
            <ReactFlow nodes={graph.nodes} edges={graph.edges} fitView proOptions={{ hideAttribution: true }}>
              <Background color="#e6e8ec" gap={16} />
              <Controls showInteractive={false} />
            </ReactFlow>
          </Card>
          <Card>
            <h2 className="mb-2 text-sm font-semibold">{t.run}</h2>
            <Row label={t.query} value={<span className="text-xs" dir="auto">{detail.data.run.query}</span>} />
            <Row label={t.status} value={detail.data.run.status} />
            <Row label={t.duration} value={<span dir="ltr">{detail.data.run.duration_ms?.toFixed(0) ?? "?"} ms</span>} />
            <div className="mt-3 space-y-2">
              {detail.data.events.map((event) => (
                <div key={event.sequence} className="rounded-md border border-[var(--line)] p-2 text-xs">
                  <div className="flex justify-between">
                    <span>{event.sequence}. {event.stage}</span>
                    <span className="text-[var(--muted)]" dir="ltr">{event.duration_ms?.toFixed(0) ?? "?"} ms</span>
                  </div>
                </div>
              ))}
            </div>
          </Card>
        </div>
      ) : null}
    </div>
  );
}
