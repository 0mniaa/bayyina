"use client";

import { useQuery } from "@tanstack/react-query";
import { api } from "@/lib/api";
import { useLang } from "@/components/lang";
import { Card, Empty, ErrorNote, PageHeader, Row, Skeleton } from "@/components/ui";

export default function EvaluationPage() {
  const { t } = useLang();
  const runs = useQuery({ queryKey: ["runs"], queryFn: api.runs });

  if (runs.isLoading) return <Skeleton lines={4} />;
  if (runs.isError) return <ErrorNote message={(runs.error as Error).message} />;

  const data = runs.data ?? [];
  const completed = data.filter((run) => run.status === "completed");
  const refused = data.filter((run) => run.status === "refused");
  const averageMs = completed.length
    ? completed.reduce((total, run) => total + (run.duration_ms ?? 0), 0) / completed.length
    : 0;

  return (
    <div className="space-y-6">
      <Card>
        <PageHeader title={t.evaluation} description={t.evaluationNote} breadcrumb={[t.app, t.evaluation]} />
        {data.length === 0 ? <Empty>{t.empty}</Empty> : (
          <>
            <Row label="runs" value={data.length} />
            <Row label="completed" value={completed.length} />
            <Row label="refused (insufficient evidence)" value={refused.length} />
            <Row label="average run" value={`${averageMs.toFixed(0)} ms`} />
          </>
        )}
      </Card>
    </div>
  );
}
