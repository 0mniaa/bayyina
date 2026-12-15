"use client";

import { useQuery } from "@tanstack/react-query";
import { api } from "@/lib/api";
import { useLang } from "@/components/lang";
import { Card, ErrorNote, PageHeader, Row, Skeleton } from "@/components/ui";

export default function SettingsPage() {
  const { t } = useLang();
  const health = useQuery({ queryKey: ["health"], queryFn: api.health });

  if (health.isLoading) return <Skeleton lines={4} />;
  if (health.isError) return <ErrorNote message={(health.error as Error).message} />;

  return (
    <div className="space-y-6">
      <Card>
        <PageHeader title={t.settings} description={t.settingsNote} breadcrumb={[t.app, t.settings]} />
        <Row label="status" value={health.data?.status ?? "unknown"} />
        {Object.entries(health.data?.checks ?? {}).map(([name, value]) => (
          <Row key={name} label={name} value={value} />
        ))}
        <Row label="api base" value="/api (proxied to the FastAPI process)" />
      </Card>
    </div>
  );
}
