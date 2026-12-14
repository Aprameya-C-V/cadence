import React, { useEffect, useState } from "react";
import { Download } from "lucide-react";
import { base, type EventRow } from "./audio";

type Row = Record<string, unknown>;

const median = (values: number[]) => {
  if (!values.length) return null;
  const sorted = [...values].sort((a, b) => a - b);
  return sorted[Math.floor((sorted.length - 1) / 2)];
};

/** Stage timings for this session, derived only from the events received. */
export function Performance({ events }: { events: EventRow[] }) {
  const of = (type: string) => events.filter((e) => e.type === type);
  const ms = (type: string) =>
    median(of(type).flatMap((e) => (e.ms == null ? [] : [e.ms])));
  const firstAudio: number[] = [];
  let asked: number | null = null;
  for (const e of events) {
    if (e.type === "user") asked = e.at;
    if (e.type === "audio" && asked !== null) {
      firstAudio.push(e.at - asked);
      asked = null;
    }
  }
  const show = (v: number | null) => (v === null ? "–" : Math.round(v) + " ms");
  const stats: [string, string][] = [
    ["Silence before commit", show(ms("endpoint"))],
    ["Model", show(ms("agent"))],
    ["Synthesis", show(ms("audio"))],
    ["Turn to first audio", show(median(firstAudio))],
    ["Interruptions", String(of("interrupt").length)],
    [
      "Drafts reused / dropped",
      of("accepted").length + " / " + of("discarded").length,
    ],
  ];
  return (
    <div className="stats" aria-label="Session performance, medians">
      {stats.map(([name, value]) => (
        <div key={name}>
          <small>{name}</small>
          <strong>{value}</strong>
        </div>
      ))}
    </div>
  );
}

function save(name: string, type: string, content: string) {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([content], { type }));
  a.download = name;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
}

function Table({ title, name, rows }: { title: string; name: string; rows: Row[] }) {
  if (!rows.length) return null;
  const columns = [...new Set(rows.flatMap((r) => Object.keys(r)))];
  const text = (v: unknown) => (v === undefined || v === null ? "–" : String(v));
  const csv = [columns, ...rows.map((r) => columns.map((c) => text(r[c])))]
    .map((line) =>
      line.map((v) => '"' + v.replace(/"/g, '""') + '"').join(","),
    )
    .join("\n");
  return (
    <>
      <h3>
        {title}
        <button onClick={() => save(name + ".csv", "text/csv", csv)}>
          <Download />
          CSV
        </button>
        <button
          onClick={() =>
            save(name + ".json", "application/json", JSON.stringify(rows, null, 2))
          }
        >
          JSON
        </button>
      </h3>
      <div className="scroll">
        <table>
          <thead>
            <tr>
              {columns.map((c) => (
                <th key={c}>{c.replace(/_/g, " ")}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {rows.map((r, i) => (
              <tr
                key={i}
                className={String(r[columns[0]]).startsWith("Cadence") ? "ours" : ""}
              >
                {columns.map((c) => (
                  <td key={c}>{text(r[c])}</td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </>
  );
}

const named = (label: string, object: Record<string, Row> = {}) =>
  Object.entries(object).map(([key, value]) => ({ [label]: key, ...value }));

export function Benchmarks() {
  const [data, setData] = useState<any>(null),
    [failed, setFailed] = useState(false);
  useEffect(() => {
    fetch(base + "/benchmarks")
      .then((r) => r.json())
      .then(setData)
      .catch(() => setFailed(true));
  }, []);
  if (failed) return <div className="results">Runtime unavailable.</div>;
  if (!data) return <div className="results">Loading saved results.</div>;
  return (
    <div className="results">
      <p>
        Saved runs from this repository. “Cadence learned” was fitted on the
        EOT-Bench turns and scored out of fold, so it is not a leaderboard entry.
      </p>
      <Table
        title="EOT-Bench English: end-of-turn detection"
        name="eot-bench"
        rows={data.eot ?? []}
      />
      <Table
        title="Turn taking"
        name="turn-taking"
        rows={named("strategy", data.runtime?.turn_taking)}
      />
      <Table
        title="End of speech to first audio"
        name="response-latency"
        rows={named("configuration", data.runtime?.response_latency)}
      />
      <Table
        title="Interruptions"
        name="interruptions"
        rows={data.runtime ? [data.runtime.interruption] : []}
      />
      <Table
        title="Concurrent sessions"
        name="concurrency"
        rows={named(
          "sessions",
          Object.fromEntries(
            Object.entries(data.runtime?.concurrency ?? {}).filter(
              ([key]) => key !== "peak_rss_mb",
            ),
          ) as Record<string, Row>,
        )}
      />
    </div>
  );
}
