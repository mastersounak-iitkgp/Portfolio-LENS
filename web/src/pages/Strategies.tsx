import { useMemo } from "react";
import { qs, useApi } from "../api";
import { ScatterMap, TimeChart } from "../components/charts";
import { Col, DataTable, Disclosure, ErrorBox, Loading, Md, Panel } from "../components/ui";
import { inr, num, pct, tone } from "../format";
import { usePalette, useSettings } from "../settings";

type Row = { key: string; name: string; idea: string; vol: number | null; test: number | null; test_dd: number | null;
  past: number | null; income: number; largest: number; n: number; notes: string[] };
type Resp = {
  total: number; profile: string; profile_desc: string;
  recommended: { key: string; name: string; idea: string; reasons: string[] };
  rows: Row[]; curves: { name: string; key: string; points: { d: string; v: number }[] }[];
  test_days: number; bond_move_pp: number;
};

export default function Strategies() {
  const { source, slab, profile } = useSettings();
  const c = usePalette();
  const { data, error, loading, reload } = useApi<Resp>(`/api/strategies${qs({ source, slab, profile })}`);

  const curveRows = useMemo(() => {
    if (!data) return [];
    const m = new Map<string, Record<string, number | string>>();
    for (const cv of data.curves) for (const p of cv.points) {
      const r = m.get(p.d) ?? { d: p.d };
      r[cv.key] = p.v;
      m.set(p.d, r);
    }
    return [...m.values()].sort((a, b) => String(a.d).localeCompare(String(b.d)));
  }, [data]);

  if (error) return <ErrorBox error={error} onRetry={reload} />;
  if (loading || !data) return <Loading text="Back-testing strategies" />;

  const rec = data.recommended;
  const cols: Col<Row>[] = [
    { key: "name", label: "Strategy", sticky: true, render: (r) => <span className={r.key === rec.key ? "strong" : ""}>{r.name}{r.key === rec.key && <span className="badge blue" style={{ marginLeft: 8 }}>Suggested</span>}</span> },
    { key: "idea", label: "What it means", wrap: true, render: (r) => <span className="small muted">{r.idea}</span> },
    { key: "vol", label: "Risk ±%/yr", num: true, sort: (r) => r.vol, title: "Expected yearly swing of the whole mix", render: (r) => num(r.vol, 1) },
    { key: "test", label: "6-mo test", num: true, sort: (r) => r.test, title: "Out-of-sample: picks made with data before this period", render: (r) => <span className={tone(r.test)}>{r.test === null ? "n/a" : pct(r.test)}</span> },
    { key: "dd", label: "Worst dip", num: true, sort: (r) => r.test_dd, render: (r) => pct(r.test_dd, 1, false) },
    { key: "past", label: "Past year (hindsight)", num: true, sort: (r) => r.past, title: "Includes the period used to pick stocks; flatters picking strategies", render: (r) => <span className="muted">{pct(r.past)}</span> },
    { key: "inc", label: "Bond return/yr", num: true, title: "Bond amount × yield to maturity (tax-free, locked in if held to maturity)", sort: (r) => r.income, render: (r) => inr(r.income) },
    { key: "lg", label: "Largest position", num: true, sort: (r) => r.largest, render: (r) => `${r.largest.toFixed(0)}%` },
    { key: "n", label: "Positions", num: true, sort: (r) => r.n, render: (r) => r.n },
  ];
  const palette = [c.blue, c.orange, c.teal];

  return (
    <div className="stack">
      <div className="page-head">
        <div>
          <h1>Strategies</h1>
          <p>Six ways to hold the same {inr(data.total)}, compared on risk, locked-in tax-free bond return and an honest out-of-sample test. Risk appetite: <span className="strong">{data.profile}</span> ({data.profile_desc}). Change it in Settings.</p>
        </div>
      </div>

      <Panel accent="blue" title="Suggested for you">
        <div className="strong" style={{ fontSize: 16 }}>{rec.name}</div>
        <p className="muted" style={{ margin: "4px 0 10px" }}>{rec.idea}</p>
        <Md>{rec.reasons.map((r) => `- ${r}`).join("\n")}</Md>
      </Panel>

      <Panel title="All strategies" flush>
        <DataTable cols={cols} rows={data.rows} rowKey={(r) => r.key} rowClass={(r) => (r.key === rec.key ? "you" : "")} />
      </Panel>

      <div className="grid g-wide">
        <Panel title={`Out-of-sample test · ₹100 at the start of the last ${data.test_days} trading days`}>
          <TimeChart data={curveRows} series={data.curves.map((cv, i) => ({ key: cv.key, name: cv.name, color: palette[i % 3], width: 2 }))} refY={[{ y: 100 }]} height={320} />
        </Panel>
        <Panel title="Risk vs locked-in tax-free bond return">
          <ScatterMap
            groups={[
              { name: "Strategies", color: c.blue, size: 5, points: data.rows.filter((r) => r.key !== rec.key && r.vol !== null).map((r) => ({ x: r.vol!, y: r.income, label: r.name })) },
              { name: "Suggested", color: c.orange, size: 7, shape: "diamond", points: data.rows.filter((r) => r.key === rec.key && r.vol !== null).map((r) => ({ x: r.vol!, y: r.income, label: r.name })) },
            ]}
            xLabel="Risk ±% a year" yLabel="₹ a year" height={320}
            yFormat={(v) => (v >= 1000 ? `${(v / 1000).toFixed(0)}k` : v.toFixed(0))}
          />
        </Panel>
      </div>

      {data.rows.some((r) => r.notes.length) && (
        <div className="small muted stack" style={{ gap: 4 }}>
          {data.rows.filter((r) => r.notes.length).map((r) => <p key={r.key}><span className="strong">{r.name}:</span> {r.notes.join(" ")}</p>)}
        </div>
      )}

      <Disclosure title="How strategies are tested">
        <ul className="small muted" style={{ margin: 0, paddingLeft: 18, display: "grid", gap: 5 }}>
          <li>The last year of prices is split: the first part is used only to choose stocks; the last {data.test_days} trading days (about 6 months) are used only to measure results. A strategy never sees the period it is judged on.</li>
          <li>Past year (hindsight) is shown for contrast: stock-picking strategies look much better on it. That is the hindsight effect this test avoids.</li>
          <li>Risk is the expected yearly swing of the whole mix, from how the stocks moved together over the past year.</li>
          <li>Bonds earn their sourced yield; price risk is duration × an assumed {data.bond_move_pp} pp move in market yields (stated assumption).</li>
          <li>Your risk appetite sets a band of acceptable risk; within it, the best out-of-sample result wins.</li>
          <li>Not modelled: brokerage, taxes on selling, bond liquidity. One test period is a sanity check, not proof.</li>
        </ul>
      </Disclosure>
    </div>
  );
}
