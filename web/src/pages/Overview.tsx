import { useState } from "react";
import { forget, post, qs, useApi } from "../api";
import { HBar, TimeChart } from "../components/charts";
import { Alert, Col, DataTable, ErrorBox, Loading, Panel, ScoreBar, Signal } from "../components/ui";
import { inr, num, pct, signed, tone } from "../format";
import { go, href } from "../router";
import { usePalette, useSettings } from "../settings";
import type { HoldingRow, Meta, PortfolioResp } from "../types";

export default function Overview() {
  const { source, slab } = useSettings();
  const c = usePalette();
  const url = `/api/portfolio${qs({ source })}`;
  const { data, error, loading, reload } = useApi<PortfolioResp>(url);
  const { data: meta } = useApi<Meta>("/api/meta");
  const [prog, setProg] = useState<{ n: number; of: number; sym: string } | null>(null);
  const [errs, setErrs] = useState<string[]>([]);

  const askAll = async () => {
    if (!data) return;
    const syms = data.rows.map((r) => r.symbol);
    const bad: string[] = [];
    for (let i = 0; i < syms.length; i++) {
      setProg({ n: i, of: syms.length, sym: syms[i] });
      try {
        const r = await post<{ error: string | null }>(`/api/ai-opinion/${syms[i]}${qs({ source, slab })}`);
        if (r.error) bad.push(`${syms[i]}: ${r.error}`);
      } catch (e) {
        bad.push(`${syms[i]}: ${(e as Error).message}`);
      }
    }
    setProg(null);
    setErrs(bad);
    forget("/api/stock/");
    reload();
  };

  if (error) return <ErrorBox error={error} onRetry={reload} />;
  if (loading || !data) return <Loading text="Fetching prices, financials and news, then scoring every source with FinBERT. The first load takes 30-60 seconds." />;

  const g = data.glance;
  const cols: Col<HoldingRow>[] = [
    { key: "symbol", label: "Symbol", sticky: true, sort: (r) => r.symbol,
      render: (r) => (<div><div className="strong">{r.symbol}</div><div className="small muted" style={{ maxWidth: 180, overflow: "hidden", textOverflow: "ellipsis" }}>{r.name}</div></div>) },
    { key: "qty", label: "Qty", num: true, sort: (r) => r.qty, render: (r) => r.qty.toLocaleString("en-IN") },
    { key: "avg", label: "Avg", num: true, sort: (r) => r.avg, render: (r) => num(r.avg, 2) },
    { key: "ltp", label: "LTP", num: true, sort: (r) => r.ltp, render: (r) => num(r.ltp, 2) },
    { key: "day", label: "Day", num: true, sort: (r) => r.day_pct, render: (r) => <span className={tone(r.day_pct)}>{pct(r.day_pct, 2)}</span> },
    { key: "value", label: "Value", num: true, sort: (r) => r.value, render: (r) => inr(r.value) },
    { key: "pnl", label: "P&L", num: true, sort: (r) => r.pnl,
      render: (r) => (<div className={tone(r.pnl)}><div>{(r.pnl > 0 ? "+" : "") + inr(r.pnl)}</div><div className="small">{pct(r.pnl_pct)}</div></div>) },
    { key: "weight", label: "Weight", sort: (r) => r.weight, render: (r) => <div style={{ width: 90 }}><ScoreBar value={r.weight} /></div> },
    { key: "risk", label: "Risk", sort: (r) => r.risk_pct, title: "Yearly price swing (volatility)",
      render: (r) => (<span>{r.risk} <span className="faint small">{num(r.risk_pct, 0)}%</span></span>) },
    { key: "sent", label: "Sentiment", num: true, sort: (r) => r.sentiment, title: "FinBERT over news, filings, results, price and analysts (−1 to +1)",
      render: (r) => <span className={tone(r.sentiment)}>{signed(r.sentiment)}</span> },
    { key: "score", label: "Score", sort: (r) => r.score, title: "0-100 scorecard. 62+ Buy, below 45 Sell", render: (r) => <div style={{ width: 80 }}><ScoreBar value={r.score} /></div> },
    { key: "sc", label: "Scorecard", render: (r) => <Signal action={r.scorecard} /> },
    { key: "ai", label: "AI analyst", render: (r) => (r.ai ? <Signal action={r.ai} /> : <span className="faint small">Not asked</span>) },
    { key: "final", label: "Final", render: (r) => <Signal action={r.final} /> },
    { key: "agree", label: "Basis", render: (r) => <span className="small muted">{r.agreement}</span> },
  ];

  const pnlBars = [...data.rows].sort((a, b) => a.pnl_pct - b.pnl_pct).map((r) => ({ label: r.symbol, value: r.pnl_pct, text: pct(r.pnl_pct) }));

  return (
    <div className="stack">
      <div className="page-head">
        <div>
          <h1>Holdings</h1>
          <p>
            {g.buy} look strong, {g.hold} are mixed and {g.sell} show warning signs. Riskiest holding:{" "}
            <a href={href("stock", g.riskiest ?? "")} className="strong">{g.riskiest}</a>. Largest position:{" "}
            <a href={href("stock", g.biggest)} className="strong">{g.biggest}</a> ({g.biggest_pct.toFixed(0)}% of the portfolio).
          </p>
        </div>
        <div className="row">
          <button className="btn primary" onClick={askAll} disabled={!!prog || !meta?.llm_configured}
            title={meta?.llm_configured ? "Ask the Groq LLM for its own Buy/Hold/Sell on every holding" : "Add GROQ_API_KEY to .env"}>
            {prog ? `AI analyst ${prog.n + 1}/${prog.of}` : "Get AI opinion for all"}
          </button>
        </div>
      </div>

      {prog && (
        <div className="stack" style={{ gap: 6 }}>
          <div className="progress"><span style={{ width: `${(prog.n / prog.of) * 100}%` }} /></div>
          <span className="small muted">Reading the evidence for {prog.sym}</span>
        </div>
      )}
      {errs.length > 0 && (
        <Alert kind="warn">
          Some opinions couldn't be fetched (Groq free tier has rate limits, so try again in a minute):
          <ul className="small" style={{ margin: "6px 0 0", paddingLeft: 18 }}>{errs.map((e) => <li key={e}>{e}</li>)}</ul>
        </Alert>
      )}

      <Panel title="Positions" flush>
        <DataTable cols={cols} rows={data.rows} rowKey={(r) => r.symbol} onRowClick={(r) => go("stock", r.symbol)} initialSort={{ key: "value", dir: -1 }} />
      </Panel>

      <div className="grid g-wide">
        <Panel title="₹100 a year ago: your stocks vs NIFTY 50">
          <TimeChart
            data={data.chart}
            series={[
              { key: "port", name: "Your stocks", color: c.blue, width: 2 },
              { key: "bench", name: "NIFTY 50", color: c.orange, width: 1.6 },
            ]}
            refY={[{ y: 100 }]}
            height={300}
          />
          <p className="small faint" style={{ marginTop: 6 }}>Assumes today's quantities were held for the whole year.</p>
        </Panel>
        <Panel title="Profit / loss since purchase">
          <HBar data={pnlBars} format={(v) => `${v.toFixed(0)}%`} />
        </Panel>
      </div>
    </div>
  );
}
