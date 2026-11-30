import { useEffect, useState } from "react";
import { post, qs, useApi } from "../api";
import { GroupedBars, TimeChart } from "../components/charts";
import { SymbolSearch } from "../components/SymbolSearch";
import { Disclosure, ErrorBox, FactCheck, Loading, Panel, Signal } from "../components/ui";
import { inr, num, pct, signed, tone } from "../format";
import { go, href } from "../router";
import { usePalette, useSettings } from "../settings";
import type { Final, FinMeta, FinRow, Opinion, PortfolioResp, StockResp } from "../types";

const ACCENT: Record<string, "up" | "down" | "warn"> = { BUY: "up", SELL: "down", HOLD: "warn" };

function FinSource({ meta, rows }: { meta: FinMeta; rows: FinRow[] }) {
  if (!meta.source) return null;
  const nse = meta.source.startsWith("NSE");
  const exc = rows.filter((r) => r.exceptional && r.profit !== null && Math.abs(r.exceptional) >= 0.25 * Math.max(Math.abs(r.profit), 1));
  return (
    <div className="small faint" style={{ marginTop: 8, display: "grid", gap: 4 }}>
      <span>
        Source: {nse ? <>company filings on NSE (XBRL){meta.basis && `, ${meta.basis.toLowerCase()}`}. Filing per period:{" "}
          {rows.filter((r) => r.link).map((r, i) => <span key={r.period}>{i > 0 && " · "}<a href={r.link!} target="_blank" rel="noreferrer">{r.period}</a></span>)}</>
          : "Yahoo Finance (via yfinance); NSE integrated filings don't cover this range."}
      </span>
      {exc.map((r) => (
        <span key={r.period} className="warn">{r.period}: profit includes a one-time exceptional item of ₹{Math.round(r.exceptional!).toLocaleString("en-IN")} cr.</span>
      ))}
    </div>
  );
}

function CrossCheck({ rows }: { rows: StockResp["crosscheck"] }) {
  const cell = (x: { nse: number | null; yahoo: number | null; diff_pct: number | null }) => {
    const bad = x.diff_pct !== null && x.diff_pct > 2;
    return (
      <>
        <td className="n">{x.nse === null ? "—" : Math.round(x.nse).toLocaleString("en-IN")}</td>
        <td className="n">{x.yahoo === null ? "—" : Math.round(x.yahoo).toLocaleString("en-IN")}</td>
        <td className={`n ${bad ? "warn" : "up"}`}>{x.diff_pct === null ? "—" : `${x.diff_pct.toFixed(1)}%`}</td>
      </>
    );
  };
  const worst = Math.max(...rows.flatMap((r) => [r.revenue.diff_pct ?? 0, r.profit.diff_pct ?? 0]));
  return (
    <Disclosure title={<span className="small">Cross-check: Yahoo Finance vs NSE filings · {worst <= 2 ? "all within 2%" : `largest gap ${worst.toFixed(1)}%`}</span>}>
      <div className="table-wrap">
        <table className="t">
          <thead>
            <tr><th className="sticky">Quarter</th><th className="n">Revenue NSE</th><th className="n">Yahoo</th><th className="n">Gap</th>
              <th className="n">Profit NSE</th><th className="n">Yahoo</th><th className="n">Gap</th><th>Filing</th></tr>
          </thead>
          <tbody>
            {rows.map((r) => (
              <tr key={r.period}><td className="sticky">{r.period}</td>{cell(r.revenue)}{cell(r.profit)}
                <td><a href={r.filing} target="_blank" rel="noreferrer">XBRL</a></td></tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="small faint" style={{ marginTop: 8 }}>₹ crore. The app shows the NSE-filed figures; Yahoo is shown only for comparison. Gaps usually come from different definitions (for banks Yahoo reports net revenue, NSE total income) or consolidated vs standalone basis.</p>
    </Disclosure>
  );
}

function OpinionPanel({ op }: { op: Opinion }) {
  return (
    <div className="stack" style={{ gap: 10 }}>
      <p>{op.summary}</p>
      {op.positives.length + op.negatives.length > 0 && (
        <div className="grid g2" style={{ gap: 12 }}>
          <div>
            <div className="small muted strong" style={{ marginBottom: 4 }}>POSITIVES</div>
            {op.positives.map((p, i) => (
              <div key={i} className="reason"><span className="dot good" /><span>{p.point} <span className="faint mono">[{p.evidence.join(", ")}]</span></span></div>
            ))}
          </div>
          <div>
            <div className="small muted strong" style={{ marginBottom: 4 }}>NEGATIVES</div>
            {op.negatives.map((p, i) => (
              <div key={i} className="reason"><span className="dot bad" /><span>{p.point} <span className="faint mono">[{p.evidence.join(", ")}]</span></span></div>
            ))}
          </div>
        </div>
      )}
      {op.better_alternative && <p className="small">Better use of the money, per the AI: <span className="strong">{op.better_alternative}</span>. See Peers for the computed reasons.</p>}
      {op.watch && <p className="small muted">Watch: {op.watch}</p>}
      <FactCheck check={op.check} />
      {op.dropped_uncited > 0 && <p className="small faint">{op.dropped_uncited} point(s) were removed: no valid citation, or a number not found in the data.</p>}
      {!!op.citations_corrected && <p className="small faint">{op.citations_corrected} citation(s) were corrected to the evidence line that actually contains the number.</p>}
      {op.cited.length > 0 && (
        <Disclosure title={<span className="small">Evidence the AI cited ({op.cited.length})</span>}>
          <ul className="plain small">{op.cited.map((c) => <li key={c}>{c}</li>)}</ul>
        </Disclosure>
      )}
    </div>
  );
}

export default function Stock({ symbol }: { symbol?: string }) {
  const { source, slab } = useSettings();
  const c = usePalette();
  const { data: port } = useApi<PortfolioResp>(`/api/portfolio${qs({ source })}`);
  const sym = (symbol || port?.rows[0]?.symbol || "").toUpperCase();
  const { data, error, loading, reload, setData } = useApi<StockResp>(sym ? `/api/stock/${sym}${qs({ source })}` : null);
  const [aiState, setAiState] = useState<{ sym: string; loading: boolean; error: string | null }>({ sym: "", loading: false, error: null });

  // Ask the AI analyst once per stock on screen (cached server-side).
  useEffect(() => {
    if (!data || data.symbol !== sym || data.opinion || !data.llm_configured || aiState.sym === sym) return;
    setAiState({ sym, loading: true, error: null });
    post<{ opinion: Opinion | null; error: string | null; final: Final }>(`/api/ai-opinion/${sym}${qs({ source, slab })}`)
      .then((r) => {
        setAiState({ sym, loading: false, error: r.error });
        if (r.opinion) setData((d) => (d && d.symbol === sym ? { ...d, opinion: r.opinion, final: r.final } : d));
      })
      .catch((e) => setAiState({ sym, loading: false, error: (e as Error).message }));
  }, [data, sym, source, slab, aiState.sym, setData]);

  const head = (
    <div className="page-head">
      <div>
        <h1>{data && data.symbol === sym ? `${data.symbol} · ${data.name}` : sym || "Stock"}</h1>
        <p>{data?.group}</p>
      </div>
      <SymbolSearch value={sym} onPick={(s) => go("stock", s)} />
    </div>
  );

  if (!sym) return <>{head}<Loading /></>;
  if (error) return <>{head}<ErrorBox error={error} onRetry={reload} /></>;
  if (loading || !data) return <>{head}<Loading text={`Analysing ${sym}: prices, results, filings, news and FinBERT sentiment`} /></>;

  const { verdict: v, final, opinion: op, held } = data;
  const avg = held?.avg;

  return (
    <div className="stack">
      {head}
      <div className="grid g-side">
        <div className="stack">
          <Panel accent={ACCENT[final.action]}>
            <div className="small muted" style={{ textTransform: "uppercase", letterSpacing: ".06em" }}>Final decision</div>
            <div className="row" style={{ margin: "6px 0 4px", gap: 12 }}>
              <span style={{ fontSize: 26, fontWeight: 600 }} className={ACCENT[final.action] === "warn" ? "warn" : ACCENT[final.action]}>
                {{ BUY: "Buy / add", HOLD: "Hold", SELL: "Sell / reduce" }[final.action]}
              </span>
              <span className="tag">{final.agreement}</span>
            </div>
            <p className="muted">{final.note}</p>
            <div className="grid g2" style={{ marginTop: 14, gap: 12 }}>
              <div>
                <div className="small muted">1 · Scorecard</div>
                <div className="row" style={{ marginTop: 4 }}><Signal action={v.action} /><span className="strong">{v.score.toFixed(0)}/100</span></div>
                <div className="small faint" style={{ marginTop: 2 }}>Includes FinBERT sentiment {data.sentiment.label.toLowerCase()} ({signed(data.sentiment.score)})</div>
              </div>
              <div>
                <div className="small muted">2 · AI analyst</div>
                {op ? (
                  <>
                    <div className="row" style={{ marginTop: 4 }}><Signal action={op.action} /><span className="small muted">{op.confidence} confidence</span></div>
                    <div className="small faint" style={{ marginTop: 2 }}>{op.model}</div>
                  </>
                ) : aiState.loading && aiState.sym === sym ? (
                  <div className="row small muted" style={{ marginTop: 6 }}><span className="spinner" /> Reading the evidence</div>
                ) : (
                  <div className="small faint" style={{ marginTop: 4 }}>{aiState.error ?? (data.llm_configured ? "Pending" : "Add GROQ_API_KEY to .env to enable.")}</div>
                )}
              </div>
            </div>
          </Panel>

          {held && (
            <Panel title="Your position">
              <div className="grid g4" style={{ gap: 12 }}>
                <div className="stat"><div className="label">Shares</div><div className="value">{held.qty.toLocaleString("en-IN")}</div></div>
                <div className="stat"><div className="label">Avg buy</div><div className="value">{inr(held.avg, 2)}</div></div>
                <div className="stat"><div className="label">LTP</div><div className="value">{inr(held.ltp, 2)}</div></div>
                <div className="stat"><div className="label">P&L</div><div className={`value ${tone(held.pnl)}`}>{pct(held.pnl_pct)}</div><div className={`sub ${tone(held.pnl)}`}>{inr(held.pnl)}</div></div>
              </div>
            </Panel>
          )}

          {op && (
            <Panel title="AI analyst opinion">
              <OpinionPanel op={op} />
            </Panel>
          )}

          <Panel title="Why the scorecard says this">
            {v.pillars.map((p) => (
              <div key={p.key} className="pillar">
                <div className="pillar-head">
                  <span className="strong">{p.label} <span className="faint small">· weight {p.weight}%</span></span>
                  <span className="strong">{p.score === null ? <span className="faint">no data</span> : `${p.score.toFixed(0)}/100`}</span>
                </div>
                <div className="bar"><span style={{ width: `${p.score ?? 0}%`, background: (p.score ?? 0) >= 62 ? c.up : (p.score ?? 0) < 45 ? c.down : c.warn }} /></div>
                {p.reasons.map((r, i) => (
                  <div key={i} className="reason"><span className={`dot ${r.tone}`} /><span>{r.text}</span></div>
                ))}
              </div>
            ))}
          </Panel>

          <Disclosure title="How this decision is made">
            <ol className="small muted" style={{ margin: 0, paddingLeft: 18, display: "grid", gap: 6 }}>
              <li><span className="strong">Collect evidence from every source:</span> news (30 days), NSE and BSE filings, quarterly and yearly results, price action vs NIFTY 50, analyst targets and retail-investor posts. Numbers become factual sentences.</li>
              <li><span className="strong">A finance-specialist model reads every item</span> (FinBERT for news and price, FinBERT-tone for filings, results and analyst views, FinTwitBERT for retail posts) and scores it −1 to +1. Scores are fused per source: news 30%, results 25%, price 15%, analysts 15%, filings 10%, retail posts 5%.</li>
              <li><span className="strong">Scorecard:</span> that sentiment is 40% of a 0-100 score; the rest is valuation vs peers (15%), business health (20%), trend (10%) and risk (15%). 62+ is BUY, below 45 is SELL.</li>
              <li><span className="strong">AI analyst:</span> an LLM on Groq reads the same evidence and makes its own call, citing evidence IDs.</li>
              <li><span className="strong">Final decision:</span> the AI analyst leads, because it reasons over all the evidence and the peer and bond comparison. Its call and confidence become a 0-100 score weighted 65% (high), 60% (medium) or 50% (low) confidence, reduced if any of its numbers fail the fact-check; the scorecard supplies the rest. 60+ is BUY, 40 or less is SELL. The AI alone can never turn a scorecard BUY into SELL or a SELL into BUY.</li>
            </ol>
          </Disclosure>
        </div>

        <div className="stack">
          <Panel title={`${data.symbol} · 12 months`}>
            <TimeChart
              data={data.price}
              series={[
                { key: "p", name: "Price", color: c.blue, width: 2 },
                { key: "ma50", name: "50-day avg", color: c.teal, dash: "4 3" },
                { key: "ma200", name: "200-day avg", color: c.faint, dash: "6 4" },
              ]}
              refY={avg ? [{ y: avg, label: `Your buy ₹${avg.toFixed(2)}`, color: c.orange }] : undefined}
              yFormat={(x) => `₹${x >= 100 ? x.toFixed(0) : x.toFixed(2)}`}
              height={340}
            />
          </Panel>

          <Panel title="Key numbers" flush>
            <div className="stat-grid">
              {data.key_numbers.map((k) => (
                <div key={k.label} className="cell">
                  <div className="stat"><div className="label">{k.label}</div><div className="value" style={{ fontSize: 16 }}>{k.value}</div></div>
                  <div className="note">{k.note}</div>
                </div>
              ))}
            </div>
          </Panel>

          <div className="grid g2">
            <Panel title={`Yearly ${data.fin_meta.yearly.source?.startsWith("NSE") ? data.fin_meta.revenue_label.toLowerCase() : "revenue"} & profit (₹ cr)`}>
              {data.yearly.length ? (
                <GroupedBars data={data.yearly} x="period" bars={[{ key: "revenue", name: data.fin_meta.yearly.source?.startsWith("NSE") ? data.fin_meta.revenue_label : "Revenue", color: c.blue }, { key: "profit", name: "Net profit", color: c.orange }]} />
              ) : <p className="muted small">Yearly figures aren't available for this stock.</p>}
              <FinSource meta={data.fin_meta.yearly} rows={data.yearly} />
            </Panel>
            <Panel title={`Recent quarters · ${data.fin_meta.quarterly.source?.startsWith("NSE") ? data.fin_meta.revenue_label.toLowerCase() : "revenue"} & profit (₹ cr)`}>
              {data.quarterly.length ? (
                <GroupedBars data={data.quarterly} x="period" bars={[{ key: "revenue", name: data.fin_meta.quarterly.source?.startsWith("NSE") ? data.fin_meta.revenue_label : "Revenue", color: c.blue }, { key: "profit", name: "Net profit", color: c.orange }]} />
              ) : <p className="muted small">Quarterly results aren't available.</p>}
              <FinSource meta={data.fin_meta.quarterly} rows={data.quarterly} />
            </Panel>
          </div>
          {data.crosscheck.length > 0 && <CrossCheck rows={data.crosscheck} />}
        </div>
      </div>

      <div className="grid g-wide">
        <Panel title="Exchange filings (NSE and BSE)">
          {data.filings.length ? (
            <ul className="plain">
              {data.filings.map((f, i) => (
                <li key={i}>
                  <div className="row between"><span className="strong">{f.subject}</span><span className="small faint nowrap">{f.date}</span></div>
                  <div className="small muted">{f.detail.slice(0, 220)}{f.pdf && <> · <a href={f.pdf} target="_blank" rel="noreferrer">PDF</a></>}</div>
                </li>
              ))}
            </ul>
          ) : <p className="small muted">No recent NSE or BSE filings came through this time (the exchanges limit automated access).</p>}
          <div className="row small" style={{ marginTop: 10, gap: 14 }}>
            <a href={data.links.nse} target="_blank" rel="noreferrer">NSE company page</a>
            <a href={data.links.filings} target="_blank" rel="noreferrer">NSE filings</a>
            <a href={data.links.screener} target="_blank" rel="noreferrer">Screener.in</a>
            <a href={href("peers", data.symbol)}>Peer analysis</a>
          </div>
        </Panel>
        {data.about && (
          <Panel title="About the company">
            <p className="small muted" style={{ maxHeight: 280, overflowY: "auto" }}>{data.about}</p>
          </Panel>
        )}
      </div>
      <p className="small faint">{num(v.score, 0)}/100 scorecard · {v.confidence} confidence · educational signal, not investment advice.</p>
    </div>
  );
}
