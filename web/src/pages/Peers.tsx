import { Fragment, useEffect, useMemo, useState } from "react";
import { forget, post, qs, useApi } from "../api";
import { ScatterGroup, ScatterMap, TimeChart } from "../components/charts";
import { SymbolSearch } from "../components/SymbolSearch";
import { Alert, Disclosure, ErrorBox, FactCheck, Loading, Panel, Seg, Tabs } from "../components/ui";
import { inr, isNum, num, printf, signed } from "../format";
import { go, href } from "../router";
import { usePalette, useSettings } from "../settings";
import type { PeerAI, PeersResp, PortfolioResp, RatioGroup } from "../types";

const RISK_LABEL: Record<string, string> = { lower: "Lower risk", similar: "Similar risk", higher: "Higher risk" };
const RET_LABEL: Record<string, string> = { higher: "Higher return", similar: "Similar return", lower: "Lower return" };

function RatioTable({ g, sym }: { g: RatioGroup; sym: string }) {
  const extremes = useMemo(() => {
    const out: Record<string, { best?: number; worst?: number }> = {};
    for (const c of g.columns) {
      if (c.hib === null) continue;
      const vals = g.rows.filter((r) => r.kind === "You" || r.kind === "Peer stock").map((r) => r.values[c.col]).filter(isNum);
      if (vals.length < 2) continue;
      const mx = Math.max(...vals), mn = Math.min(...vals);
      out[c.col] = c.hib ? { best: mx, worst: mn } : { best: mn, worst: mx };
    }
    return out;
  }, [g]);
  return (
    <div className="table-wrap" style={{ maxHeight: 520, overflowY: "auto" }}>
      <table className="t">
        <thead>
          <tr>
            <th className="sticky">Symbol</th>
            <th>Type</th>
            {g.columns.map((c) => <th key={c.col} className="n" title={c.help}>{c.label}</th>)}
          </tr>
        </thead>
        <tbody>
          {g.rows.map((r) => (
            <tr key={r.symbol} className={r.kind === "You" ? "you" : ""}>
              <td className="sticky">
                {r.kind === "You" || r.kind === "Peer stock" ? <a href={href("peers", r.symbol)}>{r.symbol}</a> : r.symbol}
              </td>
              <td className="muted small">{r.kind === "You" ? sym : r.kind}</td>
              {g.columns.map((c) => {
                const v = r.values[c.col];
                const stock = r.kind === "You" || r.kind === "Peer stock";
                const e = extremes[c.col];
                const cls = stock && e && isNum(v) ? (v === e.best ? "best" : v === e.worst ? "worst" : "") : "";
                return <td key={c.col} className={`n ${cls}`}>{printf(c.fmt, v)}</td>;
              })}
            </tr>
          ))}
          <tr className="median">
            <td className="sticky">Median</td>
            <td>Peer stocks</td>
            {g.columns.map((c) => <td key={c.col} className="n">{printf(c.fmt, g.median[c.col])}</td>)}
          </tr>
        </tbody>
      </table>
    </div>
  );
}

function Performance({ d, q }: { d: PeersResp; q: string }) {
  const c = usePalette();
  const [period, setPeriod] = useState<"1Y" | "3Y" | "5Y">("1Y");
  const [sel, setSel] = useState<string[]>(d.best_peers.slice(0, 4));
  useEffect(() => setSel(d.best_peers.slice(0, 4)), [d.symbol, d.best_peers]);
  const { data, loading } = useApi<{ series: Record<string, { d: string; v: number }[]> }>(
    `/api/peers/${d.symbol}/performance${q}&period=${period}&compare=${sel.join(",")}`,
  );
  const rows = useMemo(() => {
    if (!data) return [];
    const m = new Map<string, Record<string, number | string>>();
    for (const [k, pts] of Object.entries(data.series)) for (const p of pts) {
      const r = m.get(p.d) ?? { d: p.d };
      r[k] = p.v;
      m.set(p.d, r);
    }
    return [...m.values()].sort((a, b) => String(a.d).localeCompare(String(b.d)));
  }, [data]);
  const keys = data ? Object.keys(data.series) : [];
  const series = keys.map((k, i) => ({
    key: k, name: k,
    color: k === d.symbol ? c.orange : k === "NIFTY 50" ? c.faint : c.series[i % c.series.length],
    width: k === d.symbol ? 2.4 : 1.4, dash: k === "NIFTY 50" ? "4 3" : undefined,
  }));
  const toggle = (s: string) => setSel((x) => (x.includes(s) ? x.filter((y) => y !== s) : [...x, s]));
  return (
    <Panel title={`₹100 invested ${period} ago`} actions={<Seg value={period} options={["1Y", "3Y", "5Y"] as const} onChange={setPeriod} />}>
      <div className="chips" style={{ marginBottom: 10 }}>
        {d.perf_options.map((s) => (
          <button key={s} className="chip" style={sel.includes(s) ? { borderColor: "var(--accent)", color: "var(--text)" } : undefined} onClick={() => toggle(s)}>
            {s}
          </button>
        ))}
      </div>
      {loading && !data ? <Loading /> : <TimeChart data={rows} series={series} height={340} />}
    </Panel>
  );
}

function News({ d, q }: { d: PeersResp; q: string }) {
  const { data, loading } = useApi<{ stocks: { symbol: string; avg: number | null; label: string; items: { title: string; link: string; source: string; date: string; score: number; label: string }[] }[] }>(
    `/api/peers/${d.symbol}/news${q}`,
  );
  const [tab, setTab] = useState<string>(d.symbol);
  useEffect(() => setTab(d.symbol), [d.symbol]);
  if (loading || !data) return <Panel title="Latest news · FinBERT sentiment"><Loading text="Fetching headlines and scoring them" /></Panel>;
  const cur = data.stocks.find((s) => s.symbol === tab) ?? data.stocks[0];
  return (
    <Panel title="Latest news · FinBERT sentiment" flush>
      <div className="stat-grid">
        {data.stocks.map((s) => (
          <div key={s.symbol} className="cell">
            <div className="stat">
              <div className="label">{s.symbol}</div>
              <div className={`value ${s.label === "Positive" ? "up" : s.label === "Negative" ? "down" : ""}`} style={{ fontSize: 15 }}>{s.label}</div>
              <div className="sub">{s.avg !== null ? `${signed(s.avg)} over ${s.items.length}` : ""}</div>
            </div>
          </div>
        ))}
      </div>
      <div style={{ padding: "0 14px" }}>
        <Tabs tabs={data.stocks.map((s) => s.symbol)} value={cur.symbol} onChange={setTab} />
      </div>
      <div className="panel-body">
        {cur.items.length === 0 ? <p className="muted small">No headlines in the last 30 days.</p> : (
          <ul className="plain">
            {cur.items.map((i, k) => (
              <li key={k} className="row" style={{ alignItems: "flex-start", flexWrap: "nowrap" }}>
                <span className={`dot ${i.label}`} style={{ marginTop: 7 }} />
                <div style={{ minWidth: 0 }}>
                  <a href={i.link} target="_blank" rel="noreferrer">{i.title}</a>
                  <div className="small faint">{i.source} · {i.date} · {signed(i.score)}</div>
                </div>
              </li>
            ))}
          </ul>
        )}
      </div>
    </Panel>
  );
}

function AIPanel({ d, q, onDone }: { d: PeersResp; q: string; onDone: (a: PeerAI) => void }) {
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  const ai = d.ai;
  const run = async () => {
    setBusy(true);
    setErr(null);
    try {
      onDone(await post<PeerAI>(`/api/peers/${d.symbol}/ai${q}`));
    } catch (e) {
      setErr((e as Error).message);
    } finally {
      setBusy(false);
    }
  };
  return (
    <Panel title="AI peer analyst" actions={ai && <span className="small faint">{ai.model}</span>}>
      {!ai ? (
        <div className="row between">
          <p className="small muted" style={{ maxWidth: 640 }}>The AI reads only the computed numbers above as numbered facts, must cite them, and every number it writes is fact-checked.</p>
          <button className="btn primary" onClick={run} disabled={busy || !d.llm_configured}>{busy ? "Reading the facts" : `Write the verdict for ${d.symbol}`}</button>
          {err && <div className="small down" style={{ flexBasis: "100%" }}>{err}</div>}
        </div>
      ) : (
        <div className="stack" style={{ gap: 12 }}>
          <div className="row"><span className="badge blue">{String(ai.verdict ?? "").toUpperCase()}</span></div>
          <p>{ai.summary}</p>
          <div className="grid g2" style={{ gap: 12 }}>
            <div>
              <div className="small muted strong" style={{ marginBottom: 4 }}>STRENGTHS VS PEERS</div>
              {ai.strengths.map((x, i) => <div key={i} className="reason"><span className="dot good" /><span>{x.text} <span className="faint mono">[{x.cites.join(", ")}]</span></span></div>)}
            </div>
            <div>
              <div className="small muted strong" style={{ marginBottom: 4 }}>WEAKNESSES VS PEERS</div>
              {ai.weaknesses.map((x, i) => <div key={i} className="reason"><span className="dot bad" /><span>{x.text} <span className="faint mono">[{x.cites.join(", ")}]</span></span></div>)}
            </div>
          </div>
          {ai.top_alternatives.length > 0 && (
            <div>
              <div className="small muted strong" style={{ marginBottom: 4 }}>BEST ALTERNATIVES</div>
              {ai.top_alternatives.map((x, i) => (
                <div key={i} className="reason"><span className="dot better" /><span><span className="strong">{x.symbol}</span> {x.category && <span className="faint">({x.category})</span>} {x.reason} <span className="faint mono">[{x.cites.join(", ")}]</span></span></div>
              ))}
            </div>
          )}
          {ai.watch && <p className="small muted">What would change the picture: {ai.watch}</p>}
          <FactCheck check={ai.check} />
          {ai.dropped > 0 && <p className="small faint">{ai.dropped} point(s) removed: no valid citation, or a number not found in the facts.</p>}
          {!!ai.citations_corrected && <p className="small faint">{ai.citations_corrected} citation(s) corrected to the fact that actually contains the number.</p>}
          <Disclosure title={<span className="small">Facts the AI was given ({ai.facts.length})</span>}>
            <pre className="mono small" style={{ whiteSpace: "pre-wrap", margin: 0, color: "var(--muted)" }}>{ai.facts.join("\n")}</pre>
          </Disclosure>
        </div>
      )}
    </Panel>
  );
}

export default function Peers({ symbol }: { symbol?: string }) {
  const { source, slab } = useSettings();
  const c = usePalette();
  const { data: port } = useApi<PortfolioResp>(`/api/portfolio${qs({ source })}`);
  const sym = (symbol || port?.rows[0]?.symbol || "").toUpperCase();
  const [horizon, setHorizon] = useState<"1Y" | "3Y">("1Y");
  const [web, setWeb] = useState(true);
  const q = qs({ horizon, slab, web, source });
  const url = sym ? `/api/peers/${sym}${q}` : null;
  const { data: d, error, loading, reload, setData } = useApi<PeersResp>(url);
  const [ratioTab, setRatioTab] = useState("Returns");
  const [amount, setAmount] = useState<number>(100000);
  const [rerunning, setRerunning] = useState(false);
  useEffect(() => { if (d?.holding_value) setAmount(Math.round(d.holding_value)); }, [d?.symbol, d?.holding_value]);

  const rerun = async () => {
    setRerunning(true);
    await post(`/api/peers/${sym}/rerun`).catch(() => undefined);
    forget(`/api/peers/${sym}`);
    setRerunning(false);
    reload();
  };

  const head = (
    <div className="page-head">
      <div>
        <h1>Peer analysis{sym ? ` · ${sym}` : ""}</h1>
        <p>Any NSE stock against its peers, debt ETFs and tax-free bonds on one risk-return scale.</p>
      </div>
      <div className="row">
        <SymbolSearch value={sym} onPick={(s) => go("peers", s)} />
        <Seg value={horizon} options={["1Y", "3Y"] as const} onChange={setHorizon} />
        <label className="check" title="Groq gpt-oss with live browser search finds competitors across business segments. Cached 7 days per stock.">
          <input type="checkbox" checked={web} onChange={(e) => setWeb(e.target.checked)} /> AI web search
        </label>
        <button className="btn sm" onClick={rerun} disabled={rerunning || loading} title="Ignore the cache and search again">Re-run search</button>
      </div>
    </div>
  );

  if (!sym) return <>{head}<Loading /></>;
  if (error) return <>{head}<ErrorBox error={error} onRetry={reload} /></>;
  if (loading || !d) return <>{head}<Loading text={`Finding ${sym}'s peers (NSE industry, Yahoo industry, AI web search), then fetching 5 years of prices and about 30 ratios each. First run per stock takes 30-60 seconds.`} /></>;

  const h = d.header;
  const groups: ScatterGroup[] = (
    [
      ["Peer stock", c.blue, "circle", 4.5, true],
      ["Debt ETF", c.teal, "square", 4.5, true],
      ["Tax-free bond", c.up, "triangle", 5, false],
      ["You", c.orange, "diamond", 7, true],
    ] as const
  ).map(([kind, color, shape, size, labels]) => ({
    name: kind === "You" ? d.symbol : kind, color, shape, size, labels,
    points: d.map.points.filter((p) => p.kind === kind).map((p) => ({
      x: p.x, y: p.y, label: p.symbol,
      tip: <div style={{ color: c.muted }}>{p.name}<br />Return {signed(p.y, 1)}% · Risk ±{p.x.toFixed(1)}%{isNum(p.sharpe) ? ` · Sharpe ${p.sharpe.toFixed(2)}` : ""}</div>,
    })),
  }));

  const ratio = d.ratios.find((r) => r.name === ratioTab) ?? d.ratios[0];
  const years = d.horizon === "3Y" ? 3 : 1;

  return (
    <div className="stack">
      {head}
      {d.warning && <Alert kind="warn">{d.warning}</Alert>}

      <Panel>
        <div className="row between" style={{ alignItems: "flex-start" }}>
          <div style={{ minWidth: 0, flex: "1 1 420px" }}>
            <div className="strong" style={{ fontSize: 15 }}>{h.name}</div>
            <div className="small muted">{[h.sector, h.industry, h.nse_industry && `NSE: ${h.nse_industry}`].filter(Boolean).join(" · ")}</div>
            {h.business && <p className="small" style={{ marginTop: 8 }}>{h.business}</p>}
            {h.segments.length > 0 && <div className="row" style={{ marginTop: 8, gap: 6 }}>{h.segments.map((s) => <span key={s} className="tag">{s}</span>)}</div>}
          </div>
          <div className="row" style={{ gap: 24 }}>
            <div className="stat"><div className="label">Peer score</div><div className="value">{num(d.scorecard.overall, 0)}<span className="muted small">/100</span></div><div className="sub">{d.scorecard.rank ? `#${d.scorecard.rank} of ${d.scorecard.of}` : ""}</div></div>
            <div className="stat"><div className="label">Compared with</div><div className="value" style={{ fontSize: 14 }}>{h.n_stock} stocks</div><div className="sub">{h.n_etf} debt ETFs · {h.n_bond} bonds</div></div>
          </div>
        </div>
      </Panel>

      <Panel title="Peer scorecard · percentile vs peer stocks (100 = best)" flush>
        <div className="stat-grid">
          {d.scorecard.groups.map((g) => (
            <div key={g.name} className="cell">
              <div className="stat"><div className="label">{g.name}</div><div className="value" style={{ fontSize: 16 }}>{num(g.value, 0)}</div></div>
              <div className="bar" style={{ marginTop: 6 }}><span style={{ width: `${g.value ?? 0}%` }} /></div>
            </div>
          ))}
        </div>
      </Panel>

      <Disclosure title={`How the peers were found · ${d.discovery.n_candidates} candidates screened, ${d.discovery.dropped.length} rejected`}>
        <div className="stack" style={{ gap: 10 }}>
          <ul className="small muted" style={{ margin: 0, paddingLeft: 18 }}>{d.discovery.steps.map((s) => <li key={s}>{s}</li>)}</ul>
          {d.discovery.queries.length > 0 && <p className="small">Live web searches: {d.discovery.queries.map((x) => <span key={x} className="tag" style={{ margin: "0 4px 4px 0" }}>{x}</span>)}</p>}
          <div className="table-wrap">
            <table className="t">
              <thead><tr><th className="sticky">Symbol</th><th>Company</th><th>Yahoo industry</th><th>Found by</th><th>Why it's a peer</th></tr></thead>
              <tbody>
                {d.discovery.peers.map((p) => (
                  <tr key={p.symbol}><td className="sticky strong">{p.symbol}</td><td>{p.name}</td><td className="muted">{p.industry}</td><td className="muted small">{p.sources}</td><td className="wrap small">{p.why}</td></tr>
                ))}
              </tbody>
            </table>
          </div>
          {d.discovery.dropped.length > 0 && (
            <div className="small"><span className="muted">Rejected candidates:</span>
              <ul style={{ margin: "4px 0 0", paddingLeft: 18 }}>{d.discovery.dropped.map((x) => <li key={x.raw}><span className="mono">{x.raw}</span> <span className="muted">· {x.why}</span></li>)}</ul>
            </div>
          )}
        </div>
      </Disclosure>

      <Panel title={`Risk vs return · ${d.horizon}`}>
        <p className="small muted" style={{ marginBottom: 6 }}>
          Up is more return, left is less risk; top-left is best. Dotted lines cross at {d.symbol}; the shaded bands mark "similar" (±{d.map.ret_similar_pts.toFixed(0)} pts return, ±{d.map.risk_similar_pct.toFixed(0)}% risk).
          Bonds use the tax-equivalent yield at your {slab}% slab.
        </p>
        <ScatterMap
          groups={groups}
          height={460}
          xLabel={`Volatility ${d.horizon} (% a year)`}
          yLabel={d.horizon === "3Y" ? "Return (% a year)" : "Return 12M (%)"}
          refX={d.map.me.x}
          refY={d.map.me.y}
          bandX={d.map.risk_band}
          bandY={d.map.ret_band}
          yFormat={(v) => `${v.toFixed(0)}%`}
          xFormat={(v) => `${v.toFixed(0)}%`}
        />
      </Panel>

      <Panel title="Every risk / return category · top 4 each" actions={
        <div className="row small">
          <span className="muted">Amount</span>
          <input className="input" type="number" min={1000} step={10000} value={amount} style={{ width: 130, height: 28 }} onChange={(e) => setAmount(Number(e.target.value) || 0)} />
        </div>
      }>
        <div className="matrix">
          <div />
          {["lower", "similar", "higher"].map((r) => <div key={r} className="colhead">{RISK_LABEL[r]}</div>)}
          {["higher", "similar", "lower"].map((rc) => (
            <Fragment key={rc}>
              <div className="axis hide-sm">{RET_LABEL[rc]}</div>
              {["lower", "similar", "higher"].map((kc) => {
                const cell = d.grid.find((g) => g.risk === kc && g.ret === rc)!;
                return (
                  <div key={`${kc}-${rc}`} className={`cellbox ${cell.tone}`}>
                    <div className="axis-sm">{RISK_LABEL[kc]} · {RET_LABEL[rc]}</div>
                    <div className="row between"><span className="t1">{cell.title}</span><span className="faint small">{cell.count}</span></div>
                    <div className="t2">{cell.blurb}</div>
                    {cell.items.length === 0 ? <div className="faint small">None</div> : cell.items.map((it) => (
                      <div key={it.symbol} className="it">
                        <span><span className="strong">{it.symbol}</span> <span className="faint">{it.kind === "Peer stock" ? "" : it.kind.toLowerCase()}</span></span>
                        <span className="nowrap muted">{signed(it.ret, 1)}% · ±{it.vol.toFixed(0)}%</span>
                      </div>
                    ))}
                  </div>
                );
              })}
            </Fragment>
          ))}
        </div>
      </Panel>

      <Panel title="Why each alternative · reasons computed from the numbers">
        <div className="stack" style={{ gap: 8 }}>
          {d.grid.filter((g) => g.items.length).map((g) => (
            <Disclosure key={g.title} open={(g.risk === "lower" || g.risk === "similar") && g.ret === "higher"}
              title={<span><span className={`dot ${g.tone}`} />{g.title} <span className="faint small">· {g.items.length} shown</span></span>}>
              <ul className="plain">
                {g.items.map((it) => {
                  const mine = amount * (1 + d.me.ret / 100) ** years;
                  const alt = amount * (1 + it.ret / 100) ** years;
                  return (
                    <li key={it.symbol}>
                      <div className="row"><span className="strong">{it.symbol}</span><span className="muted small">{it.name}</span><span className="tag">{it.kind}</span><span className="small faint">{it.tag}</span></div>
                      <p className="small muted" style={{ marginTop: 4 }}>{it.explain}</p>
                      <p className="small" style={{ marginTop: 4 }}>
                        {it.kind === "Tax-free bond" && isNum(it.ytm)
                          ? <>{inr(amount)} here earns <span className="strong">{inr((amount * it.ytm) / 100)} a year tax-free</span>.</>
                          : <>{inr(amount)} over the past {years} yr: {inr(mine)} in {d.symbol} vs <span className="strong">{inr(alt)}</span> in {it.symbol} <span className="faint">(hindsight, not a forecast)</span>.</>}
                      </p>
                      {it.why && <p className="small faint" style={{ marginTop: 2 }}>In the set because: {it.why}</p>}
                    </li>
                  );
                })}
              </ul>
            </Disclosure>
          ))}
        </div>
      </Panel>

      <Performance d={d} q={q} />

      <Panel title="Full ratio analysis" flush actions={<span className="small faint">Green best, red worst among stocks · hover a header for its definition</span>}>
        <div style={{ padding: "0 14px" }}><Tabs tabs={d.ratios.map((r) => r.name)} value={ratio.name} onChange={setRatioTab} /></div>
        <RatioTable g={ratio} sym={d.symbol} />
      </Panel>

      {d.ranks.length > 0 && (
        <Disclosure title={`Where ${d.symbol} ranks on every metric`}>
          <div className="table-wrap" style={{ maxHeight: 480, overflowY: "auto" }}>
            <table className="t">
              <thead><tr><th className="sticky">Metric</th><th>Group</th><th className="n">{d.symbol}</th><th className="n">Peer median</th><th className="n">Best</th><th className="n">Rank</th></tr></thead>
              <tbody>{d.ranks.map((r) => (
                <tr key={r.group + r.metric}><td className="sticky">{r.metric}</td><td className="muted">{r.group}</td><td className="n strong">{r.you}</td><td className="n">{r.median}</td><td className="n">{r.best}</td><td className="n">{r.rank}</td></tr>
              ))}</tbody>
            </table>
          </div>
        </Disclosure>
      )}

      <AIPanel d={d} q={q} onDone={(ai) => setData((x) => (x ? { ...x, ai } : x))} />
      <News d={d} q={q} />
    </div>
  );
}
