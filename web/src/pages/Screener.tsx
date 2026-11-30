import { Fragment, ReactNode, useCallback, useEffect, useMemo, useRef, useState } from "react";
import { get, post, qs, useApi } from "../api";
import { ErrorBox, ScoreBar } from "../components/ui";
import { isNum } from "../format";
import { go } from "../router";
import "./screener.css";

/* ------------------------------------------------------------------ types */
type Row = Record<string, string | number | null> & { symbol: string; name: string; sector: string | null; cap: string | null };
type TableResp = { status: "building" | "ready" | "error"; done: number; total: number; phase: string; error: string | null; rows?: Row[]; built_at?: number };
type Meta = { available: boolean; scopes: string[]; llm_configured: boolean };
type Range = { min?: number; max?: number };
type Query = { ranges: Record<string, Range>; sectors: string[]; caps: string[]; sort: { key: string; dir: 1 | -1 } };
type Saved = Query & { name: string };

/* ------------------------------------------------------------------ fields */
const IN = (x: number, d = 0) => x.toLocaleString("en-IN", { minimumFractionDigits: d, maximumFractionDigits: d });
const f2 = (x: number) => IN(x, 2);
const f1 = (x: number) => IN(x, 1);
const pc = (x: number) => `${x > 0 ? "+" : ""}${IN(x, 2)}%`;
const p1 = (x: number) => `${IN(x, 1)}%`;
const vol = (x: number) => (x >= 1e7 ? `${IN(x / 1e7, 2)} Cr` : x >= 1e5 ? `${IN(x / 1e5, 2)} L` : IN(x));

type Field = { label: string; short?: string; fmt: (x: number) => string; group: string; tone?: boolean; help?: string };
const FIELDS: Record<string, Field> = {
  last: { label: "Last Price", fmt: f2, group: "Price" },
  chg_pct: { label: "Change %", fmt: pc, group: "Price", tone: true },
  mcap_cr: { label: "Market Cap (Cr)", fmt: (x) => IN(x), group: "Size" },
  pe: { label: "P/E Ratio", fmt: f2, group: "Valuation", help: "Price ÷ trailing 12-month earnings. Blank for loss-makers." },
  pb: { label: "P/B Ratio", fmt: f2, group: "Valuation" },
  ev_ebitda: { label: "EV/EBITDA", fmt: f1, group: "Valuation" },
  div_yield: { label: "Dividend Yield %", fmt: p1, group: "Valuation" },
  roe: { label: "Return on Equity %", short: "ROE %", fmt: p1, group: "Quality", help: "Net profit ÷ shareholders' equity." },
  de: { label: "Debt to Equity", fmt: f2, group: "Quality" },
  net_margin: { label: "Net Margin %", fmt: p1, group: "Quality" },
  fcf_cr: { label: "Free Cash Flow (Cr)", short: "FCF (Cr)", fmt: (x) => IN(x), group: "Quality", tone: true },
  rev_growth: { label: "Revenue Growth YoY %", short: "Rev. Growth %", fmt: p1, group: "Growth", tone: true },
  eps_growth: { label: "Profit Growth YoY %", short: "Profit Growth %", fmt: p1, group: "Growth", tone: true },
  ret_1m: { label: "1M Return %", fmt: pc, group: "Returns", tone: true },
  ret_6m: { label: "6M Return %", fmt: pc, group: "Returns", tone: true },
  ret_1y: { label: "1Y Return %", fmt: pc, group: "Returns", tone: true },
  ret_3y: { label: "3Y CAGR %", fmt: pc, group: "Returns", tone: true },
  vol_1y: { label: "Volatility 1Y %", short: "Volatility %", fmt: p1, group: "Risk" },
  mdd_1y: { label: "Max Drawdown 1Y %", short: "Max DD %", fmt: p1, group: "Risk" },
  from_52w_high: { label: "From 52W High %", fmt: pc, group: "Price", tone: true },
  from_52w_low: { label: "From 52W Low %", fmt: pc, group: "Price", tone: true },
  volume: { label: "Volume", fmt: vol, group: "Price" },
  analyst_upside: { label: "Analyst Upside %", fmt: pc, group: "Valuation", tone: true },
  peer_score: { label: "Overall Score", short: "Score", fmt: (x) => IN(x), group: "Score", help: "0-100 percentile mix of returns, risk, valuation and quality within this universe." },
};
const CAPS = ["Large", "Mid", "Small", "Micro"];
const DEFAULT_FILTERS = ["mcap_cr", "last", "chg_pct", "pe", "roe"];
const DEFAULT_COLS = ["last", "chg_pct", "mcap_cr", "pe", "roe", "sector"];
const EMPTY: Query = { ranges: {}, sectors: [], caps: [], sort: { key: "mcap_cr", dir: -1 } };

/* ------------------------------------------------------------------ presets */
type Preset = { name: string; desc: string; q: Partial<Query> };
const PRESETS: Record<string, Preset[]> = {
  Fundamentals: [
    { name: "Growth Stocks", desc: "Revenue and profit growth above 15% YoY",
      q: { ranges: { rev_growth: { min: 15 }, eps_growth: { min: 15 } }, sort: { key: "rev_growth", dir: -1 } } },
    { name: "Growth with Quality", desc: "High growth with ROE above 15% and low debt",
      q: { ranges: { rev_growth: { min: 15 }, roe: { min: 15 }, de: { max: 0.5 } }, sort: { key: "rev_growth", dir: -1 } } },
    { name: "Dividend Cash Generators", desc: "Yield above 2% with positive free cash flow",
      q: { ranges: { div_yield: { min: 2 }, fcf_cr: { min: 0 } }, sort: { key: "div_yield", dir: -1 } } },
    { name: "Quality Value", desc: "Low P/E, high ROE, low debt, positive cash flow",
      q: { ranges: { pe: { max: 20 }, roe: { min: 15 }, de: { max: 0.5 }, fcf_cr: { min: 0 } }, sort: { key: "roe", dir: -1 } } },
    { name: "Debt Free Compounders", desc: "Near-zero debt with high ROE and profit growth",
      q: { ranges: { de: { max: 0.1 }, roe: { min: 15 }, eps_growth: { min: 10 } }, sort: { key: "roe", dir: -1 } } },
    { name: "Small Cap Growth", desc: "Small caps with high growth and low debt",
      q: { caps: ["Small", "Micro"], ranges: { rev_growth: { min: 20 }, de: { max: 0.5 } }, sort: { key: "rev_growth", dir: -1 } } },
    { name: "Large Cap Stability", desc: "Large caps with strong ROE and low debt",
      q: { caps: ["Large"], ranges: { roe: { min: 15 }, de: { max: 0.5 } }, sort: { key: "mcap_cr", dir: -1 } } },
    { name: "Quality Compounders", desc: "ROE above 20% with strong growth",
      q: { ranges: { roe: { min: 20 }, rev_growth: { min: 10 } }, sort: { key: "roe", dir: -1 } } },
    { name: "Market Cap", desc: "All stocks sorted by market cap", q: { sort: { key: "mcap_cr", dir: -1 } } },
    { name: "P/E Ratio", desc: "Profitable stocks, cheapest earnings first", q: { ranges: { pe: { min: 0 } }, sort: { key: "pe", dir: 1 } } },
  ],
  "Price Action": [
    { name: "Top Gainers", desc: "Biggest rise in the last session", q: { sort: { key: "chg_pct", dir: -1 } } },
    { name: "Top Losers", desc: "Biggest fall in the last session", q: { sort: { key: "chg_pct", dir: 1 } } },
    { name: "Near 52-Week High", desc: "Within 5% of the 52-week high",
      q: { ranges: { from_52w_high: { min: -5 } }, sort: { key: "from_52w_high", dir: -1 } } },
    { name: "Near 52-Week Low", desc: "Within 10% of the 52-week low",
      q: { ranges: { from_52w_low: { max: 10 } }, sort: { key: "from_52w_low", dir: 1 } } },
    { name: "1-Year Momentum", desc: "Up more than 30% in a year", q: { ranges: { ret_1y: { min: 30 } }, sort: { key: "ret_1y", dir: -1 } } },
    { name: "Low Volatility", desc: "Annual volatility under 25%", q: { ranges: { vol_1y: { max: 25 } }, sort: { key: "vol_1y", dir: 1 } } },
    { name: "Volume Leaders", desc: "Most shares traded in the last session", q: { sort: { key: "volume", dir: -1 } } },
    { name: "Best Overall Score", desc: "Highest combined score in this universe", q: { sort: { key: "peer_score", dir: -1 } } },
  ],
};

/* ------------------------------------------------------------------ storage (per-viewer conveniences) */
const LS = { cols: "screener-cols", saved: "screener-saved" };
function load<T>(k: string, d: T): T {
  try { const v = localStorage.getItem(k); return v ? (JSON.parse(v) as T) : d; } catch { return d; }
}
function store(k: string, v: unknown) {
  try { localStorage.setItem(k, JSON.stringify(v)); } catch { /* ignore */ }
}

/* ------------------------------------------------------------------ helpers */
const n = (r: Row, k: string) => (isNum(r[k]) ? (r[k] as number) : null);
const toneOf = (x: number | null) => (x === null || x === 0 ? "" : x > 0 ? "up" : "down");
function matches(r: Row, q: Query, search: string) {
  if (search) {
    const s = search.toUpperCase();
    if (!r.symbol.toUpperCase().includes(s) && !String(r.name ?? "").toUpperCase().includes(s)) return false;
  }
  if (q.sectors.length && !q.sectors.includes(r.sector ?? "")) return false;
  if (q.caps.length && !q.caps.includes(r.cap ?? "")) return false;
  for (const [k, rg] of Object.entries(q.ranges)) {
    if (rg.min === undefined && rg.max === undefined) continue;
    const v = n(r, k);
    if (v === null) return false;
    if (rg.min !== undefined && v < rg.min) return false;
    if (rg.max !== undefined && v > rg.max) return false;
  }
  return true;
}
const activeCount = (q: Query) =>
  Object.values(q.ranges).filter((r) => r.min !== undefined || r.max !== undefined).length + (q.sectors.length ? 1 : 0) + (q.caps.length ? 1 : 0);

function csv(rows: Row[], cols: string[]) {
  const esc = (v: unknown) => (v === null || v === undefined ? "" : /[",\n]/.test(String(v)) ? `"${String(v).replace(/"/g, '""')}"` : String(v));
  const head = ["symbol", "name", "isin", "sector", "industry", "cap", ...cols.filter((c) => c !== "sector")];
  const body = rows.map((r) => head.map((c) => esc(r[c])).join(","));
  const blob = new Blob([[head.join(","), ...body].join("\n")], { type: "text/csv" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = `screener-${new Date().toISOString().slice(0, 10)}.csv`;
  a.click();
  URL.revokeObjectURL(a.href);
}

/* ================================================================== page */
export default function Screener() {
  const { data: meta } = useApi<Meta>("/api/screener/meta");
  const [scope, setScope] = useState("NIFTY 500");
  const [tbl, setTbl] = useState<TableResp | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const [q, setQ] = useState<Query>(EMPTY);
  const [search, setSearch] = useState("");
  const [page, setPage] = useState(1);
  const [size, setSize] = useState(25);
  const [open, setOpen] = useState<string | null>(null);
  const [cols, setCols] = useState<string[]>(() => load(LS.cols, DEFAULT_COLS));
  const [drawer, setDrawer] = useState(false);
  const [preset, setPreset] = useState<string | null>(null);
  const [colMenu, setColMenu] = useState(false);
  const timer = useRef<number>();

  const fetchTable = useCallback(async (refresh = false) => {
    window.clearTimeout(timer.current);
    try {
      const r = await get<TableResp>(`/api/screener/table${qs({ scope, refresh: refresh || undefined })}`);
      setTbl(r);
      setErr(r.status === "error" ? r.error : null);
      if (r.status === "building") timer.current = window.setTimeout(() => fetchTable(), 1500);
    } catch (e) {
      setErr((e as Error).message);
    }
  }, [scope]);
  useEffect(() => { setTbl(null); fetchTable(); return () => window.clearTimeout(timer.current); }, [fetchTable]);
  useEffect(() => store(LS.cols, cols), [cols]);
  useEffect(() => setPage(1), [q, search, scope, size]);

  const rows = tbl?.rows ?? [];
  const sectors = useMemo(() => [...new Set(rows.map((r) => r.sector).filter(Boolean) as string[])].sort(), [rows]);
  const filtered = useMemo(() => {
    const out = rows.filter((r) => matches(r, q, search.trim()));
    const { key, dir } = q.sort;
    const text = key === "symbol" || key === "sector";
    return out.sort((a, b) => {
      const x = text ? (a[key] as string | null) : n(a, key);
      const y = text ? (b[key] as string | null) : n(b, key);
      if (x === null || x === undefined) return 1;
      if (y === null || y === undefined) return -1;
      return (x < y ? -1 : x > y ? 1 : 0) * dir;
    });
  }, [rows, q, search]);
  const pages = Math.max(1, Math.ceil(filtered.length / size));
  const shown = filtered.slice((page - 1) * size, page * size);

  const sortBy = (key: string) =>
    setQ((x) => ({ ...x, sort: { key, dir: x.sort.key === key ? ((x.sort.dir * -1) as 1 | -1) : key === "symbol" || key === "sector" ? 1 : -1 } }));
  const applyPreset = (p: Preset) => {
    setQ({ ...EMPTY, ...p.q, ranges: { ...(p.q.ranges ?? {}) } });
    setPreset(p.name);
    setDrawer(false);
    const need = [...new Set(Object.keys(p.q.ranges ?? {}).concat(p.q.sort ? [p.q.sort.key] : []))].filter((k) => FIELDS[k] && !cols.includes(k));
    if (need.length) setCols((c) => [...c.filter((x) => x !== "sector"), ...need, ...(c.includes("sector") ? ["sector"] : [])]);
  };
  const reset = () => { setQ(EMPTY); setPreset(null); setSearch(""); };

  const building = tbl?.status === "building";
  const nActive = activeCount(q);
  const colDefs = cols.filter((c) => c === "sector" || FIELDS[c]);

  return (
    <div className="stack">
      <div className="scr-head">
        <h1>All Stocks <span className="faint">({building && !rows.length ? "…" : IN(filtered.length)})</span></h1>
        <select className="select scr-scope" value={scope} onChange={(e) => { setScope(e.target.value); setOpen(null); }}>
          {(meta?.scopes ?? ["NIFTY 500"]).map((s) => <option key={s}>{s}</option>)}
        </select>
        <button className={`btn ${nActive ? "on" : ""}`} onClick={() => setDrawer(true)}>
          <Icon d="M3 5h18M6 12h12M10 19h4" /> Filters{nActive > 0 && <span className="scr-badge">{nActive}</span>}
        </button>
        <button className="btn ghost" title="Clear filters, preset and search" onClick={reset}><Icon d="M4 4v6h6M20 20v-6h-6M5.6 15A8 8 0 0 0 19 17M18.4 9A8 8 0 0 0 5 7" /></button>
        {preset && <span className="small muted">Preset: <span className="strong">{preset}</span></span>}
        <div className="scr-tools">
          <div className="scr-search">
            <Icon d="M11 18a7 7 0 1 1 0-14 7 7 0 0 1 0 14zM21 21l-5-5" />
            <input className="input" placeholder="Search" value={search} onChange={(e) => setSearch(e.target.value)} />
          </div>
          <div className="pop-wrap">
            <button className="btn ghost scr-link" onClick={() => setColMenu((o) => !o)}><Icon d="M4 6h16M4 12h16M4 18h16" /> Columns</button>
            {colMenu && <ColumnMenu cols={cols} setCols={setCols} onClose={() => setColMenu(false)} />}
          </div>
          <button className="btn ghost scr-link" disabled={!filtered.length} onClick={() => csv(filtered, colDefs)}><Icon d="M12 4v11m0 0l-4-4m4 4l4-4M5 20h14" /> Download</button>
        </div>
      </div>

      {err && <ErrorBox error={err} onRetry={() => fetchTable(true)} />}
      {building && (
        <div className="panel scr-progress">
          <div className="row between small">
            <span>{tbl!.phase === "prices" ? "Downloading price history for every stock…" : `Fetching fundamentals: ${tbl!.done} of ${tbl!.total || "…"} stocks`}</span>
            <span className="faint">First load of a universe takes a few minutes, then it's cached for 6 hours.</span>
          </div>
          <div className="bar" style={{ marginTop: 8 }}><span style={{ width: `${tbl!.total ? Math.max(3, (tbl!.done / tbl!.total) * (tbl!.phase === "prices" ? 100 : 92)) : 3}%` }} /></div>
        </div>
      )}

      {rows.length > 0 && (
        <div className="panel">
          <div className="table-wrap">
            <table className="t scr-table">
              <thead>
                <tr>
                  <th className="sticky sortable" onClick={() => sortBy("symbol")}>Instrument{arrow(q, "symbol")}</th>
                  {colDefs.map((c) => (
                    <th key={c} className={`sortable ${c === "sector" ? "" : "n"}`} title={FIELDS[c]?.help} onClick={() => sortBy(c)}>
                      {c === "sector" ? "Sector" : FIELDS[c].short ?? FIELDS[c].label}{arrow(q, c)}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {shown.map((r) => (
                  <Fragment key={r.symbol}>
                    <tr className={`click ${open === r.symbol ? "scr-open" : ""}`} onClick={() => setOpen((o) => (o === r.symbol ? null : r.symbol))}>
                      <td className="sticky">
                        <div className="scr-inst">
                          <span className="strong">{r.symbol}</span>
                          <span className={`scr-chev ${open === r.symbol ? "up" : ""}`}><Icon d="M6 9l6 6 6-6" /></span>
                        </div>
                      </td>
                      {colDefs.map((c) => <Cell key={c} r={r} c={c} />)}
                    </tr>
                    {open === r.symbol && (
                      <tr className="scr-detail-row"><td colSpan={colDefs.length + 1}><Detail r={r} /></td></tr>
                    )}
                  </Fragment>
                ))}
              </tbody>
            </table>
          </div>
          {!filtered.length && (
            <div className="scr-empty">
              No stock matches these filters. <EmptyHint rows={rows} q={q} search={search} />
              <button className="btn sm" style={{ marginLeft: 8 }} onClick={reset}>Clear filters</button>
            </div>
          )}
          <div className="scr-foot">
            <span className="small muted">Showing {filtered.length ? `${IN((page - 1) * size + 1)}–${IN(Math.min(page * size, filtered.length))}` : 0} of {IN(filtered.length)}
              <span className="faint"> · last session {lastDate(rows)}</span></span>
            <div className="row">
              <span className="small muted">Show</span>
              <select className="select scr-size" value={size} onChange={(e) => setSize(Number(e.target.value))}>{[25, 50, 100].map((s) => <option key={s}>{s}</option>)}</select>
              <button className="btn sm ghost" disabled={page === 1} onClick={() => setPage(1)}>«</button>
              <button className="btn sm ghost" disabled={page === 1} onClick={() => setPage((p) => p - 1)}>‹</button>
              <span className="small muted">Page</span>
              <input className="input scr-page" value={page} onChange={(e) => { const v = Number(e.target.value); if (v >= 1 && v <= pages) setPage(v); }} />
              <span className="small muted">of {pages}</span>
              <button className="btn sm ghost" disabled={page === pages} onClick={() => setPage((p) => p + 1)}>›</button>
              <button className="btn sm ghost" disabled={page === pages} onClick={() => setPage(pages)}>»</button>
            </div>
          </div>
        </div>
      )}

      {drawer && (
        <Drawer q={q} setQ={(x) => { setQ(x); setPreset(null); }} sectors={sectors} rows={rows} llm={!!meta?.llm_configured}
          onPreset={applyPreset} onClose={() => setDrawer(false)} />
      )}
    </div>
  );
}

/* ------------------------------------------------------------------ table pieces */
function arrow(q: Query, k: string) {
  return q.sort.key === k ? (q.sort.dir === 1 ? " ↑" : " ↓") : "";
}
function lastDate(rows: Row[]) {
  const d = rows.map((r) => r.last_date as string).filter(Boolean).sort().pop();
  return d ? new Date(d).toLocaleDateString("en-IN", { day: "numeric", month: "short" }) : "—";
}

function Cell({ r, c }: { r: Row; c: string }) {
  if (c === "sector") return <td className="scr-sector">{r.sector ?? "—"}</td>;
  const f = FIELDS[c];
  const v = n(r, c);
  if (c === "peer_score") return <td className="n"><div style={{ width: 70, marginLeft: "auto" }}><ScoreBar value={v} /></div></td>;
  return <td className={`n ${f.tone ? toneOf(v) : ""}`}>{v === null ? <span className="faint">—</span> : f.fmt(v)}</td>;
}

function Item({ l, children }: { l: string; children: ReactNode }) {
  return <div className="scr-kv"><span>{l}</span><span>{children}</span></div>;
}

function Detail({ r }: { r: Row }) {
  const v = (k: string) => n(r, k);
  const show = (k: string, fmt: (x: number) => string = FIELDS[k]?.fmt ?? f2, tone = false) => {
    const x = v(k);
    return <span className={tone ? toneOf(x) : ""}>{x === null ? "—" : fmt(x)}</span>;
  };
  const pct2 = (x: number) => `${IN(x, 2)}%`;
  return (
    <div className="scr-detail">
      <div className="scr-cards">
        <div className="scr-card">
          <h4>Instrument</h4>
          <Item l="Name">{r.name}</Item>
          <Item l="ISIN"><span className="mono">{r.isin ?? "—"}</span></Item>
          <Item l="Sector">{r.sector ?? "—"}</Item>
          <Item l="Industry">{(r.industry as string) ?? "—"}</Item>
          <Item l="Market Cap (Cr)">{show("mcap_cr")} {r.cap && <span className="scr-cap" title={capHelp[r.cap]}>{r.cap}</span>}</Item>
        </div>
        <div className="scr-card">
          <h4>Fundamentals</h4>
          <Item l="P/E Ratio">{show("pe")}</Item>
          <Item l="Return on Equity">{show("roe", pct2)}{r.roe_source === "annual accounts" && <span className="faint" title="Yahoo had no ROE; computed from the latest annual net profit ÷ equity"> *</span>}</Item>
          <Item l="Debt to Equity">{show("de")}</Item>
          <Item l="Dividend Yield">{show("div_yield", pct2, true)}</Item>
          <Item l="Free Cash Flow (Cr)">{show("fcf_cr", (x) => IN(x, 2), true)}</Item>
        </div>
        <div className="scr-card">
          <h4>Price & volume</h4>
          <Item l="Last Price">{show("last")}</Item>
          <Item l="Volume">{show("volume", (x) => IN(x))}</Item>
          <Item l="Change">{show("chg", (x) => `${x > 0 ? "+" : ""}${IN(x, 2)}`, true)}</Item>
          <Item l="Change %">{show("chg_pct", pc, true)}</Item>
          <Item l="1Y Return">{show("ret_1y", pc, true)}</Item>
        </div>
        <div className="scr-card">
          <h4>Growth</h4>
          <Item l="Revenue Growth YoY">{show("rev_growth", pct2, true)}</Item>
          <Item l="Profit Growth YoY">{show("eps_growth", pct2, true)}</Item>
          <Item l="Net Margin">{show("net_margin", pct2)}</Item>
          <Item l="3Y CAGR">{show("ret_3y", pc, true)}</Item>
          <Item l="Score">{v("peer_score") === null ? "—" : `${IN(v("peer_score")!)} / 100`}</Item>
        </div>
      </div>
      <div className="scr-ranges">
        <div className="scr-range-end"><span className="faint small">52 Week Low</span><span className="strong">{show("w52_low")}</span></div>
        <div className="scr-range-mid">
          <div className="row between small"><span><span className="faint">Open</span> {show("open")}</span><span><span className="faint">Prev. Close</span> {show("prev_close")}</span></div>
          <RangeBar lo={v("low")} hi={v("high")} at={v("last")} marks={[v("open"), v("prev_close")]} />
          <div className="row between small"><span><span className="faint">Low</span> {show("low")}</span><span><span className="faint">High</span> {show("high")}</span></div>
          <div className="faint small" style={{ marginTop: 10 }}>52-week range</div>
          <RangeBar lo={v("w52_low")} hi={v("w52_high")} at={v("last")} />
        </div>
        <div className="scr-range-end right"><span className="faint small">52 Week High</span><span className="strong">{show("w52_high")}</span></div>
      </div>
      <div className="row" style={{ marginTop: 12 }}>
        <button className="btn sm" onClick={() => go("stock", r.symbol)}>Open stock analysis</button>
        <button className="btn sm" onClick={() => go("peers", r.symbol)}>Compare with peers</button>
        <span className="faint small">Last session {r.last_date ? new Date(r.last_date as string).toLocaleDateString("en-IN", { day: "numeric", month: "short", year: "numeric" }) : "—"} · prices from Yahoo Finance</span>
      </div>
    </div>
  );
}

function RangeBar({ lo, hi, at, marks = [] }: { lo: number | null; hi: number | null; at: number | null; marks?: (number | null)[] }) {
  if (lo === null || hi === null || hi <= lo) return <div className="scr-rbar" />;
  const p = (x: number) => `${Math.min(100, Math.max(0, ((x - lo) / (hi - lo)) * 100))}%`;
  return (
    <div className="scr-rbar">
      {at !== null && <span className="fill" style={{ width: p(at) }} />}
      {marks.filter(isNum).map((m, i) => <span key={i} className="mark" style={{ left: p(m) }} />)}
      {at !== null && <span className="at" style={{ left: p(at) }} title={`Last ${f2(at)}`} />}
    </div>
  );
}

function EmptyHint({ rows, q, search }: { rows: Row[]; q: Query; search: string }) {
  const parts: string[] = [];
  for (const [k, rg] of Object.entries(q.ranges)) {
    if (rg.min === undefined && rg.max === undefined) continue;
    const alone = rows.filter((r) => matches(r, { ...EMPTY, ranges: { [k]: rg } }, "")).length;
    if (alone === 0) parts.push(`${FIELDS[k]?.label ?? k} alone matches none`);
  }
  if (search && !rows.some((r) => matches(r, EMPTY, search))) parts.push(`nothing is named "${search}"`);
  return parts.length ? <span className="down">{parts.join(" · ")}.</span> : <span className="muted">Each filter matches something, but not all together. Loosen one.</span>;
}

function ColumnMenu({ cols, setCols, onClose }: { cols: string[]; setCols: (f: (c: string[]) => string[]) => void; onClose: () => void }) {
  const ref = useRef<HTMLDivElement>(null);
  useEffect(() => {
    const h = (e: MouseEvent) => { if (ref.current && !ref.current.contains(e.target as Node)) onClose(); };
    document.addEventListener("mousedown", h);
    return () => document.removeEventListener("mousedown", h);
  }, [onClose]);
  const all = [...Object.keys(FIELDS), "sector"];
  return (
    <div className="pop scr-colmenu" ref={ref}>
      <div className="row between"><span className="strong small">Columns</span><button className="btn sm ghost" onClick={() => setCols(() => DEFAULT_COLS)}>Default</button></div>
      <div className="scr-colgrid">
        {all.map((c) => (
          <label key={c} className="check">
            <input type="checkbox" checked={cols.includes(c)} onChange={() => setCols((x) => (x.includes(c) ? x.filter((y) => y !== c) : [...x, c]))} />
            {c === "sector" ? "Sector" : FIELDS[c].label}
          </label>
        ))}
      </div>
    </div>
  );
}

/* ------------------------------------------------------------------ filter drawer */
function Drawer(props: {
  q: Query; setQ: (q: Query) => void; sectors: string[]; rows: Row[]; llm: boolean;
  onPreset: (p: Preset) => void; onClose: () => void;
}) {
  const { q, setQ, onClose } = props;
  const [tab, setTab] = useState<"Filters" | "Presets">("Filters");
  const [pcat, setPcat] = useState("Fundamentals");
  const [shownF, setShownF] = useState<string[]>(() => [...new Set([...DEFAULT_FILTERS, ...Object.keys(q.ranges)])]);
  const [openF, setOpenF] = useState<string | null>("mcap_cr");
  const [adding, setAdding] = useState(false);
  const [saved, setSaved] = useState<Saved[]>(() => load(LS.saved, []));
  const [nl, setNl] = useState("");
  const [nlBusy, setNlBusy] = useState(false);
  const [nlMsg, setNlMsg] = useState<string | null>(null);

  useEffect(() => {
    const h = (e: KeyboardEvent) => { if (e.key === "Escape") onClose(); };
    window.addEventListener("keydown", h);
    return () => window.removeEventListener("keydown", h);
  }, [onClose]);

  const setRange = (k: string, side: "min" | "max", val: string) => {
    const v = val === "" ? undefined : Number(val);
    if (v !== undefined && !Number.isFinite(v)) return;
    setQ({ ...q, ranges: { ...q.ranges, [k]: { ...q.ranges[k], [side]: v } } });
  };
  const removeF = (k: string) => {
    const rest = { ...q.ranges };
    delete rest[k];
    setQ({ ...q, ranges: rest });
    setShownF((s) => s.filter((x) => x !== k));
  };
  const persist = (next: Saved[]) => { setSaved(next); store(LS.saved, next); };
  const save = () => {
    const name = window.prompt("Name this query", `Query ${saved.length + 1}`);
    if (name) persist([...saved.filter((s) => s.name !== name), { ...q, name }]);
  };
  const askAI = async () => {
    if (!nl.trim()) return;
    setNlBusy(true);
    setNlMsg(null);
    try {
      const s = await post<{ industries: string[]; filters: { field: string; op: string; value: number | number[] }[]; sort_by?: string | null; ascending?: boolean; explanation?: string }>(
        "/api/screener/translate", { query: nl });
      const ranges: Record<string, Range> = {};
      const skipped: string[] = [];
      for (const f of s.filters) {
        if (!FIELDS[f.field]) { skipped.push(f.field); continue; }
        const r = (ranges[f.field] ??= {});
        if (f.op === "between" && Array.isArray(f.value)) { r.min = f.value[0]; r.max = f.value[1]; }
        else if (f.op === ">" || f.op === ">=") r.min = f.value as number;
        else if (f.op === "<" || f.op === "<=") r.max = f.value as number;
        else if (f.op === "=") { r.min = f.value as number; r.max = f.value as number; }
      }
      const sort = s.sort_by && FIELDS[s.sort_by] ? { key: s.sort_by, dir: (s.ascending ? 1 : -1) as 1 | -1 } : q.sort;
      setQ({ ranges, sectors: s.industries.filter((i) => props.sectors.includes(i)), caps: [], sort });
      setShownF((x) => [...new Set([...x, ...Object.keys(ranges)])]);
      setNlMsg((s.explanation || "Filters set.") + (skipped.length ? ` (Not available in this table: ${skipped.join(", ")}.)` : ""));
    } catch (e) {
      setNlMsg((e as Error).message);
    } finally {
      setNlBusy(false);
    }
  };

  const extent = (k: string) => {
    let lo = Infinity, hi = -Infinity;
    for (const r of props.rows) { const x = n(r, k); if (x !== null) { lo = Math.min(lo, x); hi = Math.max(hi, x); } }
    return lo === Infinity ? [0, 0] : [lo, hi];
  };
  const addable = Object.keys(FIELDS).filter((k) => !shownF.includes(k));
  const groups = [...new Set(addable.map((k) => FIELDS[k].group))];
  const nMatch = props.rows.filter((r) => matches(r, q, "")).length;

  return (
    <div className="scr-overlay" onMouseDown={(e) => { if (e.target === e.currentTarget) onClose(); }}>
      <aside className="scr-drawer">
        <div className="scr-tabs">
          {(["Filters", "Presets"] as const).map((t) => (
            <button key={t} className={tab === t ? "on" : ""} onClick={() => setTab(t)}>{t}</button>
          ))}
          <button className="btn ghost sm" style={{ marginLeft: "auto" }} onClick={onClose} aria-label="Close">✕</button>
        </div>

        {tab === "Filters" ? (
          <div className="scr-dbody">
            <nav className="scr-side">
              <button className="scr-newq" onClick={() => setQ(EMPTY)}>New query</button>
              <div className="scr-side-h">Saved queries</div>
              {saved.length === 0 ? <div className="faint small scr-side-empty">No saved queries yet</div> : saved.map((s) => (
                <div key={s.name} className="scr-saved">
                  <button onClick={() => { const { name: _ignored, ...rest } = s; void _ignored; setQ(rest); setShownF((x) => [...new Set([...x, ...Object.keys(rest.ranges)])]); }}>{s.name}</button>
                  <button className="faint" title="Delete" onClick={() => persist(saved.filter((x) => x.name !== s.name))}>✕</button>
                </div>
              ))}
            </nav>
            <div className="scr-flist">
              {props.llm && (
                <div className="scr-ai">
                  <input className="input" placeholder="Describe it, e.g. profitable mid-cap pharma with low debt" value={nl}
                    onChange={(e) => setNl(e.target.value)} onKeyDown={(e) => { if (e.key === "Enter") askAI(); }} />
                  <button className="btn sm" disabled={nlBusy || !nl.trim()} onClick={askAI}>{nlBusy ? "…" : "Ask AI"}</button>
                  {nlMsg && <div className="small muted" style={{ flexBasis: "100%" }}>{nlMsg}</div>}
                </div>
              )}
              <div className="scr-fhead">
                <span>Filters ({activeCount(q)})</span>
                <button className="btn ghost sm" disabled={!activeCount(q)} onClick={() => setQ({ ...EMPTY, sort: q.sort })}>Reset</button>
                <div className="pop-wrap">
                  <button className="btn sm" onClick={() => setAdding((a) => !a)}>+ Add filter</button>
                  {adding && (
                    <div className="pop scr-addmenu">
                      {groups.map((g) => (
                        <div key={g}>
                          <div className="scr-side-h">{g}</div>
                          {addable.filter((k) => FIELDS[k].group === g).map((k) => (
                            <button key={k} className="scr-addbtn" onClick={() => { setShownF((s) => [...s, k]); setOpenF(k); setAdding(false); }}>{FIELDS[k].label}</button>
                          ))}
                        </div>
                      ))}
                      {!addable.length && <span className="faint small">All filters added.</span>}
                    </div>
                  )}
                </div>
              </div>

              <Acc title="Sector" active={q.sectors.length > 0} open={openF === "sector"} onToggle={() => setOpenF((o) => (o === "sector" ? null : "sector"))}>
                <div className="chips">
                  {props.sectors.map((s) => (
                    <button key={s} className={`chip ${q.sectors.includes(s) ? "on" : ""}`}
                      onClick={() => setQ({ ...q, sectors: q.sectors.includes(s) ? q.sectors.filter((x) => x !== s) : [...q.sectors, s] })}>{s}</button>
                  ))}
                </div>
              </Acc>

              {shownF.map((k) => {
                const rg = q.ranges[k] ?? {};
                const [lo, hi] = extent(k);
                const isCap = k === "mcap_cr";
                return (
                  <Acc key={k} title={FIELDS[k].label} active={rg.min !== undefined || rg.max !== undefined || (isCap && q.caps.length > 0)}
                    open={openF === k} onToggle={() => setOpenF((o) => (o === k ? null : k))}
                    onRemove={DEFAULT_FILTERS.includes(k) ? undefined : () => removeF(k)}>
                    {isCap && (
                      <div className="chips" style={{ marginBottom: 10 }}>
                        {CAPS.map((c) => (
                          <button key={c} className={`chip ${q.caps.includes(c) ? "on" : ""}`} title={capHelp[c]}
                            onClick={() => setQ({ ...q, caps: q.caps.includes(c) ? q.caps.filter((x) => x !== c) : [...q.caps, c] })}>{c}</button>
                        ))}
                      </div>
                    )}
                    <div className="scr-minmax">
                      <label><span>Min</span><input className="input" type="number" placeholder={fmtPh(lo)} value={rg.min ?? ""} onChange={(e) => setRange(k, "min", e.target.value)} /></label>
                      <span className="faint">→</span>
                      <label><span>Max</span><input className="input" type="number" placeholder={fmtPh(hi)} value={rg.max ?? ""} onChange={(e) => setRange(k, "max", e.target.value)} /></label>
                    </div>
                    <div className="faint small" style={{ marginTop: 6 }}>Range in this universe: {fmtPh(lo)} to {fmtPh(hi)}{FIELDS[k].help ? ` · ${FIELDS[k].help}` : ""}</div>
                  </Acc>
                );
              })}
            </div>
          </div>
        ) : (
          <div className="scr-dbody">
            <nav className="scr-side">
              {Object.keys(PRESETS).map((c) => (
                <button key={c} className={`scr-pcat ${pcat === c ? "on" : ""}`} onClick={() => setPcat(c)}>{c}</button>
              ))}
            </nav>
            <div className="scr-flist">
              {PRESETS[pcat].map((p) => (
                <button key={p.name} className="scr-preset" onClick={() => props.onPreset(p)}>
                  <span className="strong">{p.name}</span>
                  <span className="small muted">{p.desc}</span>
                </button>
              ))}
            </div>
          </div>
        )}

        <div className="scr-dfoot">
          <span className="small muted">{IN(nMatch)} stocks match</span>
          <div className="row">
            <button className="btn" onClick={onClose}>Close</button>
            {tab === "Filters" && <button className="btn primary" disabled={!activeCount(q)} onClick={save}>Save</button>}
          </div>
        </div>
      </aside>
    </div>
  );
}

const capHelp: Record<string, string> = {
  Large: "Top 100 by market cap (SEBI definition), ranked within this universe",
  Mid: "Ranks 101-250 by market cap",
  Small: "Ranks 251-500 by market cap",
  Micro: "Below rank 500 (only in the wider universes)",
};
const fmtPh = (x: number) => (Math.abs(x) >= 1000 ? IN(Math.round(x)) : IN(x, 2));

function Acc(props: { title: string; active: boolean; open: boolean; onToggle: () => void; onRemove?: () => void; children: ReactNode }) {
  return (
    <div className={`scr-acc ${props.open ? "open" : ""}`}>
      <div className="scr-acc-h" onClick={props.onToggle}>
        <span className="scr-grip">⋮⋮</span>
        <span className="strong">{props.title}</span>
        {props.active && <span className="scr-dot" />}
        <span style={{ marginLeft: "auto" }} />
        {props.onRemove && <button className="btn ghost sm" title="Remove filter" onClick={(e) => { e.stopPropagation(); props.onRemove!(); }}>✕</button>}
        <span className={`scr-chev ${props.open ? "up" : ""}`}><Icon d="M6 9l6 6 6-6" /></span>
      </div>
      {props.open && <div className="scr-acc-b">{props.children}</div>}
    </div>
  );
}

function Icon({ d }: { d: string }) {
  return (
    <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden>
      <path d={d} />
    </svg>
  );
}
