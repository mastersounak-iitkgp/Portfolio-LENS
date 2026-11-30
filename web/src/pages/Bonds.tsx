import { qs, useApi } from "../api";
import { Alert, Col, DataTable, Disclosure, ErrorBox, Loading, Panel, Stat } from "../components/ui";
import { inr, num, pct } from "../format";
import { useSettings } from "../settings";

type Row = {
  symbol: string; series: string; isin: string; issuer: string; label: string | null; nse_name: string;
  coupon_pct: number | null; face_value: number | null; maturity: string | null; years_left: number | null;
  price: number | null; price_date: string | null; price_source: string | null; rating: string | null;
  ytm_pct: number | null; tax_equivalent_yield_pct: number | null; current_yield_pct: number | null;
  duration: number | null; price_volatility_pct: number | null; ex_date_last: string | null; ex_drop: number | null;
  next_coupon: string | null; days_traded_20: number; value_traded_20_cr: number; status: string; in_set: boolean;
};
type Resp = {
  slab: number; available: boolean; n_set?: number; rows: Row[]; best: { label: string; ytm: number; tey: number } | null;
  port_ret_1y: number; keep_vol: number; ytm_range?: [number, number]; swing_range?: [number, number]; move_pp: number;
  sources: { bhavcopy: string | null; master: string; live: string; live_timestamp: string | null; bhavcopy_date: string | null; master_fetched_on: string | null };
  rules: { min_days_traded: number; guard_days: number; max_price_age: number };
};

const d = (s: string | null) => (s ? new Date(s).toLocaleDateString("en-IN", { day: "2-digit", month: "short", year: "numeric" }) : "—");

export default function Bonds() {
  const { source, slab } = useSettings();
  const { data: b, error, loading, reload } = useApi<Resp>(`/api/bonds${qs({ source, slab })}`);
  if (error) return <ErrorBox error={error} onRetry={reload} />;
  if (loading || !b) return <Loading text="Reading NSE's bond quotes, debt master and 13 months of official closes" />;

  const set = b.rows.filter((r) => r.in_set);
  const other = b.rows.filter((r) => !r.in_set);
  const ident: Col<Row> = {
    key: "bond", label: "Bond", sticky: true, sort: (r) => r.label ?? r.symbol,
    render: (r) => (<div><div className="strong">{r.label ?? r.symbol}</div><div className="small muted">{r.symbol} · {r.isin}</div></div>),
  };
  const cols: Col<Row>[] = [
    ident,
    { key: "issuer", label: "Issuer (NSE master)", render: (r) => <span className="small">{r.issuer}</span> },
    { key: "name", label: "NSE instrument name", title: "Official name in NSE's bhavcopy; it states the bond is tax-free", render: (r) => <span className="mono small">{r.nse_name}</span> },
    { key: "cpn", label: "Coupon %", num: true, sort: (r) => r.coupon_pct, render: (r) => num(r.coupon_pct, 2) },
    { key: "fv", label: "Face value", num: true, render: (r) => inr(r.face_value) },
    { key: "mat", label: "Matures", sort: (r) => r.maturity, render: (r) => d(r.maturity) },
    { key: "px", label: "Price", num: true, sort: (r) => r.price, title: "Last traded price, which includes accrued interest",
      render: (r) => (<div><div>{num(r.price, 2)}</div><div className="small faint">{r.price_source?.startsWith("NSE live") ? "live" : d(r.price_date)}</div></div>) },
    { key: "ytm", label: "Yield (YTM) %", num: true, sort: (r) => r.ytm_pct, title: "Calculated from the NSE price and cash flows", render: (r) => <span className="strong">{num(r.ytm_pct, 2)}</span> },
    { key: "tey", label: `Equal taxable % (${b.slab}% slab)`, num: true, sort: (r) => r.tax_equivalent_yield_pct, render: (r) => <span className="up">{num(r.tax_equivalent_yield_pct, 2)}</span> },
    { key: "cy", label: "Current yield %", num: true, sort: (r) => r.current_yield_pct, title: "Coupon ÷ price", render: (r) => num(r.current_yield_pct, 2) },
    { key: "dur", label: "Duration", num: true, sort: (r) => r.duration, render: (r) => num(r.duration, 2) },
    { key: "swing", label: "Price swing ±%", num: true, sort: (r) => r.price_volatility_pct, title: `Duration × ${b.move_pp} pp (assumption)`, render: (r) => num(r.price_volatility_pct, 1) },
    { key: "ex", label: "Last ex-interest", title: "Detected from the price drop in NSE closes", render: (r) => (<div><div>{d(r.ex_date_last)}</div><div className="small faint">drop ₹{num(r.ex_drop, 2)}</div></div>) },
    { key: "liq", label: "Days traded (of 20)", num: true, sort: (r) => r.days_traded_20, render: (r) => r.days_traded_20 },
    { key: "rating", label: "Rating", render: (r) => <span className="small muted">{r.rating ?? "—"}</span> },
  ];
  const otherCols: Col<Row>[] = [
    ident,
    { key: "issuer", label: "Issuer", render: (r) => <span className="small">{r.issuer || "—"}</span> },
    { key: "cpn", label: "Coupon %", num: true, render: (r) => num(r.coupon_pct, 2) },
    { key: "mat", label: "Matures", render: (r) => d(r.maturity) },
    { key: "px", label: "Last price", num: true, render: (r) => (r.price ? `${num(r.price, 2)} · ${d(r.price_date)}` : "—") },
    { key: "liq", label: "Days traded (of 20)", num: true, render: (r) => r.days_traded_20 },
    { key: "why", label: "Why no yield is shown", wrap: true, render: (r) => <span className="small muted">{r.in_set ? "" : r.status === "ok" ? `Traded on fewer than ${b.rules.min_days_traded} of the last 20 days` : r.status}</span> },
  ];

  return (
    <div className="stack">
      <div className="page-head">
        <div>
          <h1>Tax-free bonds</h1>
          <p>Bonds whose official NSE name states they are tax-free, priced live from NSE. Interest is exempt from income tax and face value is repaid at maturity. None have been issued since 2016, so they are bought on the exchange from other investors.</p>
        </div>
      </div>

      {!b.available || !b.best ? (
        <Alert kind="error">NSE's bond data couldn't be loaded and there is no cached copy, so no bond is shown. Nothing is filled in from other sources.</Alert>
      ) : (
        <>
          <div className="grid g3">
            <Panel><Stat lg label="Highest verified tax-free yield" value={`${b.best.ytm.toFixed(2)}%`} sub={b.best.label} /></Panel>
            <Panel><Stat lg label={`Equal taxable return at ${b.slab}% slab`} value={`${b.best.tey.toFixed(2)}%`} sub={`${b.best.ytm.toFixed(2)}% ÷ (1 − ${b.slab}%)`} /></Panel>
            <Panel><Stat lg label="Your stocks, past year" value={pct(b.port_ret_1y)} tone={b.port_ret_1y >= 0 ? "up" : "down"} sub={`Risk ±${b.keep_vol.toFixed(0)}% a year`} /></Panel>
          </div>

          <Panel title={`Verified yields · ${set.length} bonds (used in Peers and Strategies)`} flush>
            <DataTable cols={cols} rows={set} rowKey={(r) => r.symbol + r.series} initialSort={{ key: "tey", dir: -1 }} />
          </Panel>
        </>
      )}

      {other.length > 0 && (
        <Disclosure title={`Other tax-free bonds listed on NSE · ${other.length} without a reliable yield`}>
          <p className="small muted" style={{ marginBottom: 10 }}>These are listed for completeness. A yield is shown only when every input can be verified from NSE data; otherwise the reason is given.</p>
          <DataTable cols={otherCols} rows={other} rowKey={(r) => r.symbol + r.series} maxHeight={480} />
        </Disclosure>
      )}

      <Panel title="Sources and method">
        <div className="grid g2" style={{ gap: 20 }}>
          <div>
            <div className="small muted strong" style={{ marginBottom: 6 }}>DATA (ALL FROM NSE)</div>
            <ul className="small" style={{ margin: 0, paddingLeft: 18, display: "grid", gap: 6 }}>
              <li><span className="strong">Which bonds are tax-free:</span> NSE's official instrument name in the daily bhavcopy must state "TAX FREE" or "TF". Issuer names are never used to guess.</li>
              <li><span className="strong">Issuer, coupon, face value, maturity:</span> <a href={b.sources.master} target="_blank" rel="noreferrer">NSE debt security master (DEBT.csv)</a>{b.sources.master_fetched_on && `, fetched ${b.sources.master_fetched_on}`}.</li>
              <li><span className="strong">Price:</span> <a href={b.sources.live} target="_blank" rel="noreferrer">NSE live bond quotes</a>{b.sources.live_timestamp && ` (${b.sources.live_timestamp})`} when the bond traded today, otherwise the latest <a href={b.sources.bhavcopy ?? "#"} target="_blank" rel="noreferrer">official bhavcopy close</a>.</li>
              <li><span className="strong">Rating:</span> only where NSE's live feed states it.</li>
            </ul>
          </div>
          <div>
            <div className="small muted strong" style={{ marginBottom: 6 }}>CALCULATED</div>
            <ul className="small" style={{ margin: 0, paddingLeft: 18, display: "grid", gap: 6 }}>
              <li>NSE quotes these bonds including accrued interest: on the ex-interest date the price falls by about one coupon (for example 876HUDCO28 fell from ₹1,144.02 to ₹1,051.37 on 1 Oct 2026, against an ₹87.60 coupon). The last price is therefore the full amount paid.</li>
              <li>Each bond's ex-interest date is detected from that drop in 13 months of NSE closes; interest is then taken as annual on that date, with a pro-rata final payment at maturity.</li>
              <li>Yield to maturity is the return that equates those cash flows with the price. It is not shown when the interest date can't be located, the next one is within {b.rules.guard_days} days, the last trade is over {b.rules.max_price_age} days old, or the yield moves more than 0.5 pp if the interest date shifts by ±45 days (common close to maturity).</li>
              <li>Equal taxable yield = yield ÷ (1 − slab). Price swing = duration × an assumed {b.move_pp} pp yearly move in market yields.</li>
            </ul>
          </div>
        </div>
      </Panel>

      {b.ytm_range && b.swing_range && (
        <Disclosure title="Bonds vs your stocks · the trade-off in numbers">
          <ul className="small" style={{ margin: 0, paddingLeft: 18, display: "grid", gap: 6 }}>
            <li><span className="strong">Return:</span> these bonds yield {b.ytm_range[0].toFixed(2)}–{b.ytm_range[1].toFixed(2)}% tax-free at today's NSE prices if held to maturity; your stocks returned {pct(b.port_ret_1y)} over the past year, which can go either way.</li>
            <li><span className="strong">Risk:</span> your portfolio's expected swing is ±{b.keep_vol.toFixed(0)}% a year; these bonds' price swing is ±{b.swing_range[0].toFixed(1)}–{b.swing_range[1].toFixed(1)}% (calculated) and only matters if you sell before maturity.</li>
            <li><span className="strong">Liquidity:</span> many series trade only a few times a month; the "days traded" column shows how often.</li>
            <li><span className="strong">Tax on selling early:</span> gains from selling a listed bond before maturity are taxable. Check current rules.</li>
          </ul>
        </Disclosure>
      )}
    </div>
  );
}
