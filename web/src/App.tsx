import { useEffect, useRef, useState } from "react";
import { clearMemo, post, qs, useApi } from "./api";
import { inr, pct, tone } from "./format";
import { href, useRoute } from "./router";
import { useSettings } from "./settings";
import { Seg } from "./components/ui";
import Overview from "./pages/Overview";
import Peers from "./pages/Peers";
import Screener from "./pages/Screener";
import Strategies from "./pages/Strategies";
import Bonds from "./pages/Bonds";
import Stock from "./pages/Stock";
import Chat from "./pages/Chat";
import type { Meta, PortfolioResp } from "./types";

const NAV: [string, string][] = [
  ["overview", "Portfolio"],
  ["stock", "Stock"],
  ["peers", "Peers"],
  ["screener", "Screener"],
  ["strategies", "Strategies"],
  ["bonds", "Tax-free bonds"],
  ["chat", "Ask AI"],
];

function SettingsMenu({ meta }: { meta?: Meta }) {
  const s = useSettings();
  const [open, setOpen] = useState(false);
  const ref = useRef<HTMLDivElement>(null);
  useEffect(() => {
    const on = (e: MouseEvent) => ref.current && !ref.current.contains(e.target as Node) && setOpen(false);
    document.addEventListener("mousedown", on);
    return () => document.removeEventListener("mousedown", on);
  }, []);
  const profiles = meta ? Object.keys(meta.profiles) : ["Conservative", "Balanced", "Growth"];
  return (
    <div className="pop-wrap" ref={ref}>
      <button className="btn sm" onClick={() => setOpen((o) => !o)} aria-expanded={open}>
        Settings
      </button>
      {open && (
        <div className="pop">
          <div className="field">
            <label>Broker connection</label>
            <select className="select" value={s.source} onChange={(e) => s.set({ source: e.target.value as "mock" | "kite" | "angel" })}>
              <option value="mock">Zerodha — evaluation portfolio</option>
              <option value="kite">Zerodha Kite — live</option>
              <option value="angel">Angel One — live</option>
            </select>
            <span className="small faint">
              {s.source === "kite"
                ? <>Holdings from your Zerodha account, prices from Yahoo Finance. <a href="/api/kite/login">Log in to Zerodha</a> (once a day).</>
                : s.source === "angel"
                  ? "Holdings from your Angel One account (logs in automatically), prices from Yahoo Finance."
                  : "Evaluation portfolio: real NSE stocks and live prices, fixed quantities."}
            </span>
          </div>
          <div className="field">
            <label>Income-tax slab</label>
            <Seg value={s.slab} options={meta?.slabs ?? [0, 5, 10, 15, 20, 25, 30]} onChange={(v) => s.set({ slab: v })} format={(v) => `${v}%`} />
            <span className="small faint">Used to compare tax-free bonds with taxable returns.</span>
          </div>
          <div className="field">
            <label>Risk appetite</label>
            <Seg value={s.profile} options={profiles} onChange={(v) => s.set({ profile: v })} />
            <span className="small faint">{meta?.profiles[s.profile]}</span>
          </div>
          <div className="field">
            <label>Theme</label>
            <Seg value={s.theme} options={["dark", "light"] as const} onChange={(v) => s.set({ theme: v })} format={(v) => (v === "dark" ? "Dark" : "Light")} />
          </div>
        </div>
      )}
    </div>
  );
}

function Ticker() {
  const { source } = useSettings();
  const { data, error } = useApi<PortfolioResp>(`/api/portfolio${qs({ source })}`);
  const t = data?.totals;
  const cell = (label: string, value: string, sub?: string, cls = "") => (
    <div className="stat">
      <div className="label">{label}</div>
      <div className={`value ${cls}`}>{value}</div>
      {sub && <div className={`sub ${cls}`}>{sub}</div>}
    </div>
  );
  return (
    <div className="ticker">
      <div className="ticker-inner">
        {t ? (
          <>
            {cell("Current value", inr(t.value))}
            {cell("Invested", inr(t.invested))}
            {cell("Total P&L", (t.pnl > 0 ? "+" : "") + inr(t.pnl), pct(t.pnl_pct, 2), tone(t.pnl))}
            {cell("Today", (t.day > 0 ? "+" : "") + inr(t.day), pct(t.day_pct, 2), tone(t.day))}
            <div className="src">{data?.broker} · {data?.broker?.includes("Kite") ? "prices from Zerodha Kite" : "live NSE/BSE prices (Yahoo Finance)"}</div>
          </>
        ) : error ? (
          <div className="small down" style={{ gridColumn: "1 / -1" }}>
            {error}
            {source === "kite" && /log in|expired|not connected/i.test(error) && (
              <> <a className="btn sm" href="/api/kite/login">Connect Zerodha</a></>
            )}
          </div>
        ) : (
          [0, 1, 2, 3].map((i) => (
            <div key={i} className="stat">
              <div className="skeleton" style={{ width: 70, height: 9 }} />
              <div className="skeleton" style={{ width: 110, height: 16, marginTop: 6 }} />
            </div>
          ))
        )}
      </div>
    </div>
  );
}

export default function App() {
  const route = useRoute();
  const page = route[0];
  const { data: meta } = useApi<Meta>("/api/meta");
  const [refreshing, setRefreshing] = useState(false);
  const [epoch, setEpoch] = useState(0);

  const refresh = async () => {
    setRefreshing(true);
    try {
      await post("/api/refresh");
    } finally {
      clearMemo();
      setEpoch((e) => e + 1);
      setRefreshing(false);
    }
  };

  let body;
  switch (page) {
    case "stock": body = <Stock symbol={route[1]} />; break;
    case "peers": body = <Peers symbol={route[1]} />; break;
    case "screener": body = <Screener />; break;
    case "strategies": body = <Strategies />; break;
    case "bonds": body = <Bonds />; break;
    case "chat": body = <Chat />; break;
    default: body = <Overview />;
  }

  return (
    <div key={epoch}>
      <header className="topbar">
        <div className="topbar-inner">
          <div className="brand">
            Portfolio Lens <span>NSE · BSE</span>
          </div>
          <nav className="nav">
            {NAV.map(([k, label]) => (
              <a key={k} href={href(k)} className={page === k || (k === "overview" && !NAV.some(([n]) => n === page)) ? "active" : ""}>
                {label}
              </a>
            ))}
          </nav>
          <div className="top-actions">
            <button className="btn sm ghost" onClick={refresh} disabled={refreshing} title="Clear caches and reload all data">
              {refreshing ? "Refreshing" : "Refresh"}
            </button>
            <SettingsMenu meta={meta} />
          </div>
        </div>
      </header>
      <Ticker />
      <main>{body}</main>
    </div>
  );
}
