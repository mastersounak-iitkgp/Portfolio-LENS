export type Check = { status: "ok" | "warn" | "none"; text: string; unverified: string[] } | null;

export type Meta = {
  llm_configured: boolean;
  model: string;
  profiles: Record<string, string>;
  slabs: number[];
  sources: Record<string, string>;
};

export type HoldingRow = {
  symbol: string; name: string; qty: number; avg: number; ltp: number; value: number; invested: number;
  pnl: number; pnl_pct: number; day_pct: number; weight: number; risk_pct: number | null; risk: string;
  sentiment: number | null; sentiment_label: string | null; score: number | null; scorecard: string | null;
  ai: string | null; final: string | null; agreement: string;
};

export type PortfolioResp = {
  broker: string;
  totals: { value: number; invested: number; pnl: number; pnl_pct: number; day: number; day_pct: number };
  glance: { buy: number; hold: number; sell: number; riskiest: string | null; biggest: string; biggest_pct: number };
  rows: HoldingRow[];
  chart: { d: string; port: number; bench: number | null }[];
};

export type Point = { point: string; evidence: string[] };
export type Opinion = {
  action: string; confidence: string; summary: string; positives: Point[]; negatives: Point[];
  better_alternative: string; watch: string; model: string; dropped_uncited: number; citations_corrected: number | null; check: Check; cited: string[];
};
export type Final = { action: string; agreement: string; note: string };

export type StockResp = {
  symbol: string; name: string; group: string;
  held: { qty: number; avg: number; ltp: number; pnl: number; pnl_pct: number } | null;
  verdict: {
    action: string; score: number; confidence: string; summary: string;
    pillars: { key: string; label: string; weight: number; score: number | null; reasons: { tone: string; text: string }[] }[];
  };
  sentiment: { label: string; score: number };
  opinion: Opinion | null; final: Final; llm_configured: boolean;
  price: { d: string; p: number; ma50: number | null; ma200: number | null }[];
  key_numbers: { label: string; value: string; note: string }[];
  yearly: FinRow[];
  quarterly: FinRow[];
  fin_meta: { yearly: FinMeta; quarterly: FinMeta; revenue_label: string; filings_api: string | null };
  crosscheck: { period: string; filing: string;
    revenue: { nse: number | null; yahoo: number | null; diff_pct: number | null };
    profit: { nse: number | null; yahoo: number | null; diff_pct: number | null } }[];
  filings: { date: string; subject: string; detail: string; pdf?: string }[];
  links: { nse: string; filings: string; screener: string };
  about: string | null;
};

export type FinRow = { period: string; revenue: number | null; profit: number | null; exceptional: number | null; link: string | null };
export type FinMeta = { source: string | null; basis: string | null };

export type GridItem = {
  symbol: string; name: string; kind: string; ret: number; vol: number; tag: string; why: string | null;
  ytm: number | null; explain: string;
};
export type RatioGroup = {
  name: string;
  columns: { col: string; label: string; hib: boolean | null; fmt: string; help: string }[];
  rows: { symbol: string; name: string; kind: string; values: Record<string, number | null> }[];
  median: Record<string, number | null>;
};
export type PeerAI = {
  verdict: string; summary: string; watch: string;
  strengths: { text: string; cites: string[] }[]; weaknesses: { text: string; cites: string[] }[];
  top_alternatives: { symbol: string; category?: string; reason: string; cites: string[] }[];
  dropped: number; citations_corrected: number | null; model: string; facts: string[]; check: Check;
};
export type PeersResp = {
  symbol: string; horizon: string; warning: string | null;
  header: { name: string; sector: string | null; industry: string | null; nse_industry: string | null; business: string | null;
    segments: string[]; n_stock: number; n_etf: number; n_bond: number };
  discovery: { steps: string[]; queries: string[]; fetched: string | null; model: string | null; mode: string | null;
    n_candidates: number; peers: { symbol: string; name: string; industry: string | null; sources: string | null; why: string | null }[];
    dropped: { raw: string; why: string }[] };
  scorecard: { overall: number | null; rank: number | null; of: number; groups: { name: string; value: number | null }[] };
  map: { points: { symbol: string; name: string; kind: string; x: number; y: number; sharpe: number | null }[];
    me: { x: number; y: number }; risk_band: [number, number]; ret_band: [number, number]; ret_similar_pts: number; risk_similar_pct: number };
  me: { ret: number; vol: number };
  grid: { risk: string; ret: string; title: string; tone: string; blurb: string; count: number; items: GridItem[] }[];
  ratios: RatioGroup[];
  ranks: { group: string; metric: string; you: string; median: string; best: string; rank: string }[];
  best_peers: string[]; perf_options: string[]; holding_value: number | null; ai: PeerAI | null; llm_configured: boolean;
};
