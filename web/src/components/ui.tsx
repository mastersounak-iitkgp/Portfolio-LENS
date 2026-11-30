import { ReactNode, useMemo, useState } from "react";
import remarkGfm from "remark-gfm";
import Markdown from "react-markdown";
import { isNum } from "../format";

export function Panel(props: {
  title?: ReactNode;
  actions?: ReactNode;
  children: ReactNode;
  flush?: boolean;
  accent?: "up" | "down" | "warn" | "blue";
  className?: string;
}) {
  return (
    <section className={`panel ${props.accent ? "accent-" + props.accent : ""} ${props.className ?? ""}`}>
      {(props.title || props.actions) && (
        <div className="panel-head">
          {typeof props.title === "string" ? <h3>{props.title}</h3> : props.title}
          {props.actions && <div className="row">{props.actions}</div>}
        </div>
      )}
      <div className={`panel-body ${props.flush ? "flush" : ""}`}>{props.children}</div>
    </section>
  );
}

export function Stat(props: { label: string; value: ReactNode; sub?: ReactNode; tone?: string; lg?: boolean }) {
  return (
    <div className={`stat ${props.lg ? "lg" : ""}`}>
      <div className="label">{props.label}</div>
      <div className={`value ${props.tone ?? ""}`}>{props.value}</div>
      {props.sub !== undefined && <div className={`sub ${props.tone ?? ""}`}>{props.sub}</div>}
    </div>
  );
}

const SIGNAL_TEXT: Record<string, string> = { BUY: "Buy", HOLD: "Hold", SELL: "Sell" };
export function Signal({ action, long }: { action?: string | null; long?: boolean }) {
  if (!action) return <span className="faint">—</span>;
  const label = long ? { BUY: "Buy / add", HOLD: "Hold", SELL: "Sell / reduce" }[action] ?? action : SIGNAL_TEXT[action] ?? action;
  return <span className={`badge ${action.toLowerCase()}`}>{label}</span>;
}

export function Loading({ text = "Loading" }: { text?: string }) {
  return (
    <div className="loading">
      <span className="spinner" />
      <span>{text}</span>
    </div>
  );
}

export function ErrorBox({ error, onRetry }: { error: string; onRetry?: () => void }) {
  return (
    <div className="alert error row between">
      <span>{error}</span>
      {onRetry && (
        <button className="btn sm" onClick={onRetry}>
          Retry
        </button>
      )}
    </div>
  );
}

export function Alert({ kind = "info", children }: { kind?: "info" | "warn" | "error"; children: ReactNode }) {
  return <div className={`alert ${kind}`}>{children}</div>;
}

export function Seg<T extends string | number>(props: {
  value: T;
  options: readonly T[];
  onChange: (v: T) => void;
  format?: (v: T) => string;
}) {
  return (
    <div className="seg" role="radiogroup">
      {props.options.map((o) => (
        <button key={String(o)} className={o === props.value ? "on" : ""} onClick={() => props.onChange(o)} role="radio" aria-checked={o === props.value}>
          {props.format ? props.format(o) : String(o)}
        </button>
      ))}
    </div>
  );
}

export function Tabs(props: { tabs: string[]; value: string; onChange: (v: string) => void }) {
  return (
    <div className="tabs" role="tablist">
      {props.tabs.map((t) => (
        <button key={t} className={t === props.value ? "on" : ""} onClick={() => props.onChange(t)} role="tab">
          {t}
        </button>
      ))}
    </div>
  );
}

export function Disclosure(props: { title: ReactNode; children: ReactNode; open?: boolean }) {
  return (
    <details className="disc" open={props.open}>
      <summary>{props.title}</summary>
      <div className="disc-body">{props.children}</div>
    </details>
  );
}

export function Md({ children }: { children: string }) {
  return (
    <div className="prose">
      <Markdown
        remarkPlugins={[remarkGfm]}
        components={{
          a: ({ href, children }) => (
            <a href={href} target="_blank" rel="noreferrer">
              {children}
            </a>
          ),
        }}
      >
        {children}
      </Markdown>
    </div>
  );
}

export function FactCheck({ check }: { check?: { status: string; text: string } | null }) {
  if (!check) return null;
  return <div className={`check-line ${check.status}`}>{check.text}</div>;
}

export function ScoreBar({ value, max = 100 }: { value: number | null | undefined; max?: number }) {
  const w = isNum(value) ? Math.max(0, Math.min(100, (value / max) * 100)) : 0;
  return (
    <div className="bar-cell">
      <div className="bar">
        <span style={{ width: `${w}%` }} />
      </div>
      <span className="nowrap" style={{ minWidth: 26, textAlign: "right" }}>
        {isNum(value) ? value.toFixed(0) : "–"}
      </span>
    </div>
  );
}

/* ------------------------------------------------------------------ sortable table */
export type Col<R> = {
  key: string;
  label: ReactNode;
  num?: boolean;
  sticky?: boolean;
  wrap?: boolean;
  title?: string;
  sort?: (r: R) => number | string | null | undefined;
  render: (r: R) => ReactNode;
  cls?: (r: R) => string;
};

export function DataTable<R>(props: {
  cols: Col<R>[];
  rows: R[];
  rowKey: (r: R, i: number) => string;
  onRowClick?: (r: R) => void;
  rowClass?: (r: R) => string;
  initialSort?: { key: string; dir: 1 | -1 };
  maxHeight?: number;
  footer?: ReactNode;
}) {
  const [sort, setSort] = useState(props.initialSort);
  const rows = useMemo(() => {
    if (!sort) return props.rows;
    const col = props.cols.find((c) => c.key === sort.key);
    if (!col?.sort) return props.rows;
    const f = col.sort;
    return [...props.rows].sort((a, b) => {
      const x = f(a), y = f(b);
      if (x === null || x === undefined) return 1;
      if (y === null || y === undefined) return -1;
      return (x < y ? -1 : x > y ? 1 : 0) * sort.dir;
    });
  }, [props.rows, props.cols, sort]);

  return (
    <div className="table-wrap" style={props.maxHeight ? { maxHeight: props.maxHeight, overflowY: "auto" } : undefined}>
      <table className="t">
        <thead>
          <tr>
            {props.cols.map((c) => (
              <th
                key={c.key}
                title={c.title}
                className={`${c.num ? "n" : ""} ${c.sticky ? "sticky" : ""} ${c.sort ? "sortable" : ""}`}
                onClick={
                  c.sort
                    ? () => setSort((s) => ({ key: c.key, dir: s?.key === c.key ? ((s.dir * -1) as 1 | -1) : c.num ? -1 : 1 }))
                    : undefined
                }
              >
                {c.label}
                {sort?.key === c.key ? (sort.dir === 1 ? " ↑" : " ↓") : ""}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((r, i) => (
            <tr
              key={props.rowKey(r, i)}
              className={`${props.onRowClick ? "click" : ""} ${props.rowClass?.(r) ?? ""}`}
              onClick={props.onRowClick ? () => props.onRowClick!(r) : undefined}
            >
              {props.cols.map((c) => (
                <td key={c.key} className={`${c.num ? "n" : ""} ${c.sticky ? "sticky" : ""} ${c.wrap ? "wrap" : ""} ${c.cls?.(r) ?? ""}`}>
                  {c.render(r)}
                </td>
              ))}
            </tr>
          ))}
          {props.footer}
        </tbody>
      </table>
    </div>
  );
}
