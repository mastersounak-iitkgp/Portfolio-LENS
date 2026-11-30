export type Num = number | null | undefined;

export const isNum = (x: unknown): x is number => typeof x === "number" && Number.isFinite(x);

/** Indian digit grouping: ₹12,34,567 */
export function inr(x: Num, decimals?: number): string {
  if (!isNum(x)) return "—";
  // small amounts (e.g. a ₹145.50 portfolio, +₹0.59 P&L) keep their paise; large ones are shown in whole rupees
  if (decimals === undefined) decimals = Math.abs(x) < 10000 ? 2 : 0;
  const neg = x < 0;
  const [whole, frac] = Math.abs(x).toFixed(decimals).split(".");
  let w = whole;
  if (w.length > 3) {
    const tail = w.slice(-3);
    let head = w.slice(0, -3);
    const parts: string[] = [];
    while (head.length > 2) {
      parts.unshift(head.slice(-2));
      head = head.slice(0, -2);
    }
    if (head) parts.unshift(head);
    w = [...parts, tail].join(",");
  }
  const s = `₹${w}${frac ? "." + frac : ""}`;
  return neg ? `-${s}` : s;
}

export function pct(x: Num, d = 1, sign = true): string {
  if (!isNum(x)) return "—";
  return `${sign && x > 0 ? "+" : ""}${x.toFixed(d)}%`;
}

export function num(x: Num, d = 1, suffix = ""): string {
  return isNum(x) ? `${x.toFixed(d)}${suffix}` : "—";
}

export function signed(x: Num, d = 2): string {
  if (!isNum(x)) return "—";
  return `${x > 0 ? "+" : ""}${x.toFixed(d)}`;
}

/** Minimal printf for the server's "%+.1f" / "%.2f" / "%.0f" formats. */
export function printf(fmt: string, x: Num): string {
  if (!isNum(x)) return "–";
  const m = /^%(\+)?\.(\d)f$/.exec(fmt);
  if (!m) return String(x);
  const s = x.toFixed(Number(m[2]));
  if (Number(m[2]) === 0 && Math.abs(x) >= 1000) return (m[1] && x > 0 ? "+" : "") + Math.round(x).toLocaleString("en-IN");
  return m[1] && x > 0 ? `+${s}` : s;
}

export const tone = (x: Num) => (!isNum(x) || x === 0 ? "" : x > 0 ? "up" : "down");

export function shortDate(d: string): string {
  const dt = new Date(d);
  return dt.toLocaleDateString("en-IN", { month: "short", year: "2-digit" });
}

export function longDate(d: string): string {
  const dt = new Date(d);
  return dt.toLocaleDateString("en-IN", { day: "2-digit", month: "short", year: "numeric" });
}

export function compactInr(x: Num): string {
  if (!isNum(x)) return "—";
  const a = Math.abs(x);
  if (a >= 1e7) return `₹${(x / 1e7).toFixed(2)} cr`;
  if (a >= 1e5) return `₹${(x / 1e5).toFixed(2)} L`;
  return inr(x);
}
