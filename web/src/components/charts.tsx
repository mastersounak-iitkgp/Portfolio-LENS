import { ReactNode } from "react";
import {
  Bar, BarChart, CartesianGrid, Cell, LabelList, Legend, Line, LineChart, ReferenceArea, ReferenceLine,
  ResponsiveContainer, Scatter, ScatterChart, Tooltip, XAxis, YAxis, ZAxis,
} from "recharts";
import { shortDate, longDate } from "../format";
import { usePalette } from "../settings";

export type LineSeries = { key: string; name: string; color: string; width?: number; dash?: string };

function useAxis() {
  const c = usePalette();
  return {
    c,
    tick: { fill: c.muted, fontSize: 11 },
    axisLine: { stroke: c.border },
    tooltip: {
      contentStyle: { background: c.panel, border: `1px solid ${c.border}`, borderRadius: 6, fontSize: 12, color: c.text },
      labelStyle: { color: c.muted, marginBottom: 4 },
      itemStyle: { padding: 0 },
    },
  };
}

export function TimeChart(props: {
  data: Record<string, unknown>[];
  series: LineSeries[];
  height?: number;
  yFormat?: (v: number) => string;
  refY?: { y: number; label?: string; color?: string }[];
  legend?: boolean;
}) {
  const { c, tick, axisLine, tooltip } = useAxis();
  const fmt = props.yFormat ?? ((v: number) => v.toFixed(0));
  return (
    <div className="chart" style={{ height: props.height ?? 300 }}>
      <ResponsiveContainer>
        <LineChart data={props.data} margin={{ top: 8, right: 12, left: 0, bottom: 0 }}>
          <CartesianGrid stroke={c.grid} vertical={false} />
          <XAxis dataKey="d" tick={tick} axisLine={axisLine} tickLine={false} tickFormatter={shortDate} minTickGap={40} />
          <YAxis tick={tick} axisLine={false} tickLine={false} width={56} tickFormatter={fmt} domain={["auto", "auto"]} />
          <Tooltip {...tooltip} labelFormatter={(l) => longDate(String(l))} formatter={(v: number, n) => [fmt(v), n]} />
          {props.legend !== false && <Legend wrapperStyle={{ fontSize: 12, color: c.muted }} iconType="plainline" />}
          {props.refY?.map((r, i) => (
            <ReferenceLine key={i} y={r.y} stroke={r.color ?? c.faint} strokeDasharray="3 3"
              label={r.label ? { value: r.label, position: "insideTopLeft", fill: r.color ?? c.muted, fontSize: 11 } : undefined} />
          ))}
          {props.series.map((s) => (
            <Line key={s.key} dataKey={s.key} name={s.name} stroke={s.color} strokeWidth={s.width ?? 1.6}
              strokeDasharray={s.dash} dot={false} isAnimationActive={false} connectNulls />
          ))}
        </LineChart>
      </ResponsiveContainer>
    </div>
  );
}

/** Horizontal bars, one per row, coloured by sign. */
export function HBar(props: {
  data: { label: string; value: number | null; text?: string; color?: string }[];
  height?: number;
  domain?: [number, number];
  format?: (v: number) => string;
}) {
  const { c, tick, tooltip } = useAxis();
  const fmt = props.format ?? ((v: number) => v.toFixed(1));
  const h = props.height ?? Math.max(160, props.data.length * 30 + 30);
  return (
    <div className="chart" style={{ height: h }}>
      <ResponsiveContainer>
        <BarChart data={props.data} layout="vertical" margin={{ top: 4, right: 64, left: 4, bottom: 4 }}>
          <CartesianGrid stroke={c.grid} horizontal={false} />
          <XAxis type="number" tick={tick} axisLine={false} tickLine={false} domain={props.domain ?? ["auto", "auto"]} tickFormatter={fmt} />
          <YAxis type="category" dataKey="label" tick={{ ...tick, fill: c.text }} axisLine={false} tickLine={false} width={96} />
          <Tooltip {...tooltip} cursor={{ fill: c.grid }} formatter={(v: number) => [fmt(v), ""]} separator="" />
          <ReferenceLine x={0} stroke={c.border} />
          <Bar dataKey="value" barSize={14} radius={2} isAnimationActive={false}>
            {props.data.map((d, i) => (
              <Cell key={i} fill={d.color ?? ((d.value ?? 0) >= 0 ? c.up : c.down)} />
            ))}
            <LabelList
              dataKey="text"
              content={(p) => {
                // Always label to the right of the bar's right edge (for negative bars: the zero line),
                // so labels never collide with the category names on the left.
                const x = Number(p.x ?? 0), w = Number(p.width ?? 0), y = Number(p.y ?? 0), h = Number(p.height ?? 0);
                return (
                  <text x={Math.max(x, x + w) + 6} y={y + h / 2} dy={4} fill={c.muted} fontSize={11}>
                    {p.value as string}
                  </text>
                );
              }}
            />
          </Bar>
        </BarChart>
      </ResponsiveContainer>
    </div>
  );
}

export function GroupedBars(props: {
  data: Record<string, unknown>[];
  x: string;
  bars: { key: string; name: string; color: string }[];
  height?: number;
  format?: (v: number) => string;
}) {
  const { c, tick, axisLine, tooltip } = useAxis();
  const fmt = props.format ?? ((v: number) => v.toLocaleString("en-IN", { maximumFractionDigits: 0 }));
  return (
    <div className="chart" style={{ height: props.height ?? 260 }}>
      <ResponsiveContainer>
        <BarChart data={props.data} margin={{ top: 8, right: 8, left: 0, bottom: 0 }} barGap={2}>
          <CartesianGrid stroke={c.grid} vertical={false} />
          <XAxis dataKey={props.x} tick={tick} axisLine={axisLine} tickLine={false} />
          <YAxis tick={tick} axisLine={false} tickLine={false} width={60} tickFormatter={fmt} />
          <Tooltip {...tooltip} cursor={{ fill: c.grid }} formatter={(v: number, n) => [`₹${fmt(v)} cr`, n]} />
          <Legend wrapperStyle={{ fontSize: 12 }} iconType="square" iconSize={9} />
          <ReferenceLine y={0} stroke={c.border} />
          {props.bars.map((b) => (
            <Bar key={b.key} dataKey={b.key} name={b.name} fill={b.color} radius={[2, 2, 0, 0]} maxBarSize={28} isAnimationActive={false} />
          ))}
        </BarChart>
      </ResponsiveContainer>
    </div>
  );
}

export type ScatterGroup = {
  name: string;
  color: string;
  shape?: "circle" | "diamond" | "square" | "triangle";
  size?: number;
  labels?: boolean;
  points: { x: number; y: number; label: string; tip?: ReactNode }[];
};

function marker(x: number, y: number, shape: string, r: number, fill: string, stroke: string) {
  const common = { fill, stroke, strokeWidth: 1 };
  if (shape === "square") return <rect x={x - r} y={y - r} width={r * 2} height={r * 2} {...common} />;
  if (shape === "diamond") return <path d={`M${x},${y - r * 1.4}L${x + r * 1.4},${y}L${x},${y + r * 1.4}L${x - r * 1.4},${y}Z`} {...common} />;
  if (shape === "triangle") return <path d={`M${x},${y - r * 1.2}L${x + r * 1.2},${y + r}L${x - r * 1.2},${y + r}Z`} {...common} />;
  return <circle cx={x} cy={y} r={r} {...common} />;
}

export function ScatterMap(props: {
  groups: ScatterGroup[];
  height?: number;
  xLabel: string;
  yLabel: string;
  xFormat?: (v: number) => string;
  yFormat?: (v: number) => string;
  refX?: number;
  refY?: number;
  bandX?: [number, number];
  bandY?: [number, number];
}) {
  const { c, tick, axisLine, tooltip } = useAxis();
  const xf = props.xFormat ?? ((v: number) => v.toFixed(0));
  const yf = props.yFormat ?? ((v: number) => v.toFixed(0));
  return (
    <div className="chart" style={{ height: props.height ?? 420 }}>
      <ResponsiveContainer>
        <ScatterChart margin={{ top: 16, right: 16, left: 0, bottom: 20 }}>
          <CartesianGrid stroke={c.grid} />
          {props.bandX && <ReferenceArea x1={props.bandX[0]} x2={props.bandX[1]} fill={c.muted} fillOpacity={0.07} stroke="none" ifOverflow="extendDomain" />}
          {props.bandY && <ReferenceArea y1={props.bandY[0]} y2={props.bandY[1]} fill={c.muted} fillOpacity={0.07} stroke="none" ifOverflow="extendDomain" />}
          <XAxis type="number" dataKey="x" name={props.xLabel} tick={tick} axisLine={axisLine} tickLine={false} tickFormatter={xf}
            domain={[0, "auto"]} label={{ value: props.xLabel, position: "insideBottom", offset: -12, fill: c.muted, fontSize: 11 }} />
          <YAxis type="number" dataKey="y" name={props.yLabel} tick={tick} axisLine={false} tickLine={false} tickFormatter={yf} width={52}
            label={{ value: props.yLabel, angle: -90, position: "insideLeft", offset: 12, fill: c.muted, fontSize: 11, style: { textAnchor: "middle" } }} />
          <ZAxis range={[60, 60]} />
          {props.refX !== undefined && <ReferenceLine x={props.refX} stroke={c.faint} strokeDasharray="3 3" />}
          {props.refY !== undefined && <ReferenceLine y={props.refY} stroke={c.faint} strokeDasharray="3 3" />}
          <Tooltip
            {...tooltip}
            cursor={{ strokeDasharray: "3 3", stroke: c.border }}
            content={({ payload }) => {
              const p = payload?.[0]?.payload as ScatterGroup["points"][number] | undefined;
              if (!p) return null;
              return (
                <div style={{ ...tooltip.contentStyle, padding: "8px 10px" }}>
                  <div style={{ fontWeight: 600 }}>{p.label}</div>
                  {p.tip ?? (
                    <div style={{ color: c.muted }}>
                      {props.yLabel}: {yf(p.y)} · {props.xLabel}: {xf(p.x)}
                    </div>
                  )}
                </div>
              );
            }}
          />
          <Legend verticalAlign="top" height={28} wrapperStyle={{ fontSize: 12 }} iconSize={9} />
          {props.groups.map((g) => (
            <Scatter key={g.name} name={g.name} data={g.points} fill={g.color} isAnimationActive={false}
              shape={(p: { cx?: number; cy?: number }) => marker(p.cx ?? 0, p.cy ?? 0, g.shape ?? "circle", g.size ?? 5, g.color, c.panel)}>
              {g.labels !== false && <LabelList dataKey="label" position="top" fill={c.muted} fontSize={10} offset={7} />}
            </Scatter>
          ))}
        </ScatterChart>
      </ResponsiveContainer>
    </div>
  );
}
