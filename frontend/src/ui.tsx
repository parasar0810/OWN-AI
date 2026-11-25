import type { ReactNode } from "react";

export const cx = (...p: (string | false | null | undefined)[]) => p.filter(Boolean).join(" ");

export const CAT_COLOR: Record<string, string> = { cs: "#2563eb", math: "#7c3aed", food: "#d97706", sports: "#059669", custom: "#6b7280" };
export const CAT_LABEL: Record<string, string> = { cs: "Computer science", math: "Math", food: "Food", sports: "Sports", custom: "Custom" };

export function Card({ title, sub, actions, children, className }: { title?: ReactNode; sub?: ReactNode; actions?: ReactNode; children: ReactNode; className?: string }) {
  return (
    <section className={cx("min-w-0 rounded-lg border border-line bg-surface", className)}>
      {(title || actions) && (
        <header className="flex flex-wrap items-center justify-between gap-2 border-b border-line px-4 py-3">
          <div>
            {title && <h2 className="text-sm font-semibold text-ink">{title}</h2>}
            {sub && <p className="mt-0.5 text-xs text-muted">{sub}</p>}
          </div>
          {actions}
        </header>
      )}
      <div className="p-4">{children}</div>
    </section>
  );
}

export function Seg<T extends string>({ value, options, onChange, label }: { value: T; options: { id: T; label: string }[]; onChange: (v: T) => void; label: string }) {
  return (
    <div role="radiogroup" aria-label={label} className="inline-flex rounded-md border border-line bg-subtle p-0.5">
      {options.map((o) => (
        <button key={o.id} type="button" role="radio" aria-checked={value === o.id} onClick={() => onChange(o.id)}
          className={cx("rounded px-2.5 py-1 text-sm", value === o.id ? "bg-surface font-medium text-ink shadow-sm" : "text-muted hover:text-ink")}>
          {o.label}
        </button>
      ))}
    </div>
  );
}

export function Pill({ children, tone = "neutral" }: { children: ReactNode; tone?: "neutral" | "blue" | "warn" | "ok" }) {
  const t = { neutral: "border-line text-ink-2 bg-subtle", blue: "border-blue/30 bg-blue-soft text-blue", warn: "border-amber-300 bg-amber-50 text-amber-800", ok: "border-emerald-300 bg-emerald-50 text-emerald-800" }[tone];
  return <span className={cx("inline-flex items-center gap-1 rounded border px-1.5 py-0.5 font-mono text-[0.7rem]", t)}>{children}</span>;
}

export function Err({ children }: { children: ReactNode }) {
  return <div role="alert" className="rounded-md border border-red-200 bg-red-50 px-3 py-2 text-sm text-red-800">{children}</div>;
}

export function Btn({ children, onClick, disabled, primary, type = "button" }: { children: ReactNode; onClick?: () => void; disabled?: boolean; primary?: boolean; type?: "button" | "submit" }) {
  return (
    <button type={type} onClick={onClick} disabled={disabled}
      className={cx("rounded-md px-3 py-1.5 text-sm font-medium disabled:cursor-not-allowed disabled:opacity-50", primary ? "bg-blue text-white hover:bg-blue-700" : "border border-line-strong bg-surface text-ink hover:border-ink-2")}>
      {children}
    </button>
  );
}

/** PCA scatter of the demo collection. Positions come from the server (real PCA of the 16-D vectors). */
export function Scatter({ items, highlight, edges, height = 320, label }: { items: { id: number; category: string; text: string; xy?: [number, number] }[]; highlight?: Set<number>; edges?: [number, number][]; height?: number; label: string }) {
  const pts = items.filter((i) => i.xy);
  if (!pts.length) return <p className="text-sm text-muted">No items.</p>;
  const xs = pts.map((p) => p.xy![0]), ys = pts.map((p) => p.xy![1]);
  const [x0, x1, y0, y1] = [Math.min(...xs), Math.max(...xs), Math.min(...ys), Math.max(...ys)];
  const W = 560, pad = 24;
  const sx = (x: number) => pad + ((x - x0) / (x1 - x0 || 1)) * (W - 2 * pad);
  const sy = (y: number) => pad + ((y - y0) / (y1 - y0 || 1)) * (height - 2 * pad);
  const pos = new Map(pts.map((p) => [p.id, [sx(p.xy![0]), sy(p.xy![1])] as const]));
  return (
    <svg viewBox={`0 0 ${W} ${height}`} className="h-auto w-full rounded-md bg-subtle" role="img" aria-label={label}>
      {edges?.map(([a, b], i) => {
        const pa = pos.get(a), pb = pos.get(b);
        return pa && pb ? <line key={i} x1={pa[0]} y1={pa[1]} x2={pb[0]} y2={pb[1]} stroke="#93c5fd" strokeWidth={1} /> : null;
      })}
      {pts.map((p) => {
        const [x, y] = pos.get(p.id)!;
        const on = highlight?.has(p.id);
        return (
          <g key={p.id}>
            <circle cx={x} cy={y} r={on ? 7 : 4.5} fill={CAT_COLOR[p.category] ?? CAT_COLOR.custom} stroke={on ? "#111827" : "#fff"} strokeWidth={on ? 2 : 1} opacity={highlight && !on ? 0.45 : 1}>
              <title>{`#${p.id} ${p.text}`}</title>
            </circle>
          </g>
        );
      })}
    </svg>
  );
}
