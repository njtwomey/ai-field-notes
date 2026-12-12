import type { LinprogResult, QuadprogResult } from 'omai-engine/optim'
import { toFlat, type Tensor } from 'omai-engine/tensor'
import type { ReactNode } from 'react'
import { formatValue } from './format'

export type ProgramViewProps = {
  /** An omai-engine `linprog` or `quadprog` result. */
  result: LinprogResult | QuadprogResult
  /** Names of the variables (default x1, x2, …). */
  variableNames?: readonly string[]
  /** Names of the inequality rows (default row 1, row 2, …). */
  constraintNames?: readonly string[]
  /** Names of the equality rows (default eq 1, eq 2, …). */
  equalityNames?: readonly string[]
}

const flat = (t: Tensor | null | undefined) => (t ? toFlat(t) : [])
const fmt = (v: number | undefined) => (v === undefined ? '' : formatValue(v))
/** Rows whose |slack| is below this are active. */
const ACTIVE = 1e-8

function Section({ title, children }: { title: string; children: ReactNode }) {
  return (
    <div className="min-w-0 space-y-1">
      <div className="text-xs font-medium text-muted-foreground">{title}</div>
      <div className="overflow-x-auto">{children}</div>
    </div>
  )
}

function Grid({ head, rows }: { head: string[]; rows: ReactNode[][] }) {
  return (
    <table className="w-full text-xs">
      <thead>
        <tr className="border-b">
          {head.map((h, j) => (
            // Headers can repeat (e.g. two unnamed columns), so the key is the position.
            <th key={j} className="h-7 px-2 text-left align-middle font-medium whitespace-nowrap text-muted-foreground">
              {h}
            </th>
          ))}
        </tr>
      </thead>
      <tbody>
        {rows.map((r, i) => (
          <tr key={i} className="border-b last:border-0">
            {r.map((c, j) => (
              <td key={j} className={j === 0 ? 'px-2 py-1' : 'px-2 py-1 text-right font-mono tabular-nums'}>
                {c}
              </td>
            ))}
          </tr>
        ))}
      </tbody>
    </table>
  )
}

function Check({ label, value }: { label: string; value: number }) {
  const ok = Math.abs(value) < 1e-6
  return (
    <span className="flex items-center gap-1.5 text-xs">
      <span className={ok ? 'text-muted-foreground' : 'font-medium'}>{label}</span>
      <span className="font-mono tabular-nums">{formatValue(value)}</span>
    </span>
  )
}

const BADGE = 'inline-flex h-5 items-center rounded-md px-1.5 text-[11px] font-medium'

const isQuadratic = (r: LinprogResult | QuadprogResult): r is QuadprogResult => 'kkt' in r

const active = (on: boolean) =>
  on ? <span className={`${BADGE} bg-secondary text-secondary-foreground`}>active</span> : null

/**
 * The solution of an omai-engine linear or quadratic program: status, objective, the variables (with the bound duals
 * for an LP), each inequality's slack, dual and whether it is active, the equalities' residuals and duals, and the
 * optimality checks (complementary slackness for an LP from the slacks and duals; the KKT residuals `quadprog`
 * reports for a QP). Duals follow scipy's signs (`marginals`: non-positive for ≤ rows).
 */
export function ProgramView({ result, variableNames, constraintNames, equalityNames }: ProgramViewProps) {
  const x = flat(result.x)
  const name = (i: number) => variableNames?.[i] ?? `x${i + 1}`
  const rowName = (i: number) => constraintNames?.[i] ?? `row ${i + 1}`
  const eqName = (i: number) => equalityNames?.[i] ?? `eq ${i + 1}`
  const optimal = result.status === 'optimal'
  const header = (
    <div className="flex flex-wrap items-center gap-3 text-sm">
      <span
        className={`${BADGE} ${optimal ? 'bg-primary text-primary-foreground' : 'bg-destructive/10 text-destructive'}`}
      >
        {result.status}
      </span>
      <span>
        objective <span className="font-mono tabular-nums">{formatValue(result.fun)}</span>
      </span>
      <span className="text-xs text-muted-foreground">
        {'message' in result && result.message ? `${result.message}, ` : ''}
        {result.iterations} iterations
      </span>
    </div>
  )

  if (isQuadratic(result)) {
    // Quadratic program: multipliers, active rows and the KKT residuals.
    const z = flat(result.z)
    const y = flat(result.y)
    const on = new Set(result.active)
    const k = result.kkt
    return (
      <div className="space-y-3">
        {header}
        <div className="grid gap-4 md:grid-cols-2">
          <Section title="variables">
            <Grid
              head={['', 'value', 'lower dual', 'upper dual']}
              rows={x.map((v, i) => [name(i), fmt(v), fmt(flat(result.zLower)[i]), fmt(flat(result.zUpper)[i])])}
            />
          </Section>
          {z.length > 0 && (
            <Section title="inequalities Gx ≤ h">
              <Grid head={['', 'λ', '']} rows={z.map((v, i) => [rowName(i), fmt(v), active(on.has(i))])} />
            </Section>
          )}
          {y.length > 0 && (
            <Section title="equalities Ax = b">
              <Grid head={['', 'ν']} rows={y.map((v, i) => [eqName(i), fmt(v)])} />
            </Section>
          )}
        </div>
        {optimal && (
          <div className="flex flex-wrap gap-x-6 gap-y-1">
            <Check label="stationarity" value={k.stationarity} />
            <Check label="primal infeasibility" value={Math.max(k.primalEquality, k.primalInequality)} />
            <Check label="dual infeasibility" value={k.dualFeasibility} />
            <Check label="complementarity" value={k.complementarity} />
          </div>
        )}
      </div>
    )
  }

  if (!optimal) return <div className="space-y-2">{header}</div>
  const m = result.marginals
  const lower = flat(m.lower)
  const upper = flat(m.upper)
  const slack = flat(result.slack)
  const ineq = flat(m.ineqlin)
  const eq = flat(m.eqlin)
  const residual = flat(result.con)
  const complementarity = slack.reduce((a, s, i) => Math.max(a, Math.abs(s * (ineq[i] ?? 0))), 0)
  const primal = Math.max(0, ...slack.map((s) => -s), ...residual.map(Math.abs))
  const dual = Math.max(0, ...ineq, ...lower.map((v) => -v), ...upper)
  return (
    <div className="space-y-3">
      {header}
      <div className="grid gap-4 md:grid-cols-2">
        <Section title="variables">
          <Grid
            head={['', 'value', 'lower dual', 'upper dual']}
            rows={x.map((v, i) => [name(i), fmt(v), fmt(lower[i]), fmt(upper[i])])}
          />
        </Section>
        {slack.length > 0 && (
          <Section title="inequalities A_ub x ≤ b_ub">
            <Grid
              head={['', 'slack', 'dual', '']}
              rows={slack.map((s, i) => [rowName(i), fmt(s), fmt(ineq[i]), active(Math.abs(s) < ACTIVE)])}
            />
          </Section>
        )}
        {eq.length > 0 && (
          <Section title="equalities A_eq x = b_eq">
            <Grid head={['', 'residual', 'dual']} rows={eq.map((v, i) => [eqName(i), fmt(residual[i]), fmt(v)])} />
          </Section>
        )}
      </div>
      <div className="flex flex-wrap gap-x-6 gap-y-1">
        <Check label="primal infeasibility" value={primal} />
        <Check label="dual infeasibility" value={dual} />
        <Check label="complementarity" value={complementarity} />
      </div>
    </div>
  )
}
