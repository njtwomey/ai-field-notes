import { useCallback, useMemo, useState } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useJob, useParams, useTokens, Select } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from '@/components/ui/table'
import { contentStage } from '@/workers/stage'
import type { AdjointInput, AdjointRun, GradientMethod } from './adjoint.stage'

const TOLERANCES = [
  { value: 1e-4, label: '10⁻⁴' },
  { value: 1e-6, label: '10⁻⁶' },
  { value: 1e-9, label: '10⁻⁹' },
]

const LABELS: Record<GradientMethod, string> = {
  direct: 'through the solver steps',
  forward: 'forward sensitivities',
  backsolve: 'adjoint, backsolve',
  interpolated: 'adjoint, interpolated',
  checkpointed: 'adjoint, checkpointed',
}

/** The last finished run, kept while a new one computes. */
function useLastResult<R>(result: R | undefined): R | undefined {
  const [held, setHeld] = useState<R | undefined>(undefined)
  if (result !== undefined && result !== held) setHeld(result)
  return result ?? held
}

const sameInput = (a: AdjointInput, b: AdjointInput) => a.mu === b.mu && a.horizon === b.horizon && a.rtol === b.rtol

const fmt = (v: number | null) => (v === null ? '—' : formatNumber(v))
const fmtError = (v: number | null) => (v === null ? 'failed' : v < 5e-6 ? '< 10⁻⁵' : formatNumber(v))

/**
 * Five ways to differentiate x(T) of the Van der Pol oscillator with respect to μ (omai's compareGradientMethods), beside
 * the forward solution and the state solved backwards from x(T), which the backsolve adjoint relies on.
 */
export function AdjointGradients() {
  const tk = useTokens()
  const { values, set } = useParams({ mu: 2, horizon: 8, rtol: 1e-6 as number })
  const { mu, horizon, rtol } = values
  const input: AdjointInput = useMemo(() => ({ mu, horizon, rtol }), [mu, horizon, rtol])

  const stages = useMemo(
    () => [
      contentStage<undefined, AdjointRun>({
        name: 'differentiating',
        module: 'neural-ordinary-differential-equations/adjoint',
        fn: 'compareAdjoints',
        input: () => input,
      }),
    ],
    [input],
  )
  const job = useJob<AdjointRun>({ stages, inputs: [mu, horizon, rtol] })
  const run = useLastResult(job.phase === 'done' ? job.result : undefined)
  const stale = run === undefined || !sameInput(run.input, input)

  const build = useCallback(
    (fig: Figure) => {
      const T = run?.input.horizon ?? horizon
      const fw = run?.forward ?? { t: [], x: [] }
      const bw = run?.backward ?? { t: [], x: [] }
      const startX = bw.x[bw.x.length - 1]
      const startT = bw.t[bw.t.length - 1]
      return cartesian(
        [
          lines([
            { name: 'forward solve x(t)', x: fw.t, y: fw.x, colour: tk.tab0, opacity: stale ? 0.4 : 1 },
            {
              name: 'x(t) solved backwards from x(T)',
              x: bw.t,
              y: bw.x,
              colour: tk.tab1,
              dash: 'dashed',
              opacity: stale ? 0.4 : 1,
            },
          ]),
          ...(run !== undefined && startX !== undefined && startT !== undefined
            ? [
                points([
                  { name: 'x(0) = 2', x: [0], y: [2], colour: tk.fg, symbol: 'diamond', size: 7 },
                  { name: 'where the backward solve ends', x: [startT], y: [startX], colour: tk.tab1, size: 6 },
                ]),
              ]
            : []),
        ],
        {
          figure: fig,
          x: { label: 'time t', limits: [0, T] },
          y: { label: 'state x(t)', limits: [-4.5, 4.5] },
        },
      )
    },
    [run, stale, horizon, tk],
  )

  const reference = run?.reference
  const backsolve = run?.rows.find((r) => r.method === 'backsolve')
  return (
    <FigureFrame
      title="Five ways to differentiate an ODE solve"
      width="fill"
      height="auto"
      controls={
        <>
          <NumberField label="μ" value={mu} onChange={(v) => set({ mu: v })} min={0} max={3} step={0.25} />
          <NumberField
            label="horizon T"
            value={horizon}
            onChange={(v) => set({ horizon: v })}
            min={1}
            max={12}
            step={1}
          />
          <Select label="tolerance" value={rtol} options={TOLERANCES} onChange={(v) => set({ rtol: v })} />
        </>
      }
      readouts={[
        { label: 'reference dL/dμ', value: reference === undefined ? '…' : formatNumber(reference) },
        { label: 'backsolve dL/dμ', value: backsolve === undefined ? '…' : fmt(backsolve.gradient) },
        {
          label: 'backward solve reaches x(0) =',
          value: run === undefined ? '…' : run.backwardFailed ? 'stopped early' : fmt(run.backward.x.at(-1) ?? null),
        },
      ]}
      caption="The Van der Pol oscillator $\dot x = v$, $\dot v = \mu(1 - x^2)v - x$ starts at $(x, v) = (2, 0)$ and the loss is $L = x(T)$. The table differentiates $L$ with respect to $\mu$ in five ways, each against a reference from forward sensitivities at tolerance $10^{-12}$, with its count of field and vector–Jacobian evaluations and the floats it keeps between the passes. The dashed curve is the state solved backwards from the computed $x(T)$, as the backsolve adjoint does. At $\mu = 2$ and $T = 8$ that curve ends at $x(0) = 0.56$ instead of 2, and the backsolve gradient is 0.154 against 0.376; the other four agree to four digits. At $\mu = 0$ the oscillator conserves energy and every method agrees. A dash means the comparison stopped on a failed solve and the method ran alone."
    >
      <ResponsiveChart aspect={720 / 280} build={build} />
      <div className="overflow-x-auto">
        <Table className="text-xs">
          <TableHeader>
            <TableRow>
              <TableHead>method</TableHead>
              <TableHead className="text-right">dL/dμ</TableHead>
              <TableHead className="text-right">error</TableHead>
              <TableHead className="text-right">evaluations</TableHead>
              <TableHead className="text-right">floats stored</TableHead>
            </TableRow>
          </TableHeader>
          <TableBody className={stale ? 'opacity-50' : undefined}>
            {(run?.rows ?? []).map((r) => (
              <TableRow key={r.method}>
                <TableCell>{LABELS[r.method]}</TableCell>
                <TableCell className="text-right tabular-nums">{fmt(r.gradient)}</TableCell>
                <TableCell className="text-right tabular-nums">
                  {fmtError(r.gradient === null || reference === undefined ? null : Math.abs(r.gradient - reference))}
                </TableCell>
                <TableCell className="text-right tabular-nums">{fmt(r.nfev)}</TableCell>
                <TableCell className="text-right tabular-nums">{fmt(r.stored)}</TableCell>
              </TableRow>
            ))}
          </TableBody>
        </Table>
      </div>
    </FigureFrame>
  )
}
