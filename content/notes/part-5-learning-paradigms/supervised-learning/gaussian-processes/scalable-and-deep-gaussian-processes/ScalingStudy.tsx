import { useCallback, useMemo, useState } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useJob, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { contentStage } from '@/workers/stage'
import type { ScalingInput, ScalingRow } from './scaling.stage'

const SIZES = [125, 250, 500, 1000]
const N_RANGE: [number, number] = [100, 1250]
const NONE: ScalingRow[] = []
const sci = (v: number) => (Number.isFinite(v) && v > 0 ? v.toExponential(1) : '—')

/** The last finished result, kept while a new one runs. */
function useLastResult<R>(result: R | undefined, initial: R): R {
  const [held, setHeld] = useState(initial)
  if (result !== undefined && result !== held) setHeld(result)
  return result ?? held
}

/** Cost and error against n for the exact Cholesky solve, conjugate gradients and random Fourier features. */
export function ScalingStudy() {
  const t = useTokens()
  const { values: state, set } = useParams({ noise: 0.01, rtol: 1e-6, features: 100 })
  const input = useMemo<ScalingInput>(
    () => ({ sizes: SIZES, noise: state.noise, rtol: state.rtol, features: state.features, probes: 8 }),
    [state],
  )
  const stages = useMemo(
    () => [
      contentStage<undefined, ScalingRow[]>({
        name: 'solving',
        module: 'scalable-and-deep-gaussian-processes/scaling',
        fn: 'scalingStudy',
        input: () => input,
      }),
    ],
    [input],
  )
  const job = useJob<ScalingRow[]>({ stages, inputs: [input] })
  const rows = useLastResult(job.phase === 'done' ? job.result : undefined, NONE)
  const stale = job.phase === 'running'
  const ready = rows.length === SIZES.length
  const last = rows[rows.length - 1]

  const buildCost = useCallback(
    (fig: Figure) => {
      const opacity = stale ? 0.45 : 1
      const ns = rows.map((r) => r.n)
      return cartesian(
        ready
          ? [
              lines([
                {
                  name: 'Cholesky',
                  x: ns,
                  y: rows.map((r) => r.flops.cholesky),
                  colour: t.tab0,
                  markers: true,
                  opacity,
                },
                {
                  name: 'conjugate gradients',
                  x: ns,
                  y: rows.map((r) => r.flops.cg),
                  colour: t.tab1,
                  markers: true,
                  opacity,
                },
                {
                  name: 'random features',
                  x: ns,
                  y: rows.map((r) => r.flops.rff),
                  colour: t.tab2,
                  markers: true,
                  opacity,
                },
              ]),
            ]
          : [],
        {
          figure: fig,
          x: { label: 'training points n', scale: 'log', limits: N_RANGE, format: (v) => String(Math.round(v)) },
          y: { label: 'floating-point operations', scale: 'log', limits: [1e5, 1e10] },
        },
      )
    },
    [rows, ready, stale, t],
  )
  const buildError = useCallback(
    (fig: Figure) => {
      const opacity = stale ? 0.45 : 1
      const ns = rows.map((r) => r.n)
      // A log axis cannot show zeros.
      const positive = (v: number) => (v > 0 ? v : NaN)
      return cartesian(
        ready
          ? [
              lines([
                {
                  name: 'CG predictive mean',
                  x: ns,
                  y: rows.map((r) => positive(r.error.cgMean)),
                  colour: t.tab1,
                  markers: true,
                  opacity,
                },
                {
                  name: 'random-feature predictive mean',
                  x: ns,
                  y: rows.map((r) => positive(r.error.rffMean)),
                  colour: t.tab2,
                  markers: true,
                  opacity,
                },
                {
                  name: 'Lanczos log-determinant',
                  x: ns,
                  y: rows.map((r) => positive(r.error.logdet)),
                  colour: t.tab3,
                  markers: true,
                  opacity,
                },
              ]),
            ]
          : [],
        {
          figure: fig,
          x: { label: 'training points n', scale: 'log', limits: N_RANGE, format: (v) => String(Math.round(v)) },
          y: { label: 'relative error against Cholesky', scale: 'log', limits: [1e-10, 1] },
        },
      )
    },
    [rows, ready, stale, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Exact, iterative and random-feature GP regression against n"
      caption="GP regression on $n$ points with a squared exponential kernel ($\ell = 0.5$), solved three ways on the same data. Left: floating-point operations. The Cholesky factorisation grows as $n^3$. Conjugate gradients cost one matrix–vector product, $2n^2$, per iteration, and the number of iterations grows slowly with $n$ but quickly as the noise variance shrinks, because the condition number of $\Kmat + \sigma^2 \Imat$ grows like $n/\sigma^2$. Random features cost $nD^2$ for $D$ features. Right: relative error against the Cholesky answer. Conjugate gradients reach the chosen tolerance; the stochastic Lanczos estimate of $\log \abs{\Kmat + \sigma^2 \Imat}$ (8 probes, 30 steps) is within a few percent; random features change the model, so their error does not fall as $n$ grows. The readouts give the CG iterations at each $n$ and the measured times at $n = 1000$."
      controls={
        <>
          <NumberField
            label="noise variance σ²"
            value={state.noise}
            onChange={(noise) => set({ noise })}
            min={1e-4}
            max={1}
            log
            ladder={[1e-4, 1e-3, 0.01, 0.1, 1]}
          />
          <NumberField
            label="CG tolerance"
            value={state.rtol}
            onChange={(rtol) => set({ rtol })}
            min={1e-10}
            max={0.1}
            log
            ladder={[1e-2, 1e-4, 1e-6, 1e-8, 1e-10]}
          />
          <NumberField
            label="random features D"
            value={state.features}
            onChange={(features) => set({ features })}
            min={10}
            max={500}
            step={1}
            integer
            ladder={[25, 50, 100, 200, 500]}
          />
        </>
      }
      readouts={[
        { label: 'CG iterations by n', value: ready ? rows.map((r) => r.iterations).join(', ') : '…' },
        {
          label: 'ms at n = 1000: Cholesky, CG, features',
          value: last
            ? [last.ms.cholesky, last.ms.cg, last.ms.rff]
                .map((v) => (v > 0 ? formatNumber(Math.round(v)) : '—'))
                .join(', ')
            : '…',
        },
        {
          label: 'flops at n = 1000: Cholesky / CG',
          value: last ? `${sci(last.flops.cholesky)} / ${sci(last.flops.cg)}` : '…',
        },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" aspect={360 / 300} build={buildCost} />
        <ResponsiveChart className="min-w-0" aspect={360 / 300} build={buildError} />
      </div>
    </FigureFrame>
  )
}
