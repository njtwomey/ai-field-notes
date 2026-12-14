import { useCallback, useMemo } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useJob, useParams, useTokens, Choice } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { contentStage } from '@/workers/stage'
import { familyColours, useLastResult } from '../_shared/figure'
import type { TraceKind } from '../_shared/random-walk'
import type { LambdaStudyInput, SweepResult } from '../_shared/random-walk.stage'

const TRACES: { value: TraceKind; label: string }[] = [
  { value: 'accumulating', label: 'accumulating' },
  { value: 'replacing', label: 'replacing' },
  { value: 'dutch', label: 'true online (dutch)' },
]
const LAMBDAS = [0, 0.4, 0.8, 0.9, 0.95, 0.975, 0.99, 1]
const ALPHAS = [0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1]
const TOP = 0.6

/** Error of TD(λ) on the 19-state random walk against the step size, one curve per λ, computed in the stage worker. */
export function LambdaSweep() {
  const t = useTokens()
  const { values, set } = useParams({ trace: 'accumulating' as TraceKind, runs: 10, episodes: 10, seed: 1 })
  const { trace, runs, episodes, seed } = values

  const stages = useMemo(() => {
    const input: LambdaStudyInput = { runs, episodes, seed, trace, lambdas: LAMBDAS, alphas: ALPHAS }
    return [
      contentStage<undefined, SweepResult>({
        name: 'sweeping λ and α',
        module: 'monte-carlo-and-temporal-difference/_shared/random-walk',
        fn: 'lambdaStudy',
        input: () => input,
      }),
    ]
  }, [trace, runs, episodes, seed])
  const job = useJob<SweepResult>({ stages, inputs: [trace, runs, episodes, seed] })
  const result = useLastResult(job.phase === 'done' ? job.result : undefined)

  const colours = useMemo(() => familyColours(LAMBDAS.length, t.mode), [t.mode])
  const best = useMemo(() => {
    if (result === undefined) return undefined
    let at = { lambda: 0, alpha: 0, error: Infinity }
    result.errors.forEach((row, i) =>
      row.forEach((e, j) => {
        if (e < at.error) at = { lambda: LAMBDAS[i], alpha: ALPHAS[j], error: e }
      }),
    )
    return at
  }, [result])

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        result === undefined
          ? []
          : [
              lines(
                LAMBDAS.map((lambda, i) => ({
                  name: `$\\lambda = ${lambda}$`,
                  x: ALPHAS,
                  // Curves leave the chart above TOP; the gap shows where the error blows up.
                  y: result.errors[i].map((e) => (e <= TOP ? e : Number.NaN)),
                  colour: colours[i],
                  markers: true,
                })),
              ),
            ],
        {
          figure: fig,
          x: { label: 'step size $\\alpha$', limits: [0, 1.02] },
          y: { label: `RMS error over the first ${episodes} episodes`, limits: [0.2, TOP] },
        },
      ),
    [result, colours, episodes],
  )

  const status =
    job.phase === 'running'
      ? ` Computing: ${Math.round(100 * job.progress)}%.`
      : job.phase === 'error'
        ? ` The run failed: ${String(job.error)}.`
        : ''
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="TD($\lambda$) on the 19-state random walk"
      caption={`Each curve is one $\\lambda$, from $\\lambda = 0$ (TD(0), faintest) to $\\lambda = 1$ (boldest). Each point is the root-mean-squared error of the 19 value estimates, averaged over the first ${episodes} episodes and ${runs} runs that share their episodes across all settings; all values start at 0, and the true values run from −0.9 to 0.9. Curves stop where the error leaves the chart. Intermediate $\\lambda$ with a moderate $\\alpha$ gives the lowest error. With accumulating traces, $\\lambda$ near 1 diverges at large $\\alpha$, because a state left many times in an episode collects a trace above 1 and its update overshoots. Replacing and dutch traces cap that growth, and their errors rise smoothly with $\\alpha$ instead of blowing up. True online TD($\\lambda$) with $\\lambda = 1$ makes the same updates as constant-$\\alpha$ Monte Carlo. Computed in your browser.${status}`}
      controls={
        <>
          <Choice label="trace" value={trace} options={TRACES} onChange={(v) => set({ trace: v })} width="auto" />
          <NumberField
            label="runs"
            value={runs}
            onChange={(v) => set({ runs: v })}
            min={1}
            max={100}
            step={1}
            integer
            ladder={[5, 10, 30, 100]}
          />
          <NumberField
            label="episodes averaged"
            value={episodes}
            onChange={(v) => set({ episodes: v })}
            min={1}
            max={50}
            step={1}
            integer
            ladder={[5, 10, 20, 50]}
          />
          <NumberField
            label="seed"
            value={seed}
            onChange={(v) => set({ seed: v })}
            min={1}
            max={999}
            step={1}
            integer
          />
        </>
      }
      readouts={[
        { label: 'best $\\lambda$', value: best === undefined ? '…' : String(best.lambda) },
        { label: 'best $\\alpha$', value: best === undefined ? '…' : String(best.alpha) },
        { label: 'lowest error', value: best === undefined ? '…' : formatNumber(best.error) },
        {
          label: 'TD(0), best $\\alpha$',
          value: result === undefined ? '…' : formatNumber(Math.min(...result.errors[0])),
        },
        {
          label: '$\\lambda = 1$, best $\\alpha$',
          value: result === undefined ? '…' : formatNumber(Math.min(...result.errors[LAMBDAS.length - 1])),
        },
      ]}
    >
      <ResponsiveChart aspect={720 / 300} narrowAspect={1.2} build={build} />
    </FigureFrame>
  )
}
