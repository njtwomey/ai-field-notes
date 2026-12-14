import { useCallback, useMemo } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useJob, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { contentStage } from '@/workers/stage'
import { familyColours, useLastResult } from '../_shared/figure'
import type { NStepStudyInput, SweepResult } from '../_shared/random-walk.stage'

const NS = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512]
const ALPHAS = [0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1]
const TOP = 0.6

/** Error of n-step TD on the 19-state random walk against the step size, one curve per n, computed in the stage worker. */
export function NStepSweep() {
  const t = useTokens()
  const { values, set } = useParams({ runs: 10, episodes: 10, seed: 1 })
  const { runs, episodes, seed } = values

  const stages = useMemo(() => {
    const input: NStepStudyInput = { runs, episodes, seed, ns: NS, alphas: ALPHAS }
    return [
      contentStage<undefined, SweepResult>({
        name: 'sweeping n and α',
        module: 'monte-carlo-and-temporal-difference/_shared/random-walk',
        fn: 'nStepStudy',
        input: () => input,
      }),
    ]
  }, [runs, episodes, seed])
  const job = useJob<SweepResult>({ stages, inputs: [runs, episodes, seed] })
  const result = useLastResult(job.phase === 'done' ? job.result : undefined)

  const colours = useMemo(() => familyColours(NS.length, t.mode), [t.mode])
  const best = useMemo(() => {
    if (result === undefined) return undefined
    let at = { n: 0, alpha: 0, error: Infinity }
    result.errors.forEach((row, i) =>
      row.forEach((e, j) => {
        if (e < at.error) at = { n: NS[i], alpha: ALPHAS[j], error: e }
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
                NS.map((n, i) => ({
                  name: `$n = ${n}$`,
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
      title="$n$-step TD on the 19-state random walk"
      caption={`Each curve is one $n$, from $n = 1$ (TD(0), faintest) to $n = 512$ (boldest; longer than almost every episode, so it is constant-$\\alpha$ Monte Carlo). Each point is the root-mean-squared error of the 19 value estimates, averaged over the first ${episodes} episodes and ${runs} runs that share their episodes across all settings; all values start at 0, and the true values run from −0.9 to 0.9. Curves stop where the error leaves the chart. An intermediate $n$ with a moderate $\\alpha$ gives the lowest error, and the best $\\alpha$ falls as $n$ grows, because longer returns carry more noise. Computed in your browser.${status}`}
      controls={
        <>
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
        { label: 'best $n$', value: best === undefined ? '…' : String(best.n) },
        { label: 'best $\\alpha$', value: best === undefined ? '…' : String(best.alpha) },
        { label: 'lowest error', value: best === undefined ? '…' : formatNumber(best.error) },
        {
          label: 'TD(0), best $\\alpha$',
          value: result === undefined ? '…' : formatNumber(Math.min(...result.errors[0])),
        },
        {
          label: '$n = 512$, best $\\alpha$',
          value: result === undefined ? '…' : formatNumber(Math.min(...result.errors[NS.length - 1])),
        },
      ]}
    >
      <ResponsiveChart aspect={720 / 300} narrowAspect={1.2} build={build} />
    </FigureFrame>
  )
}
