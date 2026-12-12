import { useCallback, useMemo, useState } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  Toggle,
  useJob,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber, type Tokens } from 'omai-render/theme'
import { contentStage } from '@/workers/stage'
import type { SvmStudy, SvmStudyInput } from '../_shared/bo-study.stage'
import { SVM_BEST } from '../../_shared/svmSurface'

/** Evaluations in the Bayesian optimisation's initial design (scrambled Sobol', 2d + 1). */
const INIT = 5
const ARM_NAMES = ['expected improvement', 'random search']
const armColour = (t: Tokens, a: number) => (a === 0 ? t.tab0 : t.tab1)

/** The last finished result, kept while a new one runs (faded), and `initial` before the first. */
function useLastResult<R>(result: R | undefined, initial: R): R {
  const [held, setHeld] = useState(initial)
  if (result !== undefined && result !== held) setHeld(result)
  return result ?? held
}

/**
 * Gaussian-process expected improvement against random search on the SVM tuning surface over many seeds, run in the
 * stage worker: the mean true error of the configuration each method returns, by budget.
 */
export function SvmSearchStudy() {
  const tk = useTokens()
  const { values, set } = useParams({ seeds: 20, budget: 30, noise: 0, each: false as boolean, t: 10 })
  const { seeds, budget, noise, each } = values
  const t = Math.min(Math.max(1, Math.round(values.t)), budget)

  const stages = useMemo(
    () => [
      contentStage<undefined, SvmStudy>({
        name: 'searching',
        module: 'bayesian-optimisation/_shared/bo-study',
        fn: 'svmSearchStudy',
        input: (): SvmStudyInput => ({ seeds, budget, noise, init: INIT }),
      }),
    ],
    [seeds, budget, noise],
  )
  const job = useJob<SvmStudy>({ stages, inputs: [seeds, budget, noise] })
  const c = useLastResult<SvmStudy | null>(job.phase === 'done' ? (job.result ?? null) : undefined, null)
  const stale = job.phase === 'running'
  const ready = c !== null && c.meanTruth[0].length === budget
  const evals = Array.from({ length: budget }, (_, i) => i + 1)
  const better = ready ? c.truth[0].filter((run, s) => run[t - 1] < c.truth[1][s][t - 1]).length : 0

  const build = useCallback(
    (fig: Figure) => {
      const opacity = stale ? 0.4 : 1
      return cartesian(
        [
          lines([
            {
              name: 'lowest error',
              x: [1, budget],
              y: [SVM_BEST, SVM_BEST],
              colour: tk.muted,
              width: 1,
              opacity: 0.7,
              dash: 'dashed',
            },
            ...(ready && each
              ? [0, 1].map((a) => ({
                  x: c.truth[a].flatMap(() => [...evals, NaN]),
                  y: c.truth[a].flatMap((run) => [...run, NaN]),
                  colour: armColour(tk, a),
                  width: 1,
                  opacity: 0.45,
                }))
              : []),
            ...(ready
              ? [0, 1].map((a) => ({
                  name: `${ARM_NAMES[a]}, true error`,
                  x: evals,
                  y: c.meanTruth[a],
                  colour: armColour(tk, a),
                  width: 2.5,
                  opacity,
                }))
              : []),
            ...(ready && noise > 0
              ? [0, 1].map((a) => ({
                  name: `${ARM_NAMES[a]}, observed best`,
                  x: evals,
                  y: c.meanObserved[a],
                  colour: armColour(tk, a),
                  width: 2,
                  dash: 'dashed' as const,
                  opacity,
                }))
              : []),
          ]),
        ],
        {
          figure: fig,
          x: { label: 'evaluations', limits: [1, budget], format: (v) => (Number.isInteger(v) ? String(v) : '') },
          y: { label: 'error', limits: [noise > 0 ? 0 : 0.035, 0.12] },
        },
      )
    },
    [budget, ready, each, c, evals, noise, stale, tk],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Expected improvement against random search over many seeds"
      caption="The mean over seeds of the true error of the configuration each search would return after t evaluations: the one with the lowest observed score so far. Expected improvement (blue) starts from a 5-point scrambled Sobol' design; random search (orange) draws every configuration uniformly on the box. The dashed line is the lowest error in the table, 0.040. Drag the vertical line to read both methods at a budget t, and the number of seeds where expected improvement returned the better configuration. Switch on each seed to see the spread behind the means. With evaluation noise, the dashed curves are the best observed scores, which fall far below the true errors of the configurations that hold them. Computed in the background; 20 seeds take several seconds."
      controls={
        <>
          <NumberField
            label="seeds (1 to S)"
            value={seeds}
            onChange={(v) => set({ seeds: v })}
            min={1}
            max={40}
            integer
            slider={false}
            ladder={[5, 10, 20]}
          />
          <NumberField
            label="evaluations N"
            value={budget}
            onChange={(v) => set({ budget: v })}
            min={INIT + 1}
            max={50}
            integer
            slider={false}
            ladder={[15, 30, 50]}
          />
          <NumberField
            label="evaluation noise sd"
            value={noise}
            onChange={(v) => set({ noise: v })}
            min={0}
            max={0.05}
            slider={false}
            ladder={[0, 0.01, 0.02]}
          />
          <Toggle label="show each seed" value={each} onChange={(v) => set({ each: v })} />
        </>
      }
      readouts={[
        ...(ready
          ? [
              { label: `EI, true error at t = ${t}`, value: formatNumber(c.meanTruth[0][t - 1]) },
              { label: `random, true error at t = ${t}`, value: formatNumber(c.meanTruth[1][t - 1]) },
              { label: 'seeds where EI is better', value: `${better} of ${seeds}` },
              ...(noise > 0
                ? [
                    { label: 'EI, observed best', value: formatNumber(c.meanObserved[0][t - 1]) },
                    { label: 'random, observed best', value: formatNumber(c.meanObserved[1][t - 1]) },
                  ]
                : []),
            ]
          : []),
        ...(job.phase === 'running'
          ? [{ label: job.stageName ?? 'searching', value: `${Math.round(100 * job.progress)}%` }]
          : []),
      ]}
    >
      <ResponsiveChart
        aspect={720 / 380}
        narrowAspect={1.2}
        build={build}
        overlay={
          <DraggableLine
            axis="x"
            value={t}
            onChange={(v) => set({ t: Math.min(Math.max(1, Math.round(v)), budget) })}
            min={1}
            max={budget}
            step={1}
            label="t"
          />
        }
      />
    </FigureFrame>
  )
}
