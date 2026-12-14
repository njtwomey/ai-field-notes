import { useCallback, useMemo, useState } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  FigureFrame,
  NumberField,
  ResponsiveChart,
  Toggle,
  useJob,
  useParams,
  useTokens,
  useHeldRange,
} from 'omai-render/react'
import { formatNumber, type Tokens } from 'omai-render/theme'
import { fitRange } from 'omai-render/figure'
import { contentStage } from '@/workers/stage'
import type { UcbStudy, UcbStudyInput } from '../_shared/bo-study.stage'

/** The arms: three fixed exploration weights and the Srinivas schedule with δ = 0.1. */
const ARMS = [
  { label: '$\\beta = 0$', beta: 0 },
  { label: '$\\beta = 1$', beta: 1 },
  { label: '$\\beta = 4$', beta: 4 },
  { label: 'schedule $\\beta_t$', beta: 'srinivas' as const },
]
/** A run whose best value stays above this never found the global well (the local minimum is −0.986). */
const STUCK = -1
/** Evaluations in each run's initial design. */
const INIT = 3
const slotColour = (t: Tokens, k: number): string => [t.tab0, t.tab1, t.tab2, t.tab3][k] ?? t.fg

/** The last finished result, kept while a new one runs (faded), and `initial` before the first. */
function useLastResult<R>(result: R | undefined, initial: R): R {
  const [held, setHeld] = useState(initial)
  if (result !== undefined && result !== held) setHeld(result)
  return result ?? held
}

/**
 * GP-UCB on the Forrester function from several seeds, for three fixed exploration weights and the theoretical
 * schedule: the cumulative regret of the evaluations after the initial design, per seed and averaged. Run in the
 * stage worker.
 */
export function UcbRegretStudy() {
  const tk = useTokens()
  const { values, set } = useParams({ seeds: 5, iterations: 20, each: true as boolean })
  const { seeds, iterations, each } = values

  const stages = useMemo(
    () => [
      contentStage<undefined, UcbStudy>({
        name: 'optimising',
        module: 'bayesian-optimisation/_shared/bo-study',
        fn: 'ucbRegretStudy',
        input: (): UcbStudyInput => ({ seeds, iterations, init: INIT, betas: ARMS.map((a) => a.beta), stuck: STUCK }),
      }),
    ],
    [seeds, iterations],
  )
  const job = useJob<UcbStudy>({ stages, inputs: [seeds, iterations] })
  const curves = useLastResult<UcbStudy | null>(job.phase === 'done' ? (job.result ?? null) : undefined, null)
  const stale = job.phase === 'running'
  const steps = useMemo(() => (curves ? curves.mean[0].map((_, i) => i + 1) : []), [curves])
  const rRange = useHeldRange(
    fitRange(curves ? [0, ...curves.regret.flat(2)] : [0, 1], [0, 1], 0.05),
    `${seeds}|${iterations}`,
  )

  const build = useCallback(
    (fig: Figure) => {
      const opacity = stale ? 0.4 : 1
      return cartesian(
        curves
          ? [
              lines([
                ...ARMS.map((arm, a) => ({
                  name: arm.label,
                  x: steps,
                  y: curves.mean[a],
                  colour: slotColour(tk, a),
                  width: 2.5,
                  opacity,
                })),
                ...(each
                  ? ARMS.map((_, a) => ({
                      x: curves.regret[a].flatMap(() => [...steps, NaN]),
                      y: curves.regret[a].flatMap((r) => [...r, NaN]),
                      colour: slotColour(tk, a),
                      width: 1,
                      opacity: 0.45,
                    }))
                  : []),
              ]),
            ]
          : [],
        {
          figure: fig,
          x: {
            label: 'evaluations after the design',
            limits: [1, iterations],
            format: (v) => (Number.isInteger(v) ? String(v) : ''),
          },
          y: { label: 'cumulative regret', limits: rRange },
        },
      )
    },
    [curves, steps, each, iterations, rRange, stale, tk],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Cumulative regret of GP-UCB over seeds"
      caption="The confidence bound on the Forrester function from seeds 1 to $S$, each run starting from a 3-point scrambled Sobol' design and making the given number of evaluations; the curves are the cumulative regret of those evaluations, $\sum (f(\lambda_t) - \min f)$, with each seed thin (when shown) and the mean over seeds thick: $\beta = 0$ blue, $\beta = 1$ orange, $\beta = 4$ green and the Srinivas schedule yellow. With the 5 default seeds, $\beta = 0$ leaves two runs (their curves lie on top of each other) and $\beta = 1$ one run in the shallow local minimum near $\lambda = 0.14$, where regret grows by about 5 per evaluation and passes 100. $\beta = 4$ never gets stuck and has the lowest mean. The Srinivas schedule never gets stuck either, but its regret grows steadily because it keeps evaluating the ends of the interval. Computed in the background."
      controls={
        <>
          <NumberField
            label="seeds (1 to $S$)"
            value={seeds}
            onChange={(v) => set({ seeds: v })}
            min={1}
            max={30}
            integer
            ladder={[5, 10, 20]}
          />
          <NumberField
            label="evaluations after the design"
            value={iterations}
            onChange={(v) => set({ iterations: v })}
            min={2}
            max={60}
            integer
            ladder={[20, 40, 60]}
          />
          <Toggle label="show each seed" value={each} onChange={(v) => set({ each: v })} />
        </>
      }
      readouts={[
        ...(curves
          ? ARMS.map((arm, a) => ({
              label: `${arm.label}: mean regret, stuck runs`,
              value: `${formatNumber(curves.mean[a][curves.mean[a].length - 1])}, ${curves.stuck[a]} of ${seeds}`,
            }))
          : []),
        ...(job.phase === 'running'
          ? [{ label: job.stageName ?? 'optimising', value: `${Math.round(100 * job.progress)}%` }]
          : []),
      ]}
    >
      <ResponsiveChart aspect={720 / 380} narrowAspect={1.2} build={build} />
    </FigureFrame>
  )
}
