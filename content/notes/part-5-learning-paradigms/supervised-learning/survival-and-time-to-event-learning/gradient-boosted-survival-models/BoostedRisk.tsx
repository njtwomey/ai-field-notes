import { useCallback, useMemo, useState } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useJob, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { contentStage } from '@/workers/stage'
import type { BoostStudyInput, BoostStudyResult } from '../_shared/boosted-cox'

/** The learned log relative risk along x1 for linear and boosted Cox models, and the boosting loss curves. */
export function BoostedRisk() {
  const t = useTokens()
  const { values, set } = useParams({ rounds: 150, learningRate: 0.1, maxDepth: 2, n: 400, seed: 1 })
  const input = useMemo(
    (): BoostStudyInput => ({
      n: values.n,
      rounds: values.rounds,
      learningRate: values.learningRate,
      maxDepth: values.maxDepth,
      seed: values.seed,
    }),
    [values.n, values.rounds, values.learningRate, values.maxDepth, values.seed],
  )
  const stages = useMemo(
    () => [
      contentStage<undefined, BoostStudyResult>({
        name: 'boosting',
        module: 'gradient-boosted-survival-models/boost',
        fn: 'study',
        input: () => input,
      }),
    ],
    [input],
  )
  const job = useJob<BoostStudyResult>({ stages, inputs: [input] })
  const [last, setLast] = useState<BoostStudyResult | undefined>(undefined)
  const finished = job.phase === 'done' ? job.result : undefined
  if (finished !== undefined && finished !== last) setLast(finished)
  const r = finished ?? last

  const buildRisk = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name: 'truth: $1.5 x_1^2$',
              x: r ? r.grid : [],
              y: r ? r.truth : [],
              colour: t.fg,
              dash: 'dashed',
              width: 1.5,
            },
            { name: 'linear Cox', x: r ? r.grid : [], y: r ? r.cox : [], colour: t.tab0, width: 2 },
            { name: 'boosted Cox', x: r ? r.grid : [], y: r ? r.boosted : [], colour: t.tab1, width: 2.5 },
          ]),
        ],
        {
          figure: fig,
          x: { label: '$x_1$ ($x_2 = 0$)', limits: [-1.5, 1.5] },
          y: { label: 'log relative risk (centred)', limits: [-1.8, 2.6] },
        },
      ),
    [r, t],
  )

  const buildLoss = useCallback(
    (fig: Figure) => {
      const rounds = r ? r.trainLoss.map((_, k) => k) : []
      const all = r ? [...r.trainLoss, ...r.testLoss] : [4, 5]
      const lo = Math.min(...all)
      const hi = Math.max(...all)
      return cartesian(
        [
          lines([
            { name: 'training', x: rounds, y: r ? r.trainLoss : [], colour: t.tab1, width: 2 },
            { name: 'test', x: rounds, y: r ? r.testLoss : [], colour: t.tab2, width: 2 },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'boosting round', limits: [0, Math.max(1, rounds.length - 1)] },
          y: {
            label: 'negative partial log-likelihood per event',
            limits: [lo - 0.02 * (hi - lo), hi + 0.02 * (hi - lo)],
          },
        },
      )
    },
    [r, t],
  )

  const best = r ? r.testLoss.indexOf(Math.min(...r.testLoss)) : 0
  const status =
    job.phase === 'running'
      ? ` (running… ${Math.round(100 * job.progress)}%)`
      : job.phase === 'error'
        ? ` (failed: ${String(job.error)})`
        : ''

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Boosting the Cox partial likelihood"
      caption={`${values.n} simulated subjects with two features uniform on $[-1.5, 1.5]$ and log hazard ratio $1.5 x_1^2 + 0.5 x_2$ (Weibull shape 1.5, light censoring). Left: the log relative risk along $x_1$ at $x_2 = 0$ from a linear Cox model (blue), which can only tilt a line through the U, and from ${values.rounds} rounds of gradient boosting (orange) with depth-${values.maxDepth} regression trees fitted to the gradient of the partial log-likelihood; the dashed ink curve is the truth; each curve is centred, because a Cox risk is identified only up to a constant. Right: the loss on the training cohort (orange) keeps falling while the loss on a test cohort (green) of the same size turns up once the trees start fitting noise.${status}`}
      controls={
        <>
          <NumberField
            label="rounds"
            value={values.rounds}
            onChange={(v) => set({ rounds: v })}
            min={1}
            max={1000}
            integer
            ladder={[50, 150, 500]}
          />
          <NumberField
            label="learning rate"
            value={values.learningRate}
            onChange={(v) => set({ learningRate: v })}
            min={0.01}
            max={1}
            step={0.01}
            ladder={[0.03, 0.1, 0.3]}
          />
          <NumberField
            label="tree depth"
            value={values.maxDepth}
            onChange={(v) => set({ maxDepth: v })}
            min={1}
            max={6}
            integer
            ladder={[1, 2, 4]}
          />
          <NumberField
            label="subjects"
            value={values.n}
            onChange={(v) => set({ n: v })}
            min={100}
            max={1000}
            integer
            ladder={[200, 400, 800]}
          />
          <NumberField label="seed" value={values.seed} onChange={(v) => set({ seed: v })} min={0} max={999} integer />
        </>
      }
      readouts={[
        {
          label: "test Harrell's C: linear / boosted / truth",
          value: r
            ? `${formatNumber(r.concordance.cox, { digits: 3 })} / ${formatNumber(r.concordance.boosted, { digits: 3 })} / ${formatNumber(r.concordance.truth, { digits: 3 })}`
            : '…',
        },
        { label: 'round with the lowest test loss', value: r ? String(best) : '…' },
        {
          label: 'linear Cox coefficients',
          value: r ? r.coxBeta.map((b) => formatNumber(b, { digits: 2 })).join(', ') : '…',
        },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" aspect={360 / 280} build={buildRisk} />
        <ResponsiveChart className="min-w-0" aspect={360 / 280} build={buildLoss} />
      </div>
    </FigureFrame>
  )
}
