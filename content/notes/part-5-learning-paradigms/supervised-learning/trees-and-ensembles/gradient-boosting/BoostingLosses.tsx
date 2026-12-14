import { useCallback, useMemo, useState } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useJob, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { contentStage } from '@/workers/stage'
import { LOSS_GRID, type LossInput, type LossResult, lossTruth } from '../_shared/losses'

/** Gradient boosting under four regression losses on one sample with upward outliers. */
export function BoostingLosses() {
  const t = useTokens()
  const { values, set } = useParams({ outliers: 0.1, huberAlpha: 0.9, tau: 0.5, rounds: 100, seed: 1 })
  const input = useMemo((): LossInput => ({ ...values }), [values])
  const stages = useMemo(
    () => [
      contentStage<undefined, LossResult>({
        name: 'boosting four losses',
        module: 'trees-and-ensembles/_shared/losses',
        fn: 'fits',
        input: () => input,
      }),
    ],
    [input],
  )
  const job = useJob<LossResult>({ stages, inputs: [input] })
  const [last, setLast] = useState<LossResult | undefined>(undefined)
  const finished = job.phase === 'done' ? job.result : undefined
  if (finished !== undefined && finished !== last) setLast(finished)
  const run = finished ?? last

  const groups = useMemo(() => {
    if (run === undefined) return { inliers: { x: [], y: [] }, outliers: { x: [], y: [] } }
    const pick = (o: boolean) => {
      const idx = run.outlier.flatMap((b, i) => (b === o ? [i] : []))
      return { x: idx.map((i) => run.x[i]), y: idx.map((i) => run.y[i]) }
    }
    return { inliers: pick(false), outliers: pick(true) }
  }, [run])

  const colours = [t.tab0, t.tab1, t.tab2, t.tab3]
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          points([
            { name: 'data', ...groups.inliers, colour: t.muted, size: 4, opacity: 0.7 },
            { name: 'outliers', ...groups.outliers, colour: t.fg, size: 5, symbol: 'diamond' },
          ]),
          lines([
            { name: '$\\sin x$', x: LOSS_GRID, y: LOSS_GRID.map(lossTruth), colour: t.muted, width: 1, dash: 'dashed' },
            ...(run?.fits ?? []).map((f, k) => ({
              name: f.label,
              x: LOSS_GRID,
              y: f.curve,
              colour: colours[k],
              width: 2,
            })),
          ]),
        ],
        {
          figure: fig,
          x: { label: '$x$', limits: [0, 2 * Math.PI] },
          y: { label: '$y$', limits: [-2, 7] },
        },
      ),
    [groups, run, t],
  )

  const status = job.phase === 'running' ? ` (boosting… ${Math.round(100 * job.progress)}%)` : ''
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Losses for gradient boosting"
      caption={`Two hundred points (grey) from $y = \\sin x$ (dashed grey) plus Gaussian noise of sd 0.3; a fraction of them (ink diamonds) have 3 to 6 added. omai's gradient boosting fits ${values.rounds} depth-3 trees (at least 10 rows per leaf, learning rate 0.1) under four losses: squared (blue), absolute (orange), Huber (green) and quantile (amber). Squared error chases the outliers: its pseudo-residuals are the raw residuals, so each outlier pulls with its full size. Absolute error fits trees to signs and sets leaves to medians, and stays near $\\sin x$ until the outliers approach half the rows in some region. Huber is squared within a cutoff $\\delta$ and absolute beyond it; omai, like scikit-learn, sets $\\delta$ each round to the $\\alpha$-quantile of the absolute residuals, so with more than a fraction $1 - \\alpha$ of outliers $\\delta$ lands among the outliers and Huber behaves like squared error. Lower $\\alpha$ to fix it. The quantile loss at $\\tau$ estimates the conditional $\\tau$-quantile; $\\tau = 0.5$ is the absolute loss. Readouts: root mean squared distance of each fit from $\\sin x$.${status}`}
      controls={
        <>
          <NumberField
            label="fraction of outliers"
            value={values.outliers}
            onChange={(v) => set({ outliers: v })}
            min={0}
            max={0.45}
            step={0.01}
          />
          <NumberField
            label="Huber cutoff quantile $\alpha$"
            value={values.huberAlpha}
            onChange={(v) => set({ huberAlpha: v })}
            min={0.5}
            max={0.99}
            step={0.01}
            ladder={[0.5, 0.7, 0.9]}
          />
          <NumberField
            label="quantile $\tau$"
            value={values.tau}
            onChange={(v) => set({ tau: v })}
            min={0.05}
            max={0.95}
            step={0.05}
            ladder={[0.1, 0.5, 0.9]}
          />
          <NumberField
            label="rounds"
            value={values.rounds}
            onChange={(v) => set({ rounds: v })}
            min={10}
            max={500}
            step={10}
            integer
            ladder={[50, 100, 300]}
          />
          <NumberField
            label="seed"
            value={values.seed}
            onChange={(v) => set({ seed: v })}
            min={1}
            max={50}
            step={1}
            integer
          />
        </>
      }
      readouts={(run?.fits ?? []).map((f) => ({ label: f.label, value: formatNumber(f.error) }))}
    >
      <ResponsiveChart aspect={720 / 340} narrowAspect={1.1} build={build} />
    </FigureFrame>
  )
}
