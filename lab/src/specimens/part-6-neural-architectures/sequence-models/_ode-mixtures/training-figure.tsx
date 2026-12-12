/** The training figure of the stochastic vector field mixture pages. */
import { useCallback, useMemo, type ReactNode } from 'react'
import { cartesian, lines, type Layer } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, ResponsiveChart, useTokens } from 'omai-render/react'
import { meanOf, thin } from './shared'
import type { SvfmRun } from './svfm-types'

/** The training figure: the minibatch objective, the work of the realised paths and the path losses at checkpoints. */
export function TrainingFigure({
  run,
  marker,
  lossLabel,
}: {
  run: SvfmRun | null
  /** The checkpoint marker (a DraggableLine on the iteration axis), drawn over every chart. */
  marker: ReactNode
  lossLabel: string
}) {
  const t = useTokens()
  const steps = run?.steps ?? 1
  const series = useMemo(() => {
    if (!run) return null
    const c = run.checkpoints
    return {
      x: c.map((k) => k.step),
      mean: c.map((k) => meanOf(k.nfe)),
      batch: c.map((k) => k.batchNfe),
      t: c.map((k) => Math.max(1e-6, k.transport)),
      v: c.map((k) => Math.max(1e-6, k.variance)),
    }
  }, [run])
  const x = useMemo(() => ({ label: 'iteration', limits: [0, Math.max(1, steps)] as [number, number] }), [steps])
  const buildLoss = useCallback(
    (fig: Figure) =>
      cartesian(run && run.loss.length > 0 ? [lines([{ name: lossLabel, ...thin(run.loss), colour: t.tab2 }])] : [], {
        figure: fig,
        title: 'objective (minibatch)',
        legend: false,
        x,
        y: { label: lossLabel },
      }),
    [run, lossLabel, x, t],
  )
  const withSeries = (make: (s: NonNullable<typeof series>) => Layer[]) =>
    series && series.x.length > 0 ? make(series) : []
  const buildNfe = useCallback(
    (fig: Figure) =>
      cartesian(
        withSeries((s) => [
          lines([
            { name: 'mean per point', x: s.x, y: s.mean, colour: t.tab3, markers: true },
            { name: 'all points as one system', x: s.x, y: s.batch, colour: t.tab4, dash: 'dashed', markers: true },
          ]),
        ]),
        {
          figure: fig,
          title: 'NFE of the realised paths',
          x,
          y: { label: 'function evaluations', limits: { kind: 'auto', includeZero: true } },
        },
      ),
    // oxlint-disable-next-line react-hooks/exhaustive-deps -- withSeries follows series
    [series, x, t],
  )
  const buildPaths = useCallback(
    (fig: Figure) =>
      cartesian(
        withSeries((s) => [
          lines([
            { name: 'TLoss', x: s.x, y: s.t, colour: t.tab5, markers: true },
            { name: 'VLoss', x: s.x, y: s.v, colour: t.tab6, dash: 'dashed', markers: true },
          ]),
        ]),
        { figure: fig, title: 'TLoss and VLoss', x, y: { label: 'loss (log)', scale: 'log' } },
      ),
    // oxlint-disable-next-line react-hooks/exhaustive-deps -- withSeries follows series
    [series, x, t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Training"
      purpose="The objective over the run, the work of solving the realised paths, and the path losses; the marker picks the model shown above."
      caption="Left: the minibatch objective. Middle: function evaluations (NFE) of the shown points' realised paths at each checkpoint, solved by Dormand–Prince (omai RK45, rtol 10⁻⁴): the mean over points solved one at a time, and all of them solved as one system (the NFE usually reported, which the hardest points set). Right: TLoss (eq. 8) and VLoss (eq. 9) on the whole set, whether or not they were trained on. Drag the iteration marker on any chart to show that checkpoint's model above; it starts at the last checkpoint."
    >
      <div className="grid grid-cols-1 gap-2 md:grid-cols-3">
        <ResponsiveChart aspect={1.3} build={buildLoss} overlay={marker} />
        <ResponsiveChart aspect={1.3} build={buildNfe} overlay={marker} />
        <ResponsiveChart aspect={1.3} build={buildPaths} overlay={marker} />
      </div>
    </FigureFrame>
  )
}
