import { useCallback, useMemo, useState } from 'react'
import { band, cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useJob, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { contentStage } from '@/workers/stage'
import type { BandCurves, TreeInput, TreeResult } from '../_shared/quantile-studies'

const Y_LIMITS: [number, number] = [-2.6, 2.6]

/** 90% bands from a quantile regression forest and from quantile gradient boosting on the same heteroscedastic sample. */
export function TreeQuantileBands() {
  const t = useTokens()
  const { values, set } = useParams({
    trees: 100,
    minLeaf: 10,
    learningRate: 0.1,
    depth: 3,
    growth: 0.5,
    n: 300,
    seed: 1,
  })
  const input = useMemo((): TreeInput => ({ ...values }), [values])
  const stages = useMemo(
    () => [
      contentStage<undefined, TreeResult>({
        name: 'growing trees',
        module: 'robust-and-quantile-regression/_shared/quantile-studies',
        fn: 'trees',
        input: () => input,
      }),
    ],
    [input],
  )
  const job = useJob<TreeResult>({ stages, inputs: [input] })
  const [last, setLast] = useState<TreeResult | undefined>(undefined)
  const finished = job.phase === 'done' ? job.result : undefined
  if (finished !== undefined && finished !== last) setLast(finished)
  const run = finished ?? last

  const panel = useCallback(
    (fig: Figure, curves: BandCurves | undefined, name: string, colour: string) => {
      if (run === undefined || curves === undefined)
        return cartesian([], {
          figure: fig,
          x: { label: '$x$', limits: [0, 1] },
          y: { label: '$y$', limits: Y_LIMITS },
        })
      return cartesian(
        [
          points([{ name: 'training data', x: run.x, y: run.y, colour: t.tab0, size: 3, opacity: 0.5 }]),
          band([
            {
              name: `${name}, 5% to 95%`,
              x: run.grid,
              lower: curves.lower,
              upper: curves.upper,
              colour,
              opacity: 0.25,
            },
          ]),
          lines([
            { name: `${name}, median`, x: run.grid, y: curves.median, colour, width: 2 },
            { name: 'true 5% and 95%', x: run.grid, y: run.truth.lower, colour: t.fg, dash: 'dashed', width: 1 },
            { x: run.grid, y: run.truth.upper, colour: t.fg, dash: 'dashed', width: 1 },
          ]),
        ],
        { figure: fig, x: { label: '$x$', limits: [0, 1] }, y: { label: '$y$', limits: Y_LIMITS } },
      )
    },
    [run, t],
  )
  const buildForest = useCallback((fig: Figure) => panel(fig, run?.forest, 'quantile forest', t.tab2), [panel, run, t])
  const buildBoosting = useCallback(
    (fig: Figure) => panel(fig, run?.boosting, 'quantile boosting', t.tab1),
    [panel, run, t],
  )

  const show = (f: (r: TreeResult) => number) => (run ? formatNumber(f(run)) : '…')
  const status =
    job.phase === 'running'
      ? ` (growing trees… ${Math.round(100 * job.progress)}%)`
      : job.phase === 'error'
        ? ` (failed: ${String(job.error)})`
        : ''

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Nonlinear quantile bands from trees"
      caption={`${values.n} training points from $y = \\sin(2\\pi x) + (0.1 + ${formatNumber(values.growth)}x)\\epsilon$ with standard normal $\\epsilon$ (omai's heteroscedastic generator); the dashed ink lines are the true 5% and 95% quantiles. Left: a quantile regression forest (green) of ${values.trees} trees with at least ${values.minLeaf} points per leaf; one forest serves every level, each read off the forest-weighted training targets. Right: three gradient-boosting models (orange) of ${values.trees} depth-${values.depth} trees each, fitted to the pinball loss at 0.05, 0.5 and 0.95 with learning rate ${formatNumber(values.learningRate)}. Coverage, width and mean pinball loss of the 90% band are measured on 2000 fresh points. The forest's band is a step function and flattens near the ends of the range; boosting's extreme quantiles overfit as rounds accumulate, which shows as undercoverage.${status}`}
      controls={
        <>
          <NumberField
            label="trees (both)"
            value={values.trees}
            onChange={(v) => set({ trees: v })}
            min={5}
            max={300}
            integer
            ladder={[10, 50, 100, 200]}
          />
          <NumberField
            label="forest: minimum leaf size"
            value={values.minLeaf}
            onChange={(v) => set({ minLeaf: v })}
            min={1}
            max={50}
            integer
            ladder={[1, 5, 10, 20]}
          />
          <NumberField
            label="boosting: learning rate"
            value={values.learningRate}
            onChange={(v) => set({ learningRate: v })}
            min={0.01}
            max={1}
            log
            ladder={[0.03, 0.1, 0.3]}
          />
          <NumberField
            label="boosting: tree depth"
            value={values.depth}
            onChange={(v) => set({ depth: v })}
            min={1}
            max={6}
            integer
            ladder={[1, 2, 3, 4]}
          />
          <NumberField
            label="noise growth"
            value={values.growth}
            onChange={(v) => set({ growth: v })}
            min={0}
            max={1.5}
            step={0.1}
            ladder={[0, 0.5, 1]}
          />
          <NumberField
            label="training points"
            value={values.n}
            onChange={(v) => set({ n: v })}
            min={50}
            max={1000}
            integer
            ladder={[100, 300, 1000]}
          />
          <NumberField label="seed" value={values.seed} onChange={(v) => set({ seed: v })} min={0} max={999} integer />
        </>
      }
      readouts={[
        {
          label: 'coverage of the 90% band: forest / boosting',
          value: `${show((r) => r.forestScores.coverage)} / ${show((r) => r.boostingScores.coverage)}`,
        },
        {
          label: 'mean width: forest / boosting',
          value: `${show((r) => r.forestScores.width)} / ${show((r) => r.boostingScores.width)}`,
        },
        {
          label: 'mean pinball loss: forest / boosting',
          value: `${show((r) => r.forestScores.pinball)} / ${show((r) => r.boostingScores.pinball)}`,
        },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" aspect={360 / 280} build={buildForest} />
        <ResponsiveChart className="min-w-0" aspect={360 / 280} build={buildBoosting} />
      </div>
    </FigureFrame>
  )
}
