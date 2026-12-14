import { useCallback, useMemo, useState } from 'react'
import palette from '@design/palette.json'
import { cartesian, heatmap, lines, points } from 'omai-render/charts'
import { niceRange, type Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  useJob,
  useParams,
  useTokens,
  Choice,
  Select,
} from 'omai-render/react'
import { formatNumber, type Tokens } from 'omai-render/theme'
import { contentStage } from '@/workers/stage'
import { type ComparisonTarget, ESTIMATORS, type Estimator, SIZES, VIEWS } from '../_shared/comparison'
import type { ComparisonInput, ComparisonResult } from './comparison.stage'

/** The last value that was defined, kept while a new one is computed. */
function useLastResult<R>(result: R | undefined, initial: R): R {
  const [held, setHeld] = useState(initial)
  if (result !== undefined && result !== held) setHeld(result)
  return result ?? held
}

const TARGETS = [
  { value: 'bimodal', label: 'bimodal, 1-D' },
  { value: 'banana', label: 'banana, 2-D' },
] as const satisfies readonly { value: ComparisonTarget; label: string }[]

const LABELS: Record<Estimator, string> = {
  histogram: 'histogram',
  kernel: 'kernel',
  'nearest-neighbour': 'k-nearest-neighbour',
  mixture: 'Gaussian mixture',
  gaussian: 'single Gaussian',
}

/** Each estimator's palette slot, fixed across every panel. */
const colourOf = (t: Tokens, e: number) => [t.tab0, t.tab1, t.tab2, t.tab3, t.tab4][e] ?? t.fg

/** What each estimator's rule chose, in words. */
function tuningText(e: Estimator, v: number): string {
  if (e === 'histogram') return `${v} bins`
  if (e === 'kernel') return `factor ${formatNumber(v)}`
  if (e === 'nearest-neighbour') return `k = ${v}`
  if (e === 'mixture') return v === 1 ? '1 component' : `${v} components`
  return 'mean and covariance'
}

const average = (xs: readonly number[]) => xs.reduce((a, b) => a + b, 0) / xs.length

/** The study size nearest to n on a log scale. */
const snap = (n: number): number =>
  SIZES.reduce((best, s) => (Math.abs(Math.log(s / n)) < Math.abs(Math.log(best / n)) ? s : best), SIZES[0])

/**
 * Five density estimators, each tuned by a data-driven rule, fitted to nested samples of growing size from a bimodal
 * 1-D mixture or the 2-D banana: one panel per estimate at the chosen n, and the mean held-out log density of each
 * against n.
 */
export function EstimatorComparison() {
  const t = useTokens()
  const { values, set } = useParams({ target: 'bimodal' as ComparisonTarget, n: 100, repeats: 2, seed: 1 })
  const { target, n, repeats, seed } = values
  const stages = useMemo(
    () => [
      contentStage<undefined, ComparisonResult>({
        name: 'fitting five estimators',
        module: 'comparing-density-estimators/comparison',
        fn: 'comparison',
        input: (): ComparisonInput => ({ target, seed, repeats }),
      }),
    ],
    [target, seed, repeats],
  )
  const job = useJob<ComparisonResult>({ stages, inputs: [stages] })
  const run = useLastResult<ComparisonResult | null>(job.phase === 'done' ? job.result : undefined, null)
  const stale = job.phase === 'running'
  const s = Math.max(0, SIZES.indexOf(snap(n) as (typeof SIZES)[number]))
  const two = run?.target === 'banana'

  const means = useMemo(() => (run ? run.scores.map((bySize) => bySize.map(average)) : []), [run])
  const yRange = useMemo((): readonly [number, number] => {
    if (!run) return [-2.2, -1.7]
    const floor = run.truth - (run.target === 'banana' ? 1.6 : 0.45)
    const lo = Math.max(floor, Math.min(...means.flat()))
    return niceRange([lo, run.truth + 0.02])
  }, [run, means])

  const buildCurve = useCallback(
    (fig: Figure) =>
      cartesian(
        run
          ? [
              lines([
                {
                  name: 'true density',
                  x: [SIZES[0], SIZES[SIZES.length - 1]],
                  y: [run.truth, run.truth],
                  colour: t.fg,
                  width: 1.5,
                  dash: 'dashed',
                },
                ...ESTIMATORS.map((e, i) => ({
                  name: LABELS[e],
                  x: run.sizes,
                  y: means[i],
                  colour: colourOf(t, i),
                  width: 2,
                  opacity: stale ? 0.4 : 1,
                })),
              ]),
              points(
                ESTIMATORS.map((e, i) => ({
                  name: `${LABELS[e]} at n`,
                  x: [run.sizes[s]],
                  y: [means[i][s]],
                  colour: colourOf(t, i),
                  symbol: 'diamond' as const,
                  size: 11,
                })),
              ),
            ]
          : [],
        {
          figure: fig,
          x: { label: 'sample size $n$', scale: 'log', limits: [SIZES[0], SIZES[SIZES.length - 1]] },
          y: { label: 'held-out log density (nats per point)', limits: yRange },
        },
      ),
    [run, means, s, stale, t, yRange],
  )

  const view = VIEWS[run?.target ?? target]
  const sampleRows = useMemo(() => (run ? run.train.slice(0, run.sizes[s]) : []), [run, s])
  const top1d = run && !two ? Math.max(...run.truthGrid) * 1.6 : 1
  const top2d = run && two ? Math.max(...run.truthGrid) : 1

  const panel = useCallback(
    (values: number[] | null, colour: string) => (fig: Figure) => {
      if (!run) return cartesian([], { figure: fig, x: { label: 'x', limits: view[0] }, y: { label: 'density' } })
      if (!two) {
        return cartesian(
          [
            lines([
              values
                ? { name: 'true density', x: run.gx, y: run.truthGrid, colour: t.muted, width: 1.5, dash: 'dashed' }
                : { name: 'true density', x: run.gx, y: run.truthGrid, colour: t.fg, width: 2 },
              ...(values
                ? [{ name: 'estimate', x: run.gx, y: values.map((v) => Math.min(v, top1d)), colour, width: 2 }]
                : []),
            ]),
            points([
              {
                name: 'sample',
                x: sampleRows.map((r) => r[0]),
                y: sampleRows.map(() => -0.02),
                colour: t.muted,
                size: 4,
                opacity: 0.6,
              },
            ]),
          ],
          { figure: fig, x: { label: 'x', limits: view[0] }, y: { label: 'density', limits: [-0.04, top1d] } },
        )
      }
      const flat = values ?? run.truthGrid
      const cells = run.gx.length
      const field = run.gy.map((_, r) => flat.slice(r * cells, (r + 1) * cells))
      return cartesian(
        [
          heatmap(field, { x: run.gx, y: run.gy, ramp: palette.sequential, range: [0, top2d], label: 'density' }),
          points([
            {
              name: 'sample',
              x: sampleRows.map((r) => r[0]),
              y: sampleRows.map((r) => r[1]),
              colour: t.fg,
              size: 3,
              opacity: 0.5,
            },
          ]),
        ],
        {
          figure: fig,
          aspect: 'equal',
          x: { label: '$x_1$', limits: view[0] },
          y: { label: '$x_2$', limits: view[1] },
        },
      )
    },
    [run, two, sampleRows, t, top1d, top2d, view],
  )

  const builds = useMemo(
    () => [
      { title: 'true density', build: panel(null, t.fg) },
      ...ESTIMATORS.map((e, i) => ({
        title: `${LABELS[e]}${run ? ` (${tuningText(e, run.tuning[i][s])})` : ''}`,
        build: panel(run ? run.panels[i][s] : null, colourOf(t, i)),
      })),
    ],
    [panel, run, s, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Five density estimators as the sample grows"
      caption="Top: the true density and five estimates from the first $n$ points of one sample, each tuned by its own rule: a histogram with Freedman–Diaconis bins, a Gaussian kernel estimate with its bandwidth by likelihood cross-validation, a k-nearest-neighbour estimate with $k = \sqrt{n}$ renormalised over a box, a Gaussian mixture with its component count chosen by BIC, and a single Gaussian by maximum likelihood. Bottom: the mean log density each estimate gives to 2000 held-out points, averaged over the repeats, against $n$ on a log axis; the dashed line is the true density's score, and the gap to it estimates the Kullback–Leibler divergence from the truth. Drag the line labelled $n$, or pick $n$ from the list, to change the sample behind the panels. In one dimension the single Gaussian stops improving at about 50 points while the mixture and the kernel estimate approach the truth; in two dimensions every nonparametric estimate stays far from the truth at $n = 1000$ and the mixture leads."
      controls={
        <>
          <Choice label="target" value={target} options={TARGETS} onChange={(v) => set({ target: v })} />
          <Select
            label="sample size $n$"
            value={snap(n)}
            options={SIZES.map((v) => ({ value: v, label: String(v) }))}
            onChange={(v) => set({ n: v })}
          />
          <NumberField
            label="repeats"
            value={repeats}
            onChange={(v) => set({ repeats: v })}
            min={1}
            max={8}
            step={1}
            integer
            ladder={[1, 2, 5]}
          />
          <NumberField
            label="seed"
            value={seed}
            onChange={(v) => set({ seed: v })}
            min={0}
            max={999}
            step={1}
            integer
          />
        </>
      }
      readouts={[
        { label: 'true density', value: run ? formatNumber(run.truth) : '…' },
        ...ESTIMATORS.map((e, i) => ({
          label: LABELS[e],
          value: run ? formatNumber(means[i][s]) : '…',
        })),
      ]}
    >
      <div className={`grid grid-cols-2 gap-3 md:grid-cols-3 ${stale ? 'opacity-60' : ''}`}>
        {builds.map(({ title, build }, i) => (
          <div key={i} className="min-w-0">
            <div className="mb-1 text-xs text-muted-foreground">{title}</div>
            {two ? (
              <ResponsiveChart className="min-w-0" square build={build} />
            ) : (
              <ResponsiveChart className="min-w-0" aspect={360 / 240} build={build} />
            )}
          </div>
        ))}
      </div>
      <ResponsiveChart
        className="mt-4 min-w-0"
        aspect={720 / 300}
        build={buildCurve}
        overlay={
          <DraggableLine
            colour={t.tab5}
            axis="x"
            value={snap(n)}
            min={SIZES[0]}
            max={SIZES[SIZES.length - 1]}
            label="n"
            onChange={(v) => set({ n: snap(v) })}
          />
        }
      />
    </FigureFrame>
  )
}
