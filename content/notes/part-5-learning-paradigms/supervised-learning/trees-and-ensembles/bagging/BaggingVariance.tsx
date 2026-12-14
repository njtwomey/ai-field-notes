import { useCallback, useMemo, useState } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import { type Figure, type Range } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  useJob,
  useParams,
  useTokens,
  useHeldRange,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { contentStage } from '@/workers/stage'
import { B_MAX, GRID, truth, type VarianceInput, type VarianceResult } from './variance.stage'

const X_RANGE: Range = [0, 1]
const Y_RANGE: Range = [-2.2, 2.2]
const BS = Array.from({ length: B_MAX }, (_, k) => k + 1)
const EMPTY: VarianceResult = { empirical: [], sigma2: 0, rho: 0, treeCurves: [], firstData: { x: [], y: [] } }

/**
 * Bagged regression trees on 40 replicate training sets, grown in the stage worker (`variance.stage.ts`). The spread of the bagged prediction across replicates is its
 * variance, compared with ρσ² + (1 − ρ)σ²/B using σ² and ρ measured from the same trees.
 */
export function BaggingVariance() {
  const t = useTokens()
  const { values, set } = useParams({ b: 10, minLeaf: 1, fraction: 1 })
  const { b, minLeaf, fraction } = values

  const input = useMemo((): VarianceInput => ({ minLeaf, fraction }), [minLeaf, fraction])
  const stages = useMemo(
    () => [
      contentStage<undefined, VarianceResult>({
        name: 'growing trees',
        module: 'bagging/variance',
        fn: 'simulate',
        input: () => input,
      }),
    ],
    [input],
  )
  const job = useJob<VarianceResult>({ stages, inputs: [input] })
  const [last, setLast] = useState<VarianceResult | undefined>(undefined)
  const finished = job.phase === 'done' ? job.result : undefined
  if (finished !== undefined && finished !== last) setLast(finished)
  const sim: VarianceResult = finished ?? last ?? EMPTY

  const ready = sim.empirical.length > 0
  const theory = useMemo(
    () => (ready ? BS.map((k) => sim.rho * sim.sigma2 + ((1 - sim.rho) * sim.sigma2) / k) : []),
    [sim, ready],
  )
  // Predictions of every tree fitted to the first training set; the bag averages the first B of them.
  const bagged = useMemo(() => {
    const shown = sim.treeCurves.slice(0, b)
    return {
      shown,
      mean: shown.length ? GRID.map((_, i) => shown.reduce((a, c) => a + c[i], 0) / shown.length) : [],
    }
  }, [sim, b])

  const buildFit = useCallback(
    (fig: Figure) => {
      const many = b > 1
      return cartesian(
        [
          lines([
            {
              name: 'true function',
              x: GRID,
              y: GRID.map(truth),
              colour: t.muted,
              width: 1,
              opacity: 0.7,
              dash: 'dashed',
            },
            // Every tree of the bag in one curve broken by NaN, so the legend has one entry.
            {
              name: many ? 'individual trees' : 'one tree',
              x: bagged.shown.flatMap(() => [...GRID, Number.NaN]),
              y: bagged.shown.flatMap((c) => [...c, Number.NaN]),
              colour: t.tab1,
              ...(many ? { width: 1, opacity: 0.45 } : { width: 2 }),
            },
            { name: `bag of ${b}`, x: bagged.mean.length ? GRID : [], y: bagged.mean, colour: t.tab0, width: 2 },
          ]),
          points([{ name: 'training data', x: sim.firstData.x, y: sim.firstData.y, colour: t.muted, opacity: 0.7 }]),
        ],
        { figure: fig, x: { label: '$x$', limits: X_RANGE }, y: { label: '$y$', limits: Y_RANGE } },
      )
    },
    [bagged, b, sim, t],
  )

  const yTop = useHeldRange([0, ready ? Math.max(...sim.empirical, ...theory) * 1.05 : 0.3])
  const buildVariance = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          points([{ name: 'measured variance', x: ready ? BS : [], y: sim.empirical, colour: t.tab0 }]),
          lines([
            {
              name: '$\\rho\\sigma^2 + (1 - \\rho)\\sigma^2/B$',
              x: ready ? BS : [],
              y: theory,
              colour: t.tab1,
              width: 2,
            },
            {
              name: 'floor $\\rho\\sigma^2$',
              x: ready ? [1, B_MAX] : [],
              y: ready ? [sim.rho * sim.sigma2, sim.rho * sim.sigma2] : [],
              colour: t.muted,
              width: 1,
              opacity: 0.7,
              dash: 'dashed',
            },
          ]),
          points([
            {
              name: 'chosen $B$',
              x: ready ? [b] : [],
              y: ready ? [sim.empirical[b - 1]] : [],
              colour: t.fg,
              symbol: 'diamond',
              size: 12,
            },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'number of trees $B$', limits: [1, B_MAX] },
          y: { label: 'variance of prediction', limits: yTop },
        },
      ),
    [sim, theory, b, yTop, t, ready],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Variance of a bagged tree against the number of trees"
      caption="Forty training sets of 50 points each are drawn from $y = \sin(2\pi x)$ plus Gaussian noise of sd 0.5. On each, $B$ unpruned regression trees are fitted to bootstrap samples and averaged. Left: the first training set (grey), each of its $B$ bootstrap trees as a thin orange line, and the bag, their average (blue); the true function is dashed grey. Right: the variance of the bagged prediction across the forty training sets, averaged over $x$ (blue dots), with the formula $\rho\sigma^2 + (1 - \rho)\sigma^2/B$ (orange) computed from the measured single-tree variance $\sigma^2$ and between-tree correlation $\rho$. The variance falls like $1/B$ and levels off at $\rho\sigma^2$ (dashed grey). Smaller resamples make the trees less alike (lower $\rho$) but individually noisier (higher $\sigma^2$). Drag the vertical line at $B$, or use the slider."
      controls={
        <>
          <NumberField
            label="trees $B$"
            value={b}
            onChange={(v) => set({ b: v })}
            min={1}
            max={B_MAX}
            step={1}
            integer
          />
          <NumberField
            label="minimum leaf size"
            value={minLeaf}
            onChange={(v) => set({ minLeaf: v })}
            min={1}
            max={10}
            step={1}
            integer
          />
          <NumberField
            label="resample size / $n$"
            value={fraction}
            onChange={(v) => set({ fraction: v })}
            min={0.2}
            max={1}
            step={0.05}
          />
        </>
      }
      readouts={[
        { label: 'σ² (one tree)', value: ready ? formatNumber(sim.sigma2) : '…' },
        { label: 'ρ', value: ready ? formatNumber(sim.rho) : '…' },
        { label: 'variance at B', value: ready ? formatNumber(sim.empirical[b - 1]) : '…' },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" aspect={360 / 320} narrowAspect={1.2} build={buildFit} />
        <ResponsiveChart
          className="min-w-0"
          aspect={360 / 320}
          narrowAspect={1.2}
          build={buildVariance}
          overlay={
            <DraggableLine
              colour={t.tab2}
              axis="x"
              value={b}
              onChange={(v) => set({ b: Math.round(v) })}
              min={1}
              max={B_MAX}
              step={1}
              label="B"
            />
          }
        />
      </div>
    </FigureFrame>
  )
}
