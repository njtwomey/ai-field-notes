import { useCallback, useMemo, useState } from 'react'
import palette from '@design/palette.json'
import { cartesian, heatmap, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggablePoints,
  FigureFrame,
  inBox,
  NumberField,
  ResponsiveChart,
  useJob,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { contentStage } from '@/workers/stage'
import { forestWeights, SURFACE_GRID, SURFACE_GRID_Y, type SurfaceInput, type SurfaceResult } from '../_shared/forest'

const GROWN = 200
const X_LIMITS: [number, number] = [-1.6, 2.6]
const Y_LIMITS: [number, number] = [-1.2, 1.8]

/** The averaged probability surface of the first B trees of a forest, and the weights of its prediction at a query point. */
export function ForestSurface() {
  const t = useTokens()
  const { values, set } = useParams({ b: 10, minLeaf: 1, seed: 1, qx: 0.5, qy: 0.25 })
  const { b, minLeaf, seed, qx, qy } = values
  const input = useMemo((): SurfaceInput => ({ trees: GROWN, minLeaf, seed }), [minLeaf, seed])
  const stages = useMemo(
    () => [
      contentStage<undefined, SurfaceResult>({
        name: 'growing the forest',
        module: 'trees-and-ensembles/_shared/forest',
        fn: 'surface',
        input: () => input,
      }),
    ],
    [input],
  )
  const job = useJob<SurfaceResult>({ stages, inputs: [input] })
  const [last, setLast] = useState<SurfaceResult | undefined>(undefined)
  const finished = job.phase === 'done' ? job.result : undefined
  if (finished !== undefined && finished !== last) setLast(finished)
  const run = finished ?? last

  // Running sums of the trees' grids, so the average of the first B costs one division per cell.
  const cumulative = useMemo(() => {
    if (run === undefined) return []
    const cells = run.grid[0]?.length ?? 0
    const sums: Float64Array[] = []
    const acc = new Float64Array(cells)
    for (const g of run.grid) {
      for (let i = 0; i < cells; i++) acc[i] += g[i]
      sums.push(Float64Array.from(acc))
    }
    return sums
  }, [run])

  const surface = useMemo(() => {
    const sum = cumulative[Math.min(b, cumulative.length) - 1]
    if (sum === undefined) return undefined
    const n = SURFACE_GRID.length
    const z = SURFACE_GRID_Y.map((_, r) => SURFACE_GRID.map((_, c) => sum[r * n + c] / Math.min(b, cumulative.length)))
    return heatmap(z, {
      x: SURFACE_GRID,
      y: SURFACE_GRID_Y,
      smooth: 'cells',
      ramp: [...palette.diverging.negative, palette.diverging.midpoint[t.mode], ...palette.diverging.positive],
      range: [0, 1],
      label: 'forest probability of class 1',
    })
  }, [cumulative, b, t.mode])

  const weights = useMemo(() => (run ? forestWeights(run, [qx, qy], b) : []), [run, qx, qy, b])
  const view = useMemo(() => {
    if (run === undefined) return undefined
    const byClass = [0, 1].map((c) => {
      const idx = run.y.flatMap((y, i) => (y === c ? [i] : []))
      return { x: idx.map((i) => run.x[i][0]), y: idx.map((i) => run.x[i][1]) }
    })
    const held = weights.flatMap((w, i) => (w > 0 ? [i] : []))
    const p = weights.reduce((a, w, i) => a + w * run.y[i], 0)
    const eff = 1 / weights.reduce((a, w) => a + w * w, 0)
    return {
      byClass,
      held: { x: held.map((i) => run.x[i][0]), y: held.map((i) => run.x[i][1]), sizes: held.map((i) => weights[i]) },
      p,
      eff,
      count: held.length,
    }
  }, [run, weights])

  const build = useCallback(
    (fig: Figure) => {
      if (view === undefined || surface === undefined)
        return cartesian([], {
          figure: fig,
          aspect: 'equal',
          x: { label: '$x_1$', limits: X_LIMITS },
          y: { label: '$x_2$', limits: Y_LIMITS },
        })
      return cartesian(
        [
          surface,
          points([
            { name: 'class 0', ...view.byClass[0], colour: t.tab0, size: 5 },
            { name: 'class 1', ...view.byClass[1], colour: t.tab1, size: 5 },
          ]),
          ...(view.held.x.length
            ? [
                points([
                  {
                    name: 'weight in the prediction at the query',
                    ...view.held,
                    sizeRange: [5, 22] as [number, number],
                    colour: t.fg,
                    symbol: 'diamond',
                    opacity: 0.8,
                  },
                ]),
              ]
            : []),
        ],
        {
          figure: fig,
          aspect: 'equal',
          x: { label: '$x_1$', limits: X_LIMITS },
          y: { label: '$x_2$', limits: Y_LIMITS },
        },
      )
    },
    [view, surface, t],
  )

  const status = job.phase === 'running' ? ` (growing trees… ${Math.round(100 * job.progress)}%)` : ''
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="A forest's surface and its neighbours"
      caption={`Two hundred two-moons points (noise 0.3; class 0 blue, class 1 orange) and a random forest of ${GROWN} trees grown by omai on bootstrap samples, with one randomly chosen feature per split. The shading, from blue (0) to red (1), is the average class-1 probability of the first $B$ trees. One tree carves the plane into rectangles that follow its bootstrap sample; ten trees already blur the corners; by a hundred the surface has stopped changing, because more trees only move the average closer to its limit. The ink diamonds are the training points that share a leaf with the query point (green) in at least one of the first $B$ trees, sized by their weight in the forest's prediction there. The weights sum to one and the forest's probability equals the weighted fraction of class-1 neighbours, so the forest is a nearest-neighbour rule whose neighbourhood is shaped by the trees: long along directions where the label does not change, narrow across the boundary. Drag the query point.${status}`}
      controls={
        <>
          <NumberField
            label="trees averaged $B$"
            value={b}
            onChange={(v) => set({ b: v })}
            min={1}
            max={GROWN}
            step={1}
            integer
            ladder={[1, 10, 100, 200]}
          />
          <NumberField
            label="minimum leaf size"
            value={minLeaf}
            onChange={(v) => set({ minLeaf: v })}
            min={1}
            max={30}
            step={1}
            integer
            ladder={[1, 5, 20]}
          />
          <NumberField label="seed" value={seed} onChange={(v) => set({ seed: v })} min={1} max={50} step={1} integer />
        </>
      }
      readouts={[
        { label: 'forest P(class 1) at query', value: view ? formatNumber(view.p) : '…' },
        { label: 'rows with weight', value: view ? String(view.count) : '…' },
        { label: 'effective neighbours 1/Σw²', value: view ? formatNumber(view.eff) : '…' },
        { label: `out-of-bag accuracy, ${GROWN} trees`, value: run ? formatNumber(run.oobAccuracy) : '…' },
      ]}
    >
      <ResponsiveChart
        square
        build={build}
        overlay={
          <DraggablePoints
            points={[[qx, qy]]}
            constrain={inBox([X_LIMITS[0] + 0.1, X_LIMITS[1] - 0.1], [Y_LIMITS[0] + 0.1, Y_LIMITS[1] - 0.1])}
            onChange={(pts) => {
              const p = pts[0]
              if (p) set({ qx: Number(p[0].toFixed(2)), qy: Number(p[1].toFixed(2)) })
            }}
            colour={t.tab2}
            labels={['query point']}
          />
        }
      />
    </FigureFrame>
  )
}
