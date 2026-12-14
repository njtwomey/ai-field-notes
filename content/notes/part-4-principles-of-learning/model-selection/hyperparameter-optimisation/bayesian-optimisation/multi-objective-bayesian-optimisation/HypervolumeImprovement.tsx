import { useCallback, useMemo } from 'react'
import { cartesian, heatmap, points, polygons } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  chain,
  DraggablePoints,
  FigureFrame,
  inBox,
  NumberField,
  onGrid,
  ResponsiveChart,
  Toggle,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { hypervolume, paretoFront } from 'omai-engine/optim'
import { linspace, toFlat } from 'omai-engine/tensor'
import { expectedHypervolumeImprovement } from 'omai-engine/tune'
import palette from '@design/palette.json'

/** Evaluated outcomes (validation error, latency in ms): the worked example's front and three dominated points. */
const EVALUATED: [number, number][] = [
  [0.1, 80],
  [0.15, 40],
  [0.25, 20],
  [0.18, 60],
  [0.27, 45],
  [0.12, 95],
]
const X_RANGE = [0, 0.35] as const
const Y_RANGE = [0, 120] as const
/** Cells per side of the EHVI map. */
const CELLS = 71
const Q_HANDLE = chain(onGrid(0.005, 1), inBox([0.02, 0.34], [2, 118]))
const R_HANDLE = chain(onGrid(0.005, 1), inBox([0.2, 0.34], [60, 118]))

type Pt = readonly [number, number]

/**
 * The region a two-objective front dominates inside the reference box, as one polygon from the staircase up to the
 * top edge r₂: drawing only, the volume itself comes from `hypervolume`.
 */
function staircase(front: readonly Pt[], r: Pt): [number, number][] {
  const edge: [number, number][] = []
  front.forEach(([a, b], i) => {
    const next = i + 1 < front.length ? front[i + 1][0] : r[0]
    edge.push([a, b], [next, b])
  })
  return [...edge, [r[0], r[1]], [front[0][0], r[1]]]
}

/**
 * The part of the box [q, r] that the front does not already dominate, as rectangles: for each x between q₁ and r₁,
 * from q₂ up to the lowest second objective among front points to the left of x (or r₂). Drawing only; its area is
 * the hypervolume improvement.
 */
function newRegion(front: readonly Pt[], q: Pt, r: Pt): [number, number][][] {
  const cuts = [q[0], ...front.map((p) => p[0]).filter((v) => v > q[0] && v < r[0]), r[0]]
  const ceiling = (x: number) => Math.min(r[1], ...front.filter((p) => p[0] <= x).map((p) => p[1]))
  return cuts.slice(0, -1).map((c, i) => {
    const h = Math.max(q[1], ceiling(c))
    return [
      [c, q[1]],
      [cuts[i + 1], q[1]],
      [cuts[i + 1], h],
      [c, h],
    ]
  })
}

/**
 * A two-objective front, the region it dominates up to a reference point, and the hypervolume a new outcome would add;
 * optionally the expected hypervolume improvement of a candidate whose predicted outcome has its mean at each point.
 */
export function HypervolumeImprovement() {
  const t = useTokens()
  const { values, set } = useParams({ q1: 0.12, q2: 50, r1: 0.3, r2: 100, ehvi: false as boolean, sd1: 0.02, sd2: 10 })
  const { q1, q2, r1, r2, ehvi, sd1, sd2 } = values
  const r: Pt = [r1, r2]
  const q: Pt = [q1, q2]

  const front = useMemo(() => {
    // The non-dominated rows, ordered by the first objective so the staircase can be drawn left to right.
    const indices = paretoFront(EVALUATED).sort((a, b) => EVALUATED[a][0] - EVALUATED[b][0])
    return { indices, points: indices.map((i) => EVALUATED[i]) }
  }, [])
  const dominated = EVALUATED.filter((_, i) => !front.indices.includes(i))
  // Only points strictly inside the reference box dominate any of it.
  const inBoxFront = front.points.filter(([a, b]) => a < r1 && b < r2)

  const hv = hypervolume(front.points, [r1, r2])
  // The hypervolume improvement of q: the hypervolume with q added, less the hypervolume without it.
  const hvi = hypervolume([...front.points, [q1, q2]], [r1, r2]) - hv
  const ehviHere = toFlat(expectedHypervolumeImprovement([[q1, q2]], [[sd1, sd2]], front.points, [r1, r2]))[0]

  const map = useMemo(() => {
    if (!ehvi) return null
    const xs = toFlat(linspace(X_RANGE[0], X_RANGE[1], CELLS))
    const ys = toFlat(linspace(Y_RANGE[0], Y_RANGE[1], CELLS))
    const means = ys.flatMap((y) => xs.map((x) => [x, y]))
    const value = toFlat(
      expectedHypervolumeImprovement(
        means,
        means.map(() => [sd1, sd2]),
        front.points,
        [r1, r2],
      ),
    )
    const z = ys.map((_, i) => value.slice(i * CELLS, (i + 1) * CELLS))
    return heatmap(z, { x: xs, y: ys, ramp: palette.sequential, label: 'EHVI', opacity: 0.75 })
  }, [ehvi, sd1, sd2, r1, r2, front])

  const gain = hvi > 0 ? newRegion(inBoxFront, q, r) : null
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          ...(map ? [map] : []),
          polygons([
            ...(inBoxFront.length > 0
              ? [
                  {
                    name: 'dominated region',
                    points: staircase(inBoxFront, r),
                    colour: t.tab0,
                    opacity: 0.22,
                    edges: false,
                  },
                ]
              : []),
            ...(gain ?? []).map((points) => ({
              name: 'added by q',
              points,
              colour: t.tab1,
              opacity: 0.45,
              edges: false,
            })),
          ]),
          points([
            {
              name: 'dominated evaluations',
              x: dominated.map((p) => p[0]),
              y: dominated.map((p) => p[1]),
              colour: t.muted,
            },
            {
              name: 'Pareto front',
              x: front.points.map((p) => p[0]),
              y: front.points.map((p) => p[1]),
              labels: front.points.map((_, i) => `p${'₁₂₃₄₅₆'[i]}`),
              labelColour: t.fg,
              colour: t.tab0,
              size: 10,
            },
            {
              x: [q1, r1],
              y: [q2, r2],
              labels: ['q', 'r'],
              labelColour: t.fg,
              labelOffset: [8, -10],
              symbol: 'none',
            },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'validation error f₁', limits: X_RANGE },
          y: { label: 'latency f₂ (ms)', limits: Y_RANGE },
        },
      ),
    [map, inBoxFront, r, gain, dominated, front, q1, q2, r1, r2, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Hypervolume and the improvement a new outcome adds"
      caption="Six evaluated configurations in objective space, error against latency, both minimised. The three on the Pareto front (blue) dominate the blue shaded staircase up to the reference point $r$ (the green square); the other three (grey) add nothing. Drag the candidate outcome $q$ (green) and the reference point. The orange region is the part of the box between $q$ and $r$ that the front does not already dominate, and its area is the hypervolume improvement. At its starting place, $q = (0.12, 50)$, the hypervolume grows from 11.0 to 11.9. Moved behind the staircase, $q$ adds nothing. Switch on the expected hypervolume improvement to colour each point (blue ramp) by the EHVI of a candidate predicted there with the given posterior standard deviations: it is largest just beyond the front, and stays positive behind it, where the posterior still reaches past the staircase."
      controls={
        <>
          <Toggle label="show expected hypervolume improvement" value={ehvi} onChange={(v) => set({ ehvi: v })} />
          {ehvi && (
            <>
              <NumberField
                label="posterior sd of error"
                value={sd1}
                onChange={(v) => set({ sd1: v })}
                min={0.005}
                max={0.06}
                step={0.005}
              />
              <NumberField
                label="posterior sd of latency (ms)"
                value={sd2}
                onChange={(v) => set({ sd2: v })}
                min={1}
                max={30}
                step={1}
              />
            </>
          )}
        </>
      }
      readouts={[
        { label: 'hypervolume HV', value: formatNumber(hv) },
        { label: 'with q added', value: formatNumber(hv + hvi) },
        { label: 'improvement HVI(q)', value: formatNumber(hvi) },
        ...(ehvi ? [{ label: 'EHVI of a candidate predicted at q', value: formatNumber(ehviHere) }] : []),
        { label: 'front', value: `${front.points.length} of ${EVALUATED.length} evaluations` },
      ]}
    >
      <ResponsiveChart
        aspect={720 / 420}
        narrowAspect={1}
        build={build}
        overlay={
          <>
            <DraggablePoints
              points={[[r1, r2]]}
              constrain={R_HANDLE}
              shape="square"
              colour={t.tab2}
              labels={['r']}
              onChange={(p) => p[0] && set({ r1: p[0][0], r2: p[0][1] })}
            />
            <DraggablePoints
              points={[[q1, q2]]}
              constrain={Q_HANDLE}
              colour={t.tab2}
              labels={['q']}
              onChange={(p) => p[0] && set({ q1: p[0][0], q2: p[0][1] })}
            />
          </>
        }
      />
    </FigureFrame>
  )
}
