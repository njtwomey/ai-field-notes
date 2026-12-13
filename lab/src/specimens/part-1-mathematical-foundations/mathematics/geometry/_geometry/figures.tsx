import { makeBlobs } from 'omai-engine/datasets'
import { contourLines, convexHull, covarianceEllipse, polygonArea } from 'omai-engine/numerics/geometry'
import { keyFromPath, uniform } from 'omai-engine/random'
import {
  add,
  cos,
  cumsum,
  item,
  linspace,
  mul,
  reshape,
  sin,
  square,
  sub,
  toArray,
  toFlat,
  type Tensor,
} from 'omai-engine/tensor'
import { useCallback, useMemo } from 'react'
import { cartesian, heatmap, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  ControlPanel,
  DraggablePoints,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  useParams,
  useTokens,
  Select,
} from 'omai-render/react'
import { lttb, minMaxDecimate } from '@lab/drawing/decimate'

const SEED = 1

/** The columns of an [n, 2] array of points. */
const columns = (rows: readonly (readonly number[])[]) => ({
  x: rows.map((p) => p[0] ?? NaN),
  y: rows.map((p) => p[1] ?? NaN),
})

// ---------------------------------------------------------------------------------------------------------------------
// 1. Covariance ellipses and a convex hull.

const MASSES = [0.5, 0.9, 0.99]

export function EllipseSpecimen() {
  const t = useTokens()
  const { values, set } = useParams({ sx: 2, sy: 1, rho: 0.6, mx: 0, my: 0 })
  const { sx, sy, rho, mx, my } = values
  const ellipses = useMemo(() => {
    const cov = [
      [sx * sx, rho * sx * sy],
      [rho * sx * sy, sy * sy],
    ]
    return MASSES.map((mass) => {
      const e = covarianceEllipse([mx, my], cov, { confidence: mass })
      const ring = toArray(e.points as Tensor) as number[][]
      return {
        k: Math.sqrt(-2 * Math.log(1 - mass)),
        semiAxes: toFlat(e.semiAxes as Tensor),
        angle: e.angle,
        ...columns([...ring, ring[0] ?? [NaN, NaN]]),
      }
    })
  }, [mx, my, sx, sy, rho])
  const colours = [t.tab0, t.tab1, t.tab2]
  const ninety = ellipses[1]
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines(
            ellipses.map((e, i) => ({
              name: `${(MASSES[i] ?? 0) * 100}% mass`,
              x: e.x,
              y: e.y,
              colour: colours[i] ?? t.fg,
            })),
          ),
        ],
        { figure: fig, aspect: 'equal', x: { label: 'x₁', limits: [-8, 8] }, y: { label: 'x₂', limits: [-6, 6] } },
      ),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [ellipses, t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Covariance ellipses at a chosen probability mass"
      purpose="The level sets (x − μ)ᵀ Σ⁻¹ (x − μ) = k² of a 2-D Gaussian with k = √(−2 ln(1 − mass)): their semi-axes are k√λ along the eigenvectors of Σ."
      controls={
        <ControlPanel title="covariance" columns={3}>
          <NumberField label="σ₁" value={sx} onChange={(v) => set({ sx: v })} min={0.2} max={3} step={0.05} />
          <NumberField label="σ₂" value={sy} onChange={(v) => set({ sy: v })} min={0.2} max={3} step={0.05} />
          <NumberField
            label="correlation ρ"
            value={rho}
            onChange={(v) => set({ rho: v })}
            min={-0.95}
            max={0.95}
            step={0.05}
          />
        </ControlPanel>
      }
      readouts={[
        { label: 'k at 90%', value: (ninety?.k ?? NaN).toFixed(3) },
        { label: 'semi-axes (90%)', value: (ninety?.semiAxes ?? []).map((r) => r.toFixed(2)).join(', ') },
        { label: 'angle', value: `${(((ninety?.angle ?? NaN) * 180) / Math.PI).toFixed(1)}°` },
      ]}
      caption="omai-engine's covarianceEllipse at confidence 0.5, 0.9 and 0.99. Drag the centre to move the mean; the fields set Σ. The three ellipses hold 50%, 90% and 99% of the mass: k = 1.18, 2.15 and 3.03, so each is the same ellipse scaled. With ρ = 0 the axes line up with the coordinates."
    >
      <ResponsiveChart
        aspect={16 / 12}
        build={build}
        overlay={
          <DraggablePoints
            points={[[mx, my]]}
            onChange={(p) => {
              const [x, y] = p[0] ?? [mx, my]
              set({ mx: Math.min(6, Math.max(-6, x)), my: Math.min(5, Math.max(-5, y)) })
            }}
            labels={['μ']}
          />
        }
      />
    </FigureFrame>
  )
}

const HULL_POINTS = makeBlobs(keyFromPath(SEED, 'hull'), { n: 60, centers: [[0, 0]], sd: 1 }).data.x as Tensor
const HULL_ROWS = toArray(HULL_POINTS) as number[][]
const GRID = toFlat(linspace(-3, 3, 90))
/** f(x, y) = sin x cos y + 0.1x² on the grid: rows by y, columns by x. */
const FIELD = (() => {
  const x = reshape(linspace(-3, 3, 90), [1, 90])
  const y = reshape(linspace(-3, 3, 90), [90, 1])
  return toArray(add(mul(sin(x), cos(y)), mul(0.1, square(x))) as Tensor) as number[][]
})()

export function HullContourSpecimen() {
  const t = useTokens()
  const { values, set } = useParams({ level: 1 })
  const level = values.level
  const hull = useMemo(() => {
    const idx = convexHull(HULL_POINTS)
    const ring = idx.map((i) => HULL_ROWS[i] ?? [NaN, NaN])
    return { idx, area: item(polygonArea(ring)), ...columns([...ring, ring[0] ?? [NaN, NaN]]) }
  }, [])
  const paths = useMemo(() => contourLines(FIELD, level, { x: GRID, y: GRID }), [level])
  // All pieces as one polyline, broken by NaN between pieces.
  const contour = useMemo(() => {
    const x: number[] = []
    const y: number[] = []
    for (const path of paths) {
      for (const [a, b] of path) {
        x.push(a)
        y.push(b)
      }
      x.push(NaN)
      y.push(NaN)
    }
    return { x, y }
  }, [paths])
  const pts = useMemo(() => columns(HULL_ROWS), [])
  const buildHull = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([{ name: 'hull', x: hull.x, y: hull.y, colour: t.tab1 }]),
          points([{ name: 'points', x: pts.x, y: pts.y, colour: t.tab0 }]),
        ],
        { figure: fig, title: 'convex hull', aspect: 'equal', x: { label: 'x₁' }, y: { label: 'x₂' } },
      ),
    [hull, pts, t],
  )
  const buildContour = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          heatmap(FIELD, { x: GRID, y: GRID, ramp: 'viridis', label: 'f(x, y)', opacity: 0.7 }),
          lines([{ name: 'contour', x: contour.x, y: contour.y, colour: t.fg, width: 2 }]),
        ],
        {
          figure: fig,
          title: 'contour of f',
          aspect: 'equal',
          x: { label: 'x', limits: [-3, 3] },
          y: { label: 'y', limits: [-3, 3] },
          legend: false,
        },
      ),
    [contour, t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Convex hull and contour lines"
      purpose="The convex hull is the smallest convex polygon holding every point; a contour is the polyline where a field crosses one level, joined from marching-squares segments."
      controls={
        <NumberField
          label="contour level"
          value={level}
          onChange={(v) => set({ level: v })}
          min={-0.8}
          max={1.8}
          step={0.02}
        />
      }
      readouts={[
        { label: 'hull vertices', value: String(hull.idx.length) },
        { label: 'hull area', value: hull.area.toFixed(3) },
        { label: 'contour pieces', value: String(paths.length) },
      ]}
      caption="omai-engine's convexHull and polygonArea on 60 points from makeBlobs (left), and contourLines (marching squares) on f(x, y) = sin x cos y + 0.1x² (right) at the chosen level. Move the level: pieces appear, merge and split where the level passes a saddle of f."
    >
      <div className="grid w-full grid-cols-1 gap-2 md:grid-cols-2">
        <div className="min-w-0">
          <ResponsiveChart aspect={1.1} build={buildHull} />
        </div>
        <div className="min-w-0">
          <ResponsiveChart aspect={1.1} build={buildContour} />
        </div>
      </div>
    </FigureFrame>
  )
}

// ---------------------------------------------------------------------------------------------------------------------
// 2. Decimation for drawing.

type Decimator = 'lttb' | 'minmax' | 'stride'
const DECIMATORS: { value: Decimator; label: string }[] = [
  { value: 'lttb', label: 'LTTB' },
  { value: 'minmax', label: 'min–max per bucket' },
  { value: 'stride', label: 'every k-th point' },
]
const WALK_N = 5000
const WALK_X = Array.from({ length: WALK_N }, (_, i) => i)
/** A seeded random walk of uniform steps on [−½, ½], with one spike at t = 3100. */
const WALK_Y = toFlat(cumsum(sub(uniform(keyFromPath(SEED, 'decimate'), [WALK_N]), 0.5)) as Tensor).map(
  (v, i) => v + (i === 3100 ? 12 : 0),
)

export function DecimationSpecimen() {
  const t = useTokens()
  const { values, set } = useParams({ method: 'stride' as Decimator, points: 60 })
  const { method } = values
  const keep = Math.max(10, Math.round(values.points))
  const kept = useMemo(() => {
    if (method === 'stride') {
      const idx = Array.from({ length: keep }, (_, j) => Math.round((j * (WALK_N - 1)) / (keep - 1)))
      return { x: idx, y: idx.map((i) => WALK_Y[i] ?? NaN) }
    }
    const k = method === 'lttb' ? lttb(WALK_X, WALK_Y, keep) : minMaxDecimate(WALK_X, WALK_Y, Math.floor(keep / 2) - 1)
    return { x: toFlat(k.x), y: toFlat(k.y) }
  }, [method, keep])
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: `all ${WALK_N} points`, x: WALK_X, y: WALK_Y, colour: t.tab0, width: 0.75 },
            { name: `${kept.x.length} kept`, x: kept.x, y: kept.y, colour: t.tab1 },
          ]),
          points([{ name: 'kept points', x: kept.x, y: kept.y, colour: t.tab1, size: 4 }]),
        ],
        { figure: fig, x: { label: 't' }, y: { label: 'value' } },
      ),
    [kept, t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Decimating a long line for drawing"
      purpose="Largest-triangle-three-buckets keeps the points that shape the line, so a spike survives decimation to 60 points; taking every k-th point loses it."
      controls={
        <ControlPanel title="decimation" columns={2}>
          <Select label="method" value={method} options={DECIMATORS} onChange={(v) => set({ method: v })} />
          <NumberField
            label="points kept"
            value={keep}
            onChange={(v) => set({ points: v })}
            min={10}
            max={400}
            step={10}
            integer
          />
        </ControlPanel>
      }
      caption="A 5000-step random walk (omai-engine random.uniform, seeded) with one spike at t = 3100, decimated by the lab's drawing helpers (lttb, minMaxDecimate). It opens on 'every k-th point', which misses the spike; switch to LTTB or min–max and it is kept."
    >
      <ResponsiveChart aspect={720 / 280} narrowAspect={1.3} build={build} />
    </FigureFrame>
  )
}
