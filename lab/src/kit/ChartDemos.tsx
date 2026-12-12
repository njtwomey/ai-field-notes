import { useCallback, useMemo, useState } from 'react'
import { grad } from 'omai-engine/autodiff'
import { normal } from 'omai-engine/dists'
import { cdist } from 'omai-engine/numerics/geometry'
import { ndtr } from 'omai-engine/numerics/special'
import { Generator, keyFromPath } from 'omai-engine/random'
import {
  abs,
  add,
  argmin,
  exp,
  item,
  max,
  mul,
  sin,
  square,
  sub,
  sum,
  tensor,
  toArray,
  toFlat,
  type Value,
} from 'omai-engine/tensor'
import { band, cartesian, density, histogram, lines, points, vectorField } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  DraggablePoints,
  FigureFrame,
  inBox,
  NumberField,
  ResponsiveChart,
  SeedInput,
  Tex,
  Toggle,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { grid, slot, type Vec2 } from './plot/data'

const X = grid(-4, 4, 401)

/** Several curves on one axis: hover anywhere to read every curve's value at that x. */
export function DerivativeFigure() {
  const t = useTokens()
  const { values: v, set } = useParams({ omega: 2.5, width: 1.5, logH: -1 })
  const { series, worst } = useMemo(() => {
    const [w, s, h] = [v.omega, v.width, 10 ** v.logH]
    const f = (x: Value): Value => mul(sin(mul(w, x)), exp(mul(-1 / (2 * s * s), square(x))))
    const x = tensor(X)
    // The exact derivative by omai-engine's autodiff; the central difference is the approximation on show.
    const exact = grad((u: Value) => sum(f(u)))(x)
    const fd = mul(1 / (2 * h), sub(f(add(x, h)), f(sub(x, h))))
    return {
      series: { f: toFlat(f(x)), exact: toFlat(exact), fd: toFlat(fd) },
      worst: item(max(abs(sub(exact, fd)))),
    }
  }, [v.omega, v.width, v.logH])
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'f(x)', x: X, y: series.f, colour: t.tab0 },
            { name: 'f′(x), exact', x: X, y: series.exact, colour: t.tab1 },
            { name: 'central difference', x: X, y: series.fd, colour: t.tab2, dash: 'dashed' },
          ]),
        ],
        { figure: fig, tooltip: 'axis', x: { label: 'x' }, y: { label: 'value' } },
      ),
    [series, t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Derivatives: hover to read every curve"
      purpose={
        <>
          <Tex>{String.raw`f(x) = \sin(\omega x)\,e^{-x^2/2s^2}`}</Tex>, its exact derivative and a central difference
          with step <Tex>h</Tex>.
        </>
      }
      controls={
        <>
          <NumberField
            label={<Tex>{'\\omega'}</Tex>}
            value={v.omega}
            onChange={(omega) => set({ omega })}
            min={0.5}
            max={6}
          />
          <NumberField label={<Tex>s</Tex>} value={v.width} onChange={(width) => set({ width })} min={0.4} max={3} />
          <NumberField
            label={<Tex>{String.raw`\log_{10} h`}</Tex>}
            value={v.logH}
            onChange={(logH) => set({ logH })}
            min={-4}
            max={0}
            step={0.1}
          />
        </>
      }
      readouts={[{ label: 'max |f′ − difference|', value: formatNumber(worst) }]}
      caption="Hover the chart: the axis tooltip lists all three values at the hovered x. The exact derivative comes from omai-engine's grad. Raise h to watch the difference drift from the exact derivative."
    >
      <ResponsiveChart aspect={720 / 360} narrowAspect={1.3} build={build} />
    </FigureFrame>
  )
}

const CLUSTERS = ['cluster 1', 'cluster 2', 'cluster 3']
const CENTRES: readonly Vec2[] = [
  [-2.2, -1.2],
  [2, -0.8],
  [0.2, 2.2],
]
const SHAPES = ['circle', 'rect', 'triangle']

/** Three seeded clusters; the centroids are draggable, and points take the colour of their nearest centroid. */
export function ClusterFigure() {
  const t = useTokens()
  const { values: v, set } = useParams({ spread: 0.6, seed: 3 })
  const [centroids, setCentroids] = useState<Vec2[]>([
    [-2, -1],
    [2, -1],
    [0, 2],
  ])
  const data = useMemo(() => {
    const x: number[] = []
    const y: number[] = []
    CENTRES.forEach(([cx, cy], k) => {
      const g = new Generator(keyFromPath(0, v.seed, 'cluster', k))
      x.push(...toFlat(g.normal([60], cx, v.spread)))
      y.push(...toFlat(g.normal([60], cy, v.spread)))
    })
    return { x, y, xy: tensor(x.map((px, i) => [px, y[i] ?? 0])) }
  }, [v.seed, v.spread])
  const { group, wcss } = useMemo(() => {
    const d = cdist(data.xy, tensor(centroids), 'sqeuclidean')
    const group = toFlat(argmin(d, 1))
    const rows = toArray(d) as number[][]
    return { group, wcss: group.reduce((s, k, i) => s + (rows[i]?.[k] ?? 0), 0) }
  }, [data, centroids])
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          points(
            CLUSTERS.map((name, k) => ({
              name,
              x: data.x.filter((_, i) => group[i] === k),
              y: data.y.filter((_, i) => group[i] === k),
              colour: slot(t, k),
              symbol: SHAPES[k] ?? 'circle',
            })),
          ),
        ],
        { figure: fig, aspect: 'equal', x: { label: 'x₁' }, y: { label: 'x₂' } },
      ),
    [data, group, t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Scatter groups with draggable centroids"
      purpose="Groups get a fixed slot and a marker shape; centroids are handles in ink."
      controls={
        <>
          <NumberField label="spread" value={v.spread} onChange={(spread) => set({ spread })} min={0.1} max={1.5} />
          <SeedInput value={v.seed} onChange={(seed) => set({ seed })} />
        </>
      }
      readouts={[{ label: 'within-cluster sum of squares', value: formatNumber(wcss) }]}
      caption="Drag a centroid: points recolour by their nearest centroid (squared distances from omai-engine's cdist). Equal aspect: the chart keeps its frame's size and widens one axis so a unit is the same length on both."
    >
      <ResponsiveChart
        aspect={720 / 300}
        narrowAspect={1.1}
        build={build}
        overlay={
          <DraggablePoints
            points={centroids}
            onChange={(p) => setCentroids(p.map((q): Vec2 => [q[0], q[1]]))}
            colour={t.fg}
            labels={CLUSTERS.map((c) => `centroid of ${c}`)}
          />
        }
      />
    </FigureFrame>
  )
}

const EDGES = grid(-4, 4, 41)
const PDF = normal(0, 1)

/** Bars, an area and a dashed reference line, with a threshold bound to both a field and a vertical handle. */
export function HistogramFigure() {
  const t = useTokens()
  const { values: v, set } = useParams({ threshold: 1.2 })
  const draws = useMemo(() => toFlat(new Generator(keyFromPath(0, 'histogram')).normal([4000])), [])
  const { tail, empirical } = useMemo(() => {
    const x = grid(v.threshold, 4, Math.max(2, Math.round(((4 - v.threshold) / 8) * 320) + 1))
    return {
      tail: { x, y: toFlat(PDF.prob(x)) },
      empirical: draws.filter((d) => d >= v.threshold).length / draws.length,
    }
  }, [draws, v.threshold])
  const hist = useMemo(
    () => histogram(draws, { bins: EDGES, density: true, name: 'histogram', colour: t.tab0, opacity: 0.35 }),
    [draws, t],
  )
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          hist,
          band([
            {
              name: 'tail P(X ≥ t)',
              x: tail.x,
              lower: tail.x.map(() => 0),
              upper: tail.y,
              colour: t.tab1,
              opacity: 0.45,
            },
          ]),
          density(PDF, { range: [-4, 4], n: 321, name: 'normal density', colour: t.fg, dash: 'dashed' }),
        ],
        { figure: fig, tooltip: 'axis', x: { label: 'x', limits: [-4, 4] }, y: { label: 'density' } },
      ),
    [hist, tail, t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Histogram, density and a draggable threshold"
      purpose="4000 standard normal draws (omai-engine's random Generator, seeded), their histogram, the density and the tail beyond t."
      controls={
        <NumberField
          label="threshold t"
          value={v.threshold}
          onChange={(threshold) => set({ threshold })}
          min={-3}
          max={3.5}
          step={0.05}
        />
      }
      readouts={[
        { label: 'empirical tail', value: formatNumber(empirical) },
        { label: '1 − Φ(t)', value: formatNumber(1 - item(ndtr(v.threshold))) },
      ]}
      caption="Drag the threshold line or use the field: both write the same parameter. The tooltip lists the bar, the tail and the density at the hovered x."
    >
      <ResponsiveChart
        aspect={720 / 280}
        narrowAspect={1.3}
        build={build}
        overlay={
          <DraggableLine
            axis="x"
            value={v.threshold}
            onChange={(threshold) => set({ threshold })}
            min={-3}
            max={3.5}
            step={0.05}
            label="t"
          />
        }
      />
    </FigureFrame>
  )
}

const RATES = [0.002, 0.01, 0.05]
const ITERATIONS = Array.from({ length: 2000 }, (_, i) => i + 1)

/** Values over several decades on log axes; wheel and drag zoom inside the plot. */
export function LogFigure() {
  const t = useTokens()
  const { values: v, set } = useParams({ xLog: false as boolean, yLog: true as boolean })
  const series = useMemo(
    () =>
      RATES.map((rate, k) => {
        const noise = toFlat(new Generator(keyFromPath(0, 'loss', k)).normal([ITERATIONS.length]))
        return {
          name: `learning rate ${rate}`,
          y: ITERATIONS.map((i, j) => (10 * Math.exp(-rate * i) + 1e-4 / rate) * Math.exp(0.15 * (noise[j] ?? 0))),
          k,
        }
      }),
    [],
  )
  const build = useCallback(
    (fig: Figure) =>
      cartesian([lines(series.map((c) => ({ name: c.name, x: ITERATIONS, y: c.y, colour: slot(t, c.k) })))], {
        figure: fig,
        zoom: true,
        x: { label: 'iteration', scale: v.xLog ? 'log' : 'linear' },
        y: { label: 'loss', scale: v.yLog ? 'log' : 'linear' },
      }),
    [series, v.xLog, v.yLog, t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Log axes: zoom and pan in log space"
      purpose="Three loss curves falling over several orders of magnitude."
      controls={
        <>
          <Toggle label="log x" value={v.xLog} onChange={(xLog) => set({ xLog })} />
          <Toggle label="log y" value={v.yLog} onChange={(yLog) => set({ yLog })} />
        </>
      }
      caption="Scroll over the plot to zoom about the pointer and drag to pan (the cartesian zoom option); a log axis zooms in log space, so decades stay proportional."
    >
      <ResponsiveChart aspect={720 / 280} narrowAspect={1.3} build={build} />
    </FigureFrame>
  )
}

const SIDES = ['w·x < 0', 'w·x ≥ 0']

/** Arrows and segments with equal aspect: a draggable normal vector and each point's distance to its boundary. */
export function VectorFigure() {
  const t = useTokens()
  const [tip, setTip] = useState<Vec2>([1, 1.5])
  const data = useMemo(
    () => toArray(new Generator(keyFromPath(0, 'vectors')).normal([24, 2], 0, 1.4)) as number[][],
    [],
  )
  const { drops, side, boundary, angle } = useMemo(() => {
    const [wx, wy] = tip
    const norm = Math.hypot(wx, wy) || 1
    const [ux, uy] = [wx / norm, wy / norm]
    // The boundary w·x = 0 runs along (−uy, ux); each segment drops a point onto it.
    const drops = { x: [] as number[], y: [] as number[] }
    const side: number[] = []
    for (const [px = 0, py = 0] of data) {
      const d = px * ux + py * uy
      drops.x.push(px, px - d * ux, Number.NaN)
      drops.y.push(py, py - d * uy, Number.NaN)
      side.push(d >= 0 ? 1 : 0)
    }
    return {
      drops,
      side,
      boundary: { x: [-4 * -uy, 4 * -uy], y: [-4 * ux, 4 * ux] },
      angle: (Math.atan2(wy, wx) * 180) / Math.PI,
    }
  }, [tip, data])
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'boundary w·x = 0', ...boundary, colour: t.muted, dash: 'dashed' },
            { x: drops.x, y: drops.y, colour: t.muted, width: 1 },
          ]),
          points(
            SIDES.map((name, k) => ({
              name,
              x: data.filter((_, i) => side[i] === k).map((p) => p[0] ?? 0),
              y: data.filter((_, i) => side[i] === k).map((p) => p[1] ?? 0),
              colour: slot(t, k),
            })),
          ),
          vectorField([{ from: [0, 0], to: tip, magnitude: 1 }], { colour: t.fg, head: 10, width: 2 }),
          points([{ x: [tip[0]], y: [tip[1]], labels: ['w'], symbol: 'none', labelOffset: [6, -10] }]),
        ],
        { figure: fig, aspect: 'equal', x: { label: 'x₁', limits: [-4, 4] }, y: { label: 'x₂', limits: [-4, 4] } },
      ),
    [boundary, drops, data, side, tip, t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Vectors, segments and equal aspect"
      purpose="A weight vector w, its boundary, and each point's perpendicular drop onto it."
      readouts={[
        { label: 'angle of w', value: `${formatNumber(angle)}°` },
        { label: '‖w‖', value: formatNumber(Math.hypot(...tip)) },
      ]}
      caption="Drag the tip of w. With equal aspect the arrow stays perpendicular to the boundary whatever the frame's shape."
    >
      <div className="mx-auto w-full max-w-md">
        <ResponsiveChart
          square
          build={build}
          overlay={
            <DraggablePoints
              points={[tip]}
              onChange={(p) => {
                const q = p[0]
                if (q) setTip([q[0], q[1]])
              }}
              constrain={inBox([-4, 4], [-4, 4])}
              colour={t.fg}
              labels={['w']}
            />
          }
        />
      </div>
    </FigureFrame>
  )
}

/** Vectors that can run off a plot with fixed axes. */
export function ClippedVectorFigure() {
  const t = useTokens()
  const { values: v, set } = useParams({ length: 4, angle: 30 })
  const [base, setBase] = useState<Vec2>([-1, -1])
  const vectors = useMemo(() => {
    const a = (v.angle * Math.PI) / 180
    const tip: Vec2 = [base[0] + v.length * Math.cos(a), base[1] + v.length * Math.sin(a)]
    // A second vector, a quarter turn round: it too leaves the box when long enough.
    const turned: Vec2 = [base[0] - v.length * Math.sin(a), base[1] + v.length * Math.cos(a)]
    return { tip, turned }
  }, [base, v.length, v.angle])
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          points([{ name: 'origin', x: [0], y: [0], colour: t.muted }]),
          vectorField([{ from: base, to: vectors.tip, magnitude: 1 }], { colour: t.tab0, head: 10, width: 2 }),
          vectorField([{ from: base, to: vectors.turned, magnitude: 1 }], { colour: t.tab1, head: 10, width: 2 }),
          points([
            {
              x: [vectors.tip[0], vectors.turned[0]],
              y: [vectors.tip[1], vectors.turned[1]],
              labels: ['v', 'v⊥'],
              symbol: 'none',
              labelOffset: [6, -10],
            },
          ]),
        ],
        { figure: fig, aspect: 'equal', x: { label: 'x₁', limits: [-3, 3] }, y: { label: 'x₂', limits: [-3, 3] } },
      ),
    [base, vectors, t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Vectors that leave the plot"
      purpose="Axes fixed to [−3, 3]; lengthen the vectors or drag their base until the tips leave the box."
      controls={
        <>
          <NumberField label="length" value={v.length} onChange={(length) => set({ length })} min={0.5} max={10} />
          <NumberField
            label="angle (degrees)"
            value={v.angle}
            onChange={(angle) => set({ angle })}
            min={-180}
            max={180}
            step={1}
          />
        </>
      }
      caption="The axes hold [−3, 3] whatever the vectors do: a vector that runs past the box is cut at the plot's edge (omai-render draws no chevron where it leaves). Drag the base."
    >
      <div className="mx-auto w-full max-w-md">
        <ResponsiveChart
          square
          build={build}
          overlay={
            <DraggablePoints
              points={[base]}
              onChange={(p) => {
                const q = p[0]
                if (q) setBase([q[0], q[1]])
              }}
              constrain={inBox([-3, 3], [-3, 3])}
              colour={t.fg}
              labels={['base']}
            />
          }
        />
      </div>
    </FigureFrame>
  )
}
