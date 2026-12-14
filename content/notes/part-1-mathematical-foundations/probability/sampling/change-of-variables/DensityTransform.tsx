import { useCallback, useEffect, useMemo, useState } from 'react'
import { Button } from '@/components/ui/button'
import { cartesian, histogram, lines, points, polygons } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  Backdrop,
  DraggablePoints,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  Toggle,
  useOverlay,
  useParams,
  useTokens,
  Choice,
  Select,
} from 'omai-render/react'
import { formatNumber, type Tokens } from 'omai-render/theme'
import { trapezoid } from 'omai-engine/numerics/quadrature'
import { brentq } from 'omai-engine/numerics/roots'
import { Generator, keyFromPath } from 'omai-engine/random'
import { expit, ndtr, normalPdf } from 'omai-engine/numerics/special'
import { item, linspace, toFlat } from 'omai-engine/tensor'

type Vec2 = [number, number]
type Seg = { from: Vec2; to: Vec2 }
/** A filled polygon's tone: ink, muted, or a palette slot. */
type Tone = 'ink' | 'muted' | number
type Shape = { points: Vec2[]; tone: Tone; opacity: number }
/** A closed polygon as a filled shape: ink unless a palette slot is given. */
const fill = (pts: Vec2[], tone: Tone, opacity: number): Shape => ({ points: pts, tone, opacity })
const rect = (x: Vec2, y: Vec2): Shape =>
  fill(
    [
      [x[0], y[0]],
      [x[1], y[0]],
      [x[1], y[1]],
      [x[0], y[1]],
    ],
    'muted',
    0.12,
  )
/** Swap (y, p) pairs to (p, y) for the right panel, whose x is the density and y the shared position. */
const swap = (pts: Vec2[]): Vec2[] => pts.map(([u, v]) => [v, u])
const xsOf = (pts: Vec2[]) => pts.map((p) => p[0])
const ysOf = (pts: Vec2[]) => pts.map((p) => p[1])
/** Segments as one curve broken by NaN, so many segments draw as a single line series. */
const broken = (segs: readonly Seg[]) => ({
  x: segs.flatMap((s) => [s.from[0], s.to[0], NaN]),
  y: segs.flatMap((s) => [s.from[1], s.to[1], NaN]),
})
const toneColour = (t: Tokens, tone: Tone): string =>
  tone === 'ink' ? t.fg : tone === 'muted' ? t.muted : ([t.tab0, t.tab1, t.tab2, t.tab3][tone] ?? t.fg)
const shapesLayer = (t: Tokens, shapes: readonly Shape[]) =>
  polygons(shapes.map((s) => ({ points: s.points, colour: toneColour(t, s.tone), opacity: s.opacity, edges: false })))

type MapId = 'custom' | 'affine' | 'exp' | 'logistic' | 'ramp'

/** A strictly increasing map with its derivative, and the y-range to plot it on. */
type Transform = { g: (x: number) => number; dg: (x: number) => number; yRange: Vec2 }

const X_RANGE: Vec2 = [-4, 4]
/** Width of the highlighted band on the x-axis, and on the y-axis as a share of its range. */
const BAND_X = 0.4
const BAND_Y = 0.05
const BINS = 40
const PATHS = 24
/** Knots of the custom map: the middle segment is steep (stretch), the outer ones shallow (squash). */
const KNOTS: Vec2[] = [
  [-4, -3.8],
  [-2.4, -2.9],
  [-0.8, -2.2],
  [0.8, 1.6],
  [2.4, 2.5],
  [4, 3.8],
]
const KNOT_GAP_X = 0.4
const KNOT_GAP_Y = 0.1

const LABELS: Record<MapId, string> = {
  custom: 'custom',
  affine: '$y = ax$',
  exp: '$y = e^x$',
  logistic: '$y = \\sigma(2x)$',
  ramp: '$y = x + c \\tanh 3x$',
}

function transform(id: MapId, a: number, c: number, knots: Vec2[]): Transform {
  switch (id) {
    case 'affine':
      return { g: (x) => a * x, dg: () => a, yRange: [-6, 6] }
    case 'exp':
      return { g: Math.exp, dg: Math.exp, yRange: [0, 8] }
    case 'logistic':
      return {
        g: (x) => item(expit(2 * x)),
        dg: (x) => 2 * item(expit(2 * x)) * (1 - item(expit(2 * x))),
        yRange: [0, 1],
      }
    case 'ramp':
      return {
        g: (x) => x + c * Math.tanh(3 * x),
        dg: (x) => 1 + (3 * c) / Math.cosh(3 * x) ** 2,
        yRange: [-7, 7],
      }
    case 'custom':
      return { ...monotoneCubic(knots), yRange: [-4, 4] }
  }
}

/**
 * Monotone cubic interpolation through increasing knots (Fritsch and Carlson): Hermite cubics with tangents limited so
 * that no segment overshoots. Beyond the end knots the map continues linearly with the end tangents.
 */
function monotoneCubic(knots: Vec2[]): Pick<Transform, 'g' | 'dg'> {
  const n = knots.length
  const xs = knots.map((k) => k[0])
  const ys = knots.map((k) => k[1])
  const h = xs.slice(1).map((x, i) => x - xs[i])
  const d = h.map((w, i) => (ys[i + 1] - ys[i]) / w)
  const m = xs.map((_, i) => (i === 0 ? d[0] : i === n - 1 ? d[n - 2] : (d[i - 1] + d[i]) / 2))
  d.forEach((di, i) => {
    const alpha = m[i] / di
    const beta = m[i + 1] / di
    const r = Math.hypot(alpha, beta)
    if (r > 3) {
      m[i] = (3 * alpha * di) / r
      m[i + 1] = (3 * beta * di) / r
    }
  })
  const segment = (x: number) => {
    let i = 0
    while (i < n - 2 && x > xs[i + 1]) i++
    return i
  }
  const g = (x: number) => {
    if (x <= xs[0]) return ys[0] + m[0] * (x - xs[0])
    if (x >= xs[n - 1]) return ys[n - 1] + m[n - 1] * (x - xs[n - 1])
    const i = segment(x)
    const t = (x - xs[i]) / h[i]
    const t2 = t * t
    const t3 = t2 * t
    return (
      (2 * t3 - 3 * t2 + 1) * ys[i] +
      (t3 - 2 * t2 + t) * h[i] * m[i] +
      (-2 * t3 + 3 * t2) * ys[i + 1] +
      (t3 - t2) * h[i] * m[i + 1]
    )
  }
  const dg = (x: number) => {
    if (x <= xs[0]) return m[0]
    if (x >= xs[n - 1]) return m[n - 1]
    const i = segment(x)
    const t = (x - xs[i]) / h[i]
    const t2 = t * t
    const slope =
      ((6 * t2 - 6 * t) * ys[i] + (-6 * t2 + 6 * t) * ys[i + 1]) / h[i] +
      (3 * t2 - 4 * t + 1) * m[i] +
      (3 * t2 - 2 * t) * m[i + 1]
    return Math.max(slope, 1e-9)
  }
  return { g, dg }
}

/** g⁻¹(y) by Brent's method, since every map here is increasing. Clamps to the bracket when y is outside the image. */
function inverse(g: (x: number) => number, y: number, lo = -40, hi = 40): number {
  if (g(lo) >= y) return lo
  if (g(hi) <= y) return hi
  return brentq((x) => g(x) - y, lo, hi, { xtol: 1e-14, rtol: 1e-15 }).root
}

/** Round up to 1, 1.5, 2, 2.5, 3, 4, 5, 6 or 8 times a power of ten. */
function niceCeil(v: number) {
  const p = 10 ** Math.floor(Math.log10(v))
  return ([1, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10].find((s) => s * p >= v) ?? 10) * p
}

/**
 * An axis maximum that follows `peak` with hysteresis: it grows as soon as the peak would be clipped and shrinks only
 * when the peak falls below 40% of it, so the axis holds still through most slider drags.
 */
function useStickyMax(peak: number) {
  const [max, setMax] = useState(() => niceCeil(peak * 1.15))
  const stale = peak > max || peak < 0.4 * max
  const next = stale ? niceCeil(peak * 1.15) : max
  if (next !== max) setMax(next)
  return next
}

/** Where the band is anchored: a centre on the x-axis, or a centre on the y-axis carried back through g⁻¹. */
type Probe = { from: 'x' | 'y'; at: number }

const DEFAULT_PROBE: Probe = { from: 'x', at: 0.2 }
const SAMPLE_SIZES = ['200', '1000', '5000', '20000'] as const
type SampleSize = (typeof SAMPLE_SIZES)[number]

/** What a panel reports of the pointer: a move, a press, or leaving the panel, at a point in its data coordinates. */
type PointerKind = 'move' | 'press' | 'leave'

/** Hears the pointer over a panel (an interaction tool on the omai overlay) and reports it in data coordinates. */
function PanelPointer({ onPointer }: { onPointer: (kind: PointerKind, point: Vec2) => void }) {
  const { dataOf } = useOverlay()
  return (
    <Backdrop
      onPointerMove={(e) => onPointer('move', [...dataOf(e)])}
      onPointerDown={(e) => onPointer('press', [...dataOf(e)])}
      onPointerLeave={(e) => onPointer('leave', [...dataOf(e)])}
    />
  )
}

/**
 * Three aligned panels: y = g(x) in the middle, the Gaussian source density of x below it, and the density of
 * Y = g(X) rotated on its right. A band of x values, its image under g and the equal mass in both are highlighted
 * from the pointer; the Jacobian switch shows what the density of Y becomes without the stretch factor.
 */
export function DensityTransform() {
  const tk = useTokens()
  const { values: state, set } = useParams({
    id: 'custom' as MapId,
    mu: 0,
    sigma: 1,
    size: '5000' as SampleSize,
    seed: 1,
    jacobian: true as boolean,
    paths: false as boolean,
    slope: 1.5,
    ramp: 2,
  })
  const [knots, setKnots] = useState<Vec2[]>(KNOTS)
  const [hover, setHover] = useState<Probe | null>(null)
  const [pinned, setPinned] = useState<Probe | null>(null)

  const map = useMemo(
    () => transform(state.id, state.slope, state.ramp, knots),
    [state.id, state.slope, state.ramp, knots],
  )
  const { g, dg, yRange } = map
  const [x0, x1] = X_RANGE
  const [y0, y1] = yRange
  const m = state.mu
  const s = state.sigma
  const pX = useCallback((x: number) => item(normalPdf((x - m) / s)) / s, [m, s])

  // Standard normal draws depend only on the seed and size; the source samples are m + s z, so they move smoothly.
  const z = useMemo(() => {
    const r = new Generator(keyFromPath(0, state.seed))
    return Array.from({ length: Number(state.size) }, () => item(r.normal([])))
  }, [state.seed, state.size])
  const xs = useMemo(() => z.map((v) => m + s * v), [z, m, s])
  const ys = useMemo(() => xs.map(g), [xs, g])
  // Each sample weighs 1/(n · bin width), so the bars are a density over all n draws (mass outside the range is missing).
  const weightOf = useCallback(
    ([lo, hi]: Vec2) => new Array<number>(xs.length).fill(BINS / (xs.length * (hi - lo))),
    [xs.length],
  )

  // Density curves on a fixed grid. The target curve is parametrised by x: an even grid in x resolves regions that g
  // squashes, and the preimage of an even grid in y resolves regions that g stretches.
  const curves = useMemo(() => {
    const grid = toFlat(linspace(x0, x1, 241))
    const source: Vec2[] = grid.map((x) => [x, pX(x)])
    const params = [
      ...toFlat(linspace(m - 6 * s, m + 6 * s, 300)),
      ...toFlat(linspace(y0, y1, 300)).map((y) => inverse(g, y)),
    ]
      .filter((x) => {
        const y = g(x)
        return y >= y0 && y <= y1
      })
      .sort((a, b) => a - b)
    const target: Vec2[] = params.map((x) => [g(x), pX(x) / dg(x)])
    const naive: Vec2[] = params.map((x) => [g(x), pX(x)])
    // ∫ p_X(g⁻¹(y)) dy = ∫ p_X(x) g′(x) dx = E[g′(X)] after substituting y = g(x).
    const wide = toFlat(linspace(m - 8 * s, m + 8 * s, 801))
    const naiveMass = item(
      trapezoid(
        wide.map((x) => pX(x) * dg(x)),
        { x: wide },
      ),
    )
    const peak = (pts: Vec2[]) => pts.reduce((a, p) => Math.max(a, p[1]), 0)
    return {
      source,
      target,
      naive,
      naiveMass,
      sourcePeak: peak(source),
      targetPeak: Math.max(peak(target), peak(naive)),
    }
  }, [g, dg, pX, m, s, x0, x1, y0, y1])

  const bottomMax = useStickyMax(curves.sourcePeak)
  const rightMax = useStickyMax(Math.min(curves.targetPeak, 8))

  const curve = useMemo(() => {
    const pts = toFlat(linspace(x0, x1, 241)).map((x): Vec2 => [x, g(x)])
    return { x: xsOf(pts), y: ysOf(pts) }
  }, [g, x0, x1])
  const rightCurves = useMemo(() => {
    const target = swap(curves.target)
    const naive = swap(curves.naive)
    // The gap between the curve without the Jacobian and the true density, which the histogram follows.
    const gap = swap([
      ...curves.naive,
      ...curves.target.map(([y, p]): Vec2 => [y, Math.min(p, 2 * rightMax)]).reverse(),
    ])
    return { target, naive, gap }
  }, [curves, rightMax])
  // A few sample paths: up from the x-axis to g, then across to the right panel.
  const paths = useMemo(() => {
    if (!state.paths) return undefined
    const shown = xs.slice(0, PATHS).filter((x) => x > x0 && x < x1 && g(x) > y0 && g(x) < y1)
    const lift = (max: number) => 0.04 * max
    return {
      bottom: shown.map((x): Seg => ({ from: [x, lift(bottomMax)], to: [x, bottomMax] })),
      bottomDots: { x: shown, y: shown.map(() => lift(bottomMax)) },
      main: shown.flatMap((x): Seg[] => [
        { from: [x, y0], to: [x, g(x)] },
        { from: [x, g(x)], to: [x1, g(x)] },
      ]),
      mainDots: { x: shown, y: shown.map(g) },
      rightDots: { x: shown.map(() => lift(rightMax)), y: shown.map(g) },
    }
  }, [state.paths, xs, g, x0, x1, y0, y1, bottomMax, rightMax])

  // The band: pinned if the reader pinned one, else under the pointer, else a default.
  const probe = pinned ?? hover ?? DEFAULT_PROBE
  const band = useMemo(() => {
    if (probe.from === 'x') {
      const c = Math.min(Math.max(probe.at, x0 + BAND_X / 2), x1 - BAND_X / 2)
      return { a: c - BAND_X / 2, b: c + BAND_X / 2 }
    }
    const h = (BAND_Y * (y1 - y0)) / 2
    const c = Math.min(Math.max(probe.at, y0 + h), y1 - h)
    return { a: inverse(g, c - h), b: inverse(g, c + h) }
  }, [probe, g, x0, x1, y0, y1])

  const { a, b } = band
  const ya = g(a)
  const yb = g(b)
  const massX = item(ndtr((b - m) / s)) - item(ndtr((a - m) / s))
  // The curve's mass over the image band, integrated in y, so the Jacobian's effect shows as a number.
  const massY = useMemo(() => {
    const grid = toFlat(linspace(ya, yb, 41))
    const values = grid.map((y) => {
      const x = inverse(g, y)
      return state.jacobian ? pX(x) / dg(x) : pX(x)
    })
    return item(trapezoid(values, { x: grid }))
  }, [ya, yb, g, dg, pX, state.jacobian])

  const overlay = useMemo(() => {
    const ts = toFlat(linspace(a, b, 24))
    const arc = ts.map((t): Vec2 => [t, g(t)])
    const end = arc[arc.length - 1]
    const pY = (t: number) => (state.jacobian ? pX(t) / dg(t) : pX(t))
    return {
      bottom: [rect([a, b], [0, bottomMax]), fill([[a, 0], ...ts.map((t): Vec2 => [t, pX(t)]), [b, 0]], 0, 0.7)],
      bottomGuides: [
        { from: [a, 0], to: [a, bottomMax] },
        { from: [b, 0], to: [b, bottomMax] },
      ] satisfies Seg[],
      main: [fill([[a, y0], ...arc, [b, y0]], 'ink', 0.08), fill([...arc, [x1, yb], [x1, ya]], 'ink', 0.08)],
      mainGuides: [
        { from: [a, y0], to: arc[0] },
        { from: [b, y0], to: end },
        { from: arc[0], to: [x1, ya] },
        { from: end, to: [x1, yb] },
      ] satisfies Seg[],
      arc: { x: xsOf(arc), y: ysOf(arc) },
      right: [
        rect([0, rightMax], [ya, yb]),
        fill(swap([[ya, 0], ...ts.map((t): Vec2 => [g(t), pY(t)]), [yb, 0]]), state.jacobian ? 1 : 2, 0.7),
      ],
      rightGuides: [
        { from: [0, ya], to: [rightMax, ya] },
        { from: [0, yb], to: [rightMax, yb] },
      ] satisfies Seg[],
    }
  }, [a, b, ya, yb, g, dg, pX, state.jacobian, bottomMax, rightMax, x1, y0])

  // Hover in the main panel follows the nearer of two points on the curve: straight above or below the pointer, or
  // level with it. Distances are in shares of each axis, so a steep or a flat curve is equally easy to follow.
  const locate = useCallback(
    (panel: 'main' | 'bottom' | 'right', [u, v]: [number, number]): Probe => {
      if (panel === 'bottom') return { from: 'x', at: u }
      if (panel === 'right') return { from: 'y', at: v }
      const level = inverse(g, v)
      const above = Math.abs(g(u) - v) / (y1 - y0)
      const beside = Math.abs(level - u) / (x1 - x0)
      return above <= beside ? { from: 'x', at: u } : { from: 'x', at: level }
    },
    [g, x0, x1, y0, y1],
  )
  const pointer = useCallback(
    (panel: 'main' | 'bottom' | 'right') => (kind: PointerKind, point: Vec2) => {
      if (kind === 'leave') return setHover(null)
      const next = locate(panel, point)
      if (kind === 'move') return setHover(next)
      setPinned((p) => (p ? null : next))
      setHover(next)
    },
    [locate],
  )
  const onMain = useMemo(() => pointer('main'), [pointer])
  const onBottom = useMemo(() => pointer('bottom'), [pointer])
  const onRight = useMemo(() => pointer('right'), [pointer])
  useEffect(() => {
    if (!pinned) return
    const onKey = (e: KeyboardEvent) => e.key === 'Escape' && setPinned(null)
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [pinned])

  const dragKnot = useCallback(
    (i: number, [x, y]: Vec2) =>
      setKnots((prev) => {
        const last = prev.length - 1
        const nx =
          i === 0 || i === last
            ? prev[i][0]
            : Math.min(Math.max(x, prev[i - 1][0] + KNOT_GAP_X), prev[i + 1][0] - KNOT_GAP_X)
        const lo = i === 0 ? y0 : prev[i - 1][1] + KNOT_GAP_Y
        const hi = i === last ? y1 : prev[i + 1][1] - KNOT_GAP_Y
        const next = [...prev]
        next[i] = [nx, Math.min(Math.max(y, lo), hi)]
        return next
      }),
    [y0, y1],
  )

  const buildMain = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([{ name: '$g$', ...curve, colour: tk.fg }]),
          ...(paths
            ? [
                lines([{ ...broken(paths.main), colour: tk.muted, width: 1 }]),
                points([{ name: 'sample', ...paths.mainDots, colour: tk.fg, size: 5 }]),
              ]
            : []),
          shapesLayer(tk, overlay.main),
          lines([
            { ...broken(overlay.mainGuides), colour: tk.muted, width: 1, dash: 'dashed' },
            { name: 'band', ...overlay.arc, colour: tk.fg, width: 4 },
          ]),
        ],
        { figure: fig, x: { label: '$x$', limits: X_RANGE }, y: { label: '$y = g(x)$', limits: yRange } },
      ),
    [curve, paths, overlay, yRange, tk],
  )

  const buildRight = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          histogram(ys, {
            bins: BINS,
            range: yRange,
            weights: weightOf(yRange),
            horizontal: true,
            name: 'samples of $Y$',
            colour: tk.tab1,
            opacity: 0.5,
          }),
          ...(state.jacobian
            ? [lines([{ name: '$p_Y(y)$', x: xsOf(rightCurves.target), y: ysOf(rightCurves.target), colour: tk.tab1 }])]
            : [
                shapesLayer(tk, [fill(rightCurves.gap, 2, 0.22)]),
                lines([
                  {
                    name: '$p_X(g^{-1}(y))$, no Jacobian',
                    x: xsOf(rightCurves.naive),
                    y: ysOf(rightCurves.naive),
                    colour: tk.tab2,
                  },
                ]),
              ]),
          ...(paths ? [points([{ name: 'sample', ...paths.rightDots, colour: tk.tab1 }])] : []),
          shapesLayer(tk, overlay.right),
          lines([{ ...broken(overlay.rightGuides), colour: tk.muted, width: 1, dash: 'dashed' }]),
        ],
        { figure: fig, x: { label: '$p_Y(y)$', limits: [0, rightMax] }, y: { limits: yRange } },
      ),
    [ys, yRange, weightOf, state.jacobian, rightCurves, paths, overlay, rightMax, tk],
  )

  const buildBottom = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          histogram(xs, {
            bins: BINS,
            range: X_RANGE,
            weights: weightOf(X_RANGE),
            name: 'samples of $X$',
            colour: tk.tab0,
            opacity: 0.5,
          }),
          lines([{ name: '$p_X(x)$', x: xsOf(curves.source), y: ysOf(curves.source), colour: tk.tab0 }]),
          ...(paths
            ? [
                lines([{ ...broken(paths.bottom), colour: tk.muted, width: 1 }]),
                points([{ name: 'sample', ...paths.bottomDots, colour: tk.tab0 }]),
              ]
            : []),
          shapesLayer(tk, overlay.bottom),
          lines([{ ...broken(overlay.bottomGuides), colour: tk.muted, width: 1, dash: 'dashed' }]),
        ],
        { figure: fig, x: { label: '$x$', limits: X_RANGE }, y: { label: '$p_X(x)$', limits: [0, bottomMax] } },
      ),
    [xs, weightOf, curves, paths, overlay, bottomMax, tk],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Stretching space thins out density"
      caption={
        '$X$ is Gaussian with mean $\\mu$ and standard deviation $\\sigma$ (histogram and curve below); $Y = g(X)$ is on the right, sharing the $y$-axis of $g$. Hover over any panel to follow a band of $x$ values through $g$: its image is wider where $g$ is steep, and the same probability spread over it gives a lower density. Click to pin the band, and click again or press Esc to release it. In the custom map, drag the knots to reshape $g$. Turn off the Jacobian factor to plot $p_X(g^{-1}(y))$ alone: it no longer matches the histogram, and its total area is not 1.'
      }
      controls={
        <>
          <Select
            label="map g"
            value={state.id}
            onChange={(id) => set({ id })}
            options={(Object.keys(LABELS) as MapId[]).map((k) => ({ value: k, label: LABELS[k] }))}
          />
          <NumberField
            label="source mean $\mu$"
            value={m}
            onChange={(mu) => set({ mu })}
            min={-1.5}
            max={1.5}
            step={0.05}
          />
          <NumberField
            label="source standard deviation $\sigma$"
            value={s}
            onChange={(sigma) => set({ sigma })}
            min={0.25}
            max={1.25}
            step={0.05}
          />
          <Choice
            label="samples"
            value={state.size}
            onChange={(size) => set({ size })}
            options={SAMPLE_SIZES.map((v) => ({ value: v, label: Number(v).toLocaleString('en') }))}
            width="auto"
          />
          <NumberField label="seed" value={state.seed} onChange={(seed) => set({ seed })} min={1} max={20} integer />
          <Toggle
            label="Jacobian factor $|dg^{-1}/dy|$"
            value={state.jacobian}
            onChange={(jacobian) => set({ jacobian })}
          />
          <Toggle label="show sample paths" value={state.paths} onChange={(v) => set({ paths: v })} />
          {state.id === 'affine' && (
            <NumberField
              label="slope $a$"
              value={state.slope}
              onChange={(slope) => set({ slope })}
              min={0.25}
              max={2}
              step={0.05}
            />
          )}
          {state.id === 'ramp' && (
            <NumberField
              label="step height $c$"
              value={state.ramp}
              onChange={(ramp) => set({ ramp })}
              min={0}
              max={3}
              step={0.1}
            />
          )}
          {state.id === 'custom' && (
            <Button variant="outline" size="sm" onClick={() => setKnots(KNOTS)}>
              Reset knots
            </Button>
          )}
        </>
      }
      readouts={[
        { label: 'variance $\\sigma^2$', value: formatNumber(s * s) },
        { label: 'stretch $\\Delta y/\\Delta x$', value: formatNumber((yb - ya) / (b - a)) },
        { label: '$P(X$ in $x$-band)', value: formatNumber(massX) },
        {
          label: state.jacobian ? '$\\int p_Y$ over $y$-band' : '$\\int p_X(g^{-1}(y))$ over $y$-band',
          value: formatNumber(massY),
        },
        {
          label: state.jacobian ? '$\\int p_Y \\, dy$' : '$\\int p_X(g^{-1}(y)) \\, dy$',
          value: state.jacobian ? '1.00' : `${curves.naiveMass.toFixed(2)}, not 1`,
        },
        ...(pinned ? [{ label: 'band', value: 'pinned' }] : []),
      ]}
    >
      {/* Three aligned panels in a 3 : 1 grid (widths 3 : 1, heights 3 : 1): equal heights in the top
          row and equal widths in the left column keep the shared axes in line. */}
      <div
        className="grid grid-cols-[3fr_1fr] gap-x-2 gap-y-1"
        aria-label="The map y = g(x), with the source density of x below it and the density of y = g(x) to its right"
      >
        <ResponsiveChart
          className="min-w-0"
          aspect={4 / 3}
          build={buildMain}
          overlay={
            <>
              <PanelPointer onPointer={onMain} />
              {state.id === 'custom' &&
                knots.map((k, i) => (
                  <DraggablePoints
                    key={i}
                    points={[k]}
                    labels={[`knot ${i + 1}`]}
                    colour={tk.tab4}
                    onChange={([p]) => {
                      if (p) dragKnot(i, [p[0], p[1]])
                    }}
                  />
                ))}
            </>
          }
        />
        <ResponsiveChart
          className="min-w-0"
          aspect={4 / 9}
          build={buildRight}
          overlay={<PanelPointer onPointer={onRight} />}
        />
        <ResponsiveChart
          className="min-w-0"
          aspect={4}
          build={buildBottom}
          overlay={<PanelPointer onPointer={onBottom} />}
        />
        <div />
      </div>
    </FigureFrame>
  )
}
