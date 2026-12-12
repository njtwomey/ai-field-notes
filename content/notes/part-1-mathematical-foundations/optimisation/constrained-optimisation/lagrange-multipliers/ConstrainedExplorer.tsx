import { useCallback, useMemo, useState, type ReactNode } from 'react'
import { fminbound } from 'omai-engine/optim'
import { linspace, toFlat } from 'omai-engine/tensor'
import { cartesian, contours, type Layer, lines, type PointSet, points, vectorField } from 'omai-render/charts'
import { extentOf, type Figure, niceRange, padRange, type Range, unionRange } from 'omai-render/figure'
import {
  DraggableLine,
  DraggablePoints,
  FigureFrame,
  NumberField,
  type ReadoutItem,
  ResponsiveChart,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { quantileLevels, sampleGrid } from './contours'

export type Vec2 = [number, number]

/**
 * One objective f(x, y) and one constraint curve g(x, y) = 0 in the plane. The curve is given by a parametrisation
 * t ↦ (x, y) so that a point can be dragged along it and f can be plotted against t.
 */
export type ConstrainedProblem = {
  f: (x: number, y: number) => number
  gradF: (x: number, y: number) => Vec2
  gradG: (x: number, y: number) => Vec2
  curve: (t: number) => Vec2
  tRange: [number, number]
  /** The curve returns to its start at the end of tRange (a circle), so stationary points may sit at the seam. */
  closed?: boolean
  xRange: [number, number]
  yRange: [number, number]
  /** Contour levels of f; defaults to quantiles of f over the plotted window. */
  levels?: number[]
  /** Which stationary point is the optimum to emphasise. */
  goal: 'min' | 'max'
}

export type Stationary = { t: number; point: Vec2; value: number; kind: 'min' | 'max' }

/** The state of the dragged point, for readouts that a particular example adds. */
export type PointState = {
  t: number
  point: Vec2
  value: number
  lambda: number
  gradF: Vec2
  gradG: Vec2
  stationary: Stationary[]
}

const SAMPLES = 2001
/** The width of one chart column in pixels, to turn the original plot heights into aspect ratios. */
const COLUMN = 360
const dot = (a: Vec2, b: Vec2) => a[0] * b[0] + a[1] * b[1]
const norm = (a: Vec2) => Math.hypot(a[0], a[1])
/** Round to the field's step, as the slider would. */
const snapTo = (v: number, step: number | undefined) =>
  step === undefined ? v : Number((Math.round(v / step) * step).toFixed(6))

/**
 * An axis range that fits the data and never shrinks while the figure is open: the union of
 * every range shown so far, kept in state (React's derived-state pattern).
 */
export function useHeldRange(values: readonly number[]): Range {
  const fit = niceRange(padRange(extentOf(values) ?? [0, 1], 0.04))
  const [held, setHeld] = useState<Range>(fit)
  const next = unionRange([held, fit]) ?? fit
  if (next[0] !== held[0] || next[1] !== held[1]) setHeld(next)
  return next
}

/** Everything that depends on the problem only: samples of the curve, f along it, stationary points and contours. */
function analyse(problem: ConstrainedProblem) {
  const { f, curve, tRange, closed, xRange, yRange } = problem
  const ts = toFlat(linspace(tRange[0], tRange[1], SAMPLES))
  const points = ts.map(curve)
  const values = points.map(([x, y]) => f(x, y))
  const stationary: Stationary[] = []
  const finite = values.filter(Number.isFinite)
  const spread = Math.max(...finite) - Math.min(...finite)
  // A flat profile (every point stationary, e.g. A = cI in the Rayleigh quotient) has no isolated stationary points.
  if (spread > 1e-9 * (1 + Math.abs(Math.max(...finite)))) {
    const n = closed ? SAMPLES - 1 : SAMPLES
    const at = (i: number) => values[closed ? (i + n) % n : i]
    const h = ts[1] - ts[0]
    // omai-engine's bounded Brent search between the neighbouring samples places the stationary point between them.
    const refine = (i: number, kind: 'min' | 'max'): Stationary => {
      const sign = kind === 'min' ? 1 : -1
      const raw = fminbound((s) => sign * f(...curve(s)), { bounds: [ts[i] - h, ts[i] + h], tol: 1e-9 * h }).x
      const period = tRange[1] - tRange[0]
      const t = closed ? tRange[0] + ((((raw - tRange[0]) % period) + period) % period) : raw
      const point = curve(t)
      return { t, point, value: f(...point), kind }
    }
    for (let i = closed ? 0 : 1; i < (closed ? n : n - 1); i++) {
      const left = at(i) - at(i - 1)
      const right = at(i + 1) - at(i)
      if (left < 0 && right >= 0) stationary.push(refine(i, 'min'))
      else if (left > 0 && right <= 0) stationary.push(refine(i, 'max'))
    }
  }
  // The optimum, and every other stationary point with the same value (symmetric problems have several).
  const target =
    problem.goal === 'min' ? Math.min(...stationary.map((s) => s.value)) : Math.max(...stationary.map((s) => s.value))
  const tolerance = 1e-4 * (1 + spread)
  const optima = stationary.filter((s) => Math.abs(s.value - target) <= tolerance)
  const best = optima[0] ?? null
  const grid = sampleGrid(f, xRange, yRange)
  const levels = problem.levels ?? quantileLevels(grid)
  const step = Math.max(1, Math.floor(SAMPLES / 500))
  const drawn = points.filter((_, i) => i % step === 0 || i === SAMPLES - 1)
  return {
    ts,
    points,
    values,
    stationary,
    best,
    optima,
    others: stationary.filter((s) => !optima.includes(s)),
    grid,
    levels,
    curveX: drawn.map((p) => p[0]),
    curveY: drawn.map((p) => p[1]),
  }
}

/** The sample of the curve nearest to a point, for dragging along the curve. */
function nearestT(ts: number[], points: Vec2[], [x, y]: readonly [number, number]): number {
  let best = 0
  let bestD = Infinity
  points.forEach(([px, py], i) => {
    const d = (px - x) ** 2 + (py - y) ** 2
    if (d < bestD) {
      bestD = d
      best = i
    }
  })
  return ts[best]
}

export type ConstrainedExplorerProps = {
  problem: ConstrainedProblem
  title: string
  caption: ReactNode
  /** The opening t, for the explorer's own state (unused when `t` is given). */
  initialT?: number
  /** The step of the t field and of dragging. */
  tStep?: number
  xLabel: string
  yLabel: string
  tLabel: string
  /** The parameter's symbol in readouts, e.g. θ. */
  tSymbol: string
  fLabel: string
  formatT?: (t: number) => string
  /**
   * The position t when the caller holds it (beside the parameters that reshape the problem), with `onT` to set it.
   * Omitted, the explorer keeps t itself.
   */
  t?: number
  onT?: (t: number) => void
  /** The caller's own controls, drawn after the t field. */
  controls?: ReactNode
  /** Extra readouts computed from the dragged point. */
  readout?: (s: PointState) => readonly ReadoutItem[]
  /** Fixed reference points on the main chart, e.g. an unconstrained optimum. */
  markers?: { name: string; points: Vec2[] }
  /** An extra chart under the profile, e.g. the optimal value against the constraint level. */
  extra?: ReactNode
  profileHeight?: number
}

/**
 * The standard picture of a problem with one constraint in the plane: contours of f, the constraint curve, a point
 * dragged along it with the direction of ∇f against the normal line of the constraint (the direction of ∇g), and a
 * profile of f along the curve. At a stationary point the arrow lies on the normal line and the profile is flat.
 */
export function ConstrainedExplorer({
  problem,
  title,
  caption,
  initialT,
  tStep,
  xLabel,
  yLabel,
  tLabel,
  tSymbol,
  fLabel,
  formatT = (v) => formatNumber(v),
  readout,
  markers,
  extra,
  profileHeight = 320,
  t: sharedT,
  onT,
  controls,
}: ConstrainedExplorerProps) {
  const tokens = useTokens()
  const [ownT, setOwnT] = useState(initialT ?? problem.tRange[0])
  const t = sharedT ?? ownT
  const setT = onT ?? setOwnT
  const a = useMemo(() => analyse(problem), [problem])
  const { f, gradF, gradG, curve, xRange, yRange, tRange } = problem
  const [px, py] = curve(t)
  const value = f(px, py)
  const gf = gradF(px, py)
  const gg = gradG(px, py)
  const ggNorm = norm(gg)
  const regular = ggNorm > 1e-9
  // Least-squares multiplier: the λ that makes λ∇g closest to ∇f. It is exact at a stationary point.
  const lambda = regular ? dot(gf, gg) / ggNorm ** 2 : NaN
  const residual: Vec2 = [gf[0] - lambda * gg[0], gf[1] - lambda * gg[1]]
  const cosAngle = regular && norm(gf) > 1e-12 ? dot(gf, gg) / (norm(gf) * ggNorm) : NaN
  const angle = (Math.acos(Math.max(-1, Math.min(1, cosAngle))) * 180) / Math.PI
  const h = (tRange[1] - tRange[0]) * 1e-5
  const slope = (f(...curve(t + h)) - f(...curve(t - h))) / (2 * h)

  // The contours of f depend on the problem only, so a drag does not redraw them.
  const background = useMemo(
    () => contours(a.grid.z, { x: a.grid.xs, y: a.grid.ys, levels: a.levels, colour: tokens.muted, labels: false }),
    [a, tokens],
  )

  // Both guides have the same length, a fixed fraction of the window, so only their directions carry information.
  const length = 0.13 * (xRange[1] - xRange[0])
  const gfx = gf[0]
  const gfy = gf[1]
  const ggx = gg[0]
  const ggy = gg[1]
  const buildMain = useCallback(
    (fig: Figure) => {
      const optimumName = problem.goal === 'min' ? 'minimum' : 'maximum'
      const layers: Layer[] = [
        background,
        lines([{ name: 'constraint', x: a.curveX, y: a.curveY, colour: tokens.tab0 }]),
        contours(a.grid.z, {
          x: a.grid.xs,
          y: a.grid.ys,
          levels: [value],
          colour: tokens.tab1,
          dash: 'dashed',
          width: 2,
          labels: false,
          name: 'level set',
        }),
      ]
      const n = Math.hypot(ggx, ggy)
      if (n > 1e-9) {
        // The normal line of the constraint through the point: thin and muted.
        const [ux, uy] = [(1.2 * length * ggx) / n, (1.2 * length * ggy) / n]
        layers.push(lines([{ x: [px - ux, px + ux], y: [py - uy, py + uy], colour: tokens.muted, width: 1 }]))
      }
      const sets: PointSet[] = []
      if (markers) {
        sets.push({
          name: markers.name,
          x: markers.points.map((p) => p[0]),
          y: markers.points.map((p) => p[1]),
          colour: tokens.muted,
        })
      }
      if (a.others.length) {
        sets.push({
          name: 'stationary',
          x: a.others.map((s) => s.point[0]),
          y: a.others.map((s) => s.point[1]),
          colour: tokens.tab2,
        })
      }
      if (a.best) {
        sets.push({
          name: optimumName,
          x: a.optima.map((s) => s.point[0]),
          y: a.optima.map((s) => s.point[1]),
          colour: tokens.fg,
        })
      }
      if (sets.length) layers.push(points(sets))
      const m = Math.hypot(gfx, gfy)
      if (m > 1e-12) {
        layers.push(
          vectorField([{ from: [px, py], to: [px + (length * gfx) / m, py + (length * gfy) / m], magnitude: 1 }], {
            colour: tokens.fg,
            head: 10,
            width: 2,
          }),
        )
      }
      return cartesian(layers, {
        figure: fig,
        aspect: 'equal',
        x: { label: xLabel, limits: xRange },
        y: { label: yLabel, limits: yRange },
      })
    },
    [
      a,
      background,
      value,
      markers,
      problem.goal,
      tokens,
      px,
      py,
      gfx,
      gfy,
      ggx,
      ggy,
      length,
      xLabel,
      yLabel,
      xRange,
      yRange,
    ],
  )

  const fRange = useHeldRange(a.values)
  const buildProfile = useCallback(
    (fig: Figure) => {
      const sets: PointSet[] = []
      if (a.others.length) {
        sets.push({
          name: 'stationary',
          x: a.others.map((s) => s.t),
          y: a.others.map((s) => s.value),
          colour: tokens.tab2,
        })
      }
      if (a.best) {
        sets.push({
          name: problem.goal === 'min' ? 'minimum' : 'maximum',
          x: a.optima.map((s) => s.t),
          y: a.optima.map((s) => s.value),
          colour: tokens.fg,
        })
      }
      sets.push({ name: 'point', x: [t], y: [value], colour: tokens.tab1 })
      return cartesian([lines([{ name: fLabel, x: a.ts, y: a.values, colour: tokens.tab0 }]), points(sets)], {
        figure: fig,
        x: { label: tLabel, limits: tRange },
        y: { label: fLabel, limits: fRange },
      })
    },
    [a, t, value, fLabel, tLabel, tRange, fRange, problem.goal, tokens],
  )

  const readouts: ReadoutItem[] = [
    { label: '(x, y)', value: `(${formatNumber(px)}, ${formatNumber(py)})` },
    { label: fLabel, value: formatNumber(value) },
    { label: `slope of ${fLabel} in ${tSymbol}`, value: formatNumber(slope) },
    ...(regular
      ? [
          { label: 'angle between ∇f and ∇g', value: `${formatNumber(angle)}°` },
          { label: 'λ = ∇f·∇g / ‖∇g‖²', value: formatNumber(lambda) },
          { label: '‖∇f − λ∇g‖', value: formatNumber(norm(residual)) },
        ]
      : [{ label: '∇g', value: '0: no normal, no multiplier' }]),
    ...(a.best
      ? [
          {
            label: problem.goal === 'min' ? 'minimum' : 'maximum',
            value: `${formatNumber(a.best.value)} at ${tSymbol} = ${formatT(a.best.t)}`,
          },
        ]
      : []),
    ...(readout?.({ t, point: [px, py], value, lambda, gradF: gf, gradG: gg, stationary: a.stationary }) ?? []),
  ]

  const mainAspect = Math.min(1.4, Math.max(0.9, (xRange[1] - xRange[0]) / (yRange[1] - yRange[0])))
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title={title}
      caption={caption}
      controls={
        <>
          <NumberField
            label={tLabel}
            value={t}
            onChange={setT}
            min={tRange[0]}
            max={tRange[1]}
            step={tStep}
            format={formatT}
          />
          {controls}
        </>
      }
      readouts={readouts}
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart
          aspect={mainAspect}
          build={buildMain}
          overlay={
            <DraggablePoints
              points={[[px, py]]}
              onChange={(pts) => {
                const p = pts[0]
                if (p) setT(snapTo(nearestT(a.ts, a.points, p), tStep))
              }}
              colour={tokens.fg}
              labels={['point on the constraint']}
            />
          }
        />
        <div className="flex flex-col gap-4">
          <ResponsiveChart
            aspect={COLUMN / profileHeight}
            build={buildProfile}
            overlay={
              <DraggableLine
                axis="x"
                value={t}
                onChange={setT}
                min={tRange[0]}
                max={tRange[1]}
                step={tStep}
                label={tSymbol}
              />
            }
          />
          {extra}
        </div>
      </div>
    </FigureFrame>
  )
}

/** A constraint level held by the caller: its value, its range and step (as its field), and its setter. */
export type LevelParam = { value: number; min: number; max: number; step?: number; set: (v: number) => void }

export type SensitivityPanelProps = {
  /** The constraint level c, shared with the field that sets it. */
  param: LevelParam
  /** Optimal value f*(c). Must be stable (module level), because the curve is computed once. */
  optimum: (c: number) => number
  /** The multiplier λ(c), which is the slope d(f*)/dc. */
  multiplier: (c: number) => number
  xLabel: string
  /** Short name of the level, for the handle's label. */
  symbol: string
  yLabel: string
  height?: number
}

/**
 * The optimal value against the constraint level, with the tangent line of slope λ at the current level. The tangent
 * touching the curve is the statement d(f*)/dc = λ. The level is draggable along the axis.
 */
export function SensitivityPanel({
  param,
  optimum,
  multiplier,
  xLabel,
  symbol,
  yLabel,
  height = 220,
}: SensitivityPanelProps) {
  const tokens = useTokens()
  const curve = useMemo(() => {
    const x = toFlat(linspace(param.min, param.max, 201))
    return { x, y: x.map(optimum) }
  }, [param.min, param.max, optimum])
  const c = param.value
  const yRange = useHeldRange(curve.y)
  const build = useCallback(
    (fig: Figure) => {
      const f0 = optimum(c)
      const slope = multiplier(c)
      const half = 0.18 * (param.max - param.min)
      return cartesian(
        [
          lines([
            { name: yLabel, x: curve.x, y: curve.y, colour: tokens.tab0 },
            {
              name: 'slope λ',
              x: [c - half, c + half],
              y: [f0 - slope * half, f0 + slope * half],
              colour: tokens.tab1,
              dash: 'dashed',
            },
          ]),
          points([{ name: 'level', x: [c], y: [f0], colour: tokens.tab1 }]),
        ],
        { figure: fig, x: { label: xLabel, limits: [param.min, param.max] }, y: { label: yLabel, limits: yRange } },
      )
    },
    [curve, c, optimum, multiplier, param.min, param.max, xLabel, yLabel, yRange, tokens],
  )
  return (
    <ResponsiveChart
      aspect={COLUMN / height}
      build={build}
      overlay={
        <DraggableLine
          axis="x"
          value={c}
          onChange={param.set}
          min={param.min}
          max={param.max}
          step={param.step}
          label={symbol}
        />
      }
    />
  )
}
