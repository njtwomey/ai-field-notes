import { useEffect, useMemo, useRef, useState, type ReactNode } from 'react'
import { cartesian, type Curve, type Layer, lines, points as pointLayer } from 'omai-render/charts'
import { extentOf, type Figure, niceRange, padRange, type Range, unionRange } from 'omai-render/figure'
import {
  Choice,
  DraggableLine,
  DraggablePoints,
  FigureFrame,
  inBox,
  NumberField,
  ResponsiveChart,
  Select,
  Toggle,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import type { Point2 } from 'omai-engine/numerics/geometry'
import { Button } from '@/components/ui/button'
import {
  bendingEnergy,
  buildCurve,
  elevateBezier,
  insertKnot,
  interiorKnots,
  isFunctionType,
  openUniformKnots,
  sampleCurve,
  uniformKnots,
  unitNormal,
  type EndCondition,
  type SplineType,
  type Vec2,
} from './splines'

const LABELS: Record<SplineType, string> = {
  linear: 'Piecewise linear',
  polynomial: 'Interpolating polynomial',
  cubic: 'Cubic spline',
  pchip: 'PCHIP (monotone cubic)',
  akima: 'Akima',
  smoothing: 'Smoothing spline',
  'catmull-rom': 'Catmull–Rom / cardinal',
  bspline: 'B-spline',
  bezier: 'Bézier',
  nurbs: 'NURBS',
}
const ALL_TYPES = Object.keys(LABELS) as SplineType[]

const DEFAULT_POINTS: Vec2[] = [
  [1, 1.5],
  [2.5, 4.2],
  [4.2, 4.6],
  [5.8, 2],
  [7.5, 1.8],
  [9, 4.5],
]

type Preset = 'initial' | 'runge' | 'runge-chebyshev' | 'step' | 'uneven' | 'circle'
const PRESET_LABELS: Record<Preset, string> = {
  initial: 'Starting points',
  runge: 'Runge function, equispaced',
  'runge-chebyshev': 'Runge function, Chebyshev x',
  step: 'Step data (monotone)',
  uneven: 'Unevenly spaced points',
  circle: 'Circle (NURBS)',
}

/** 11 samples of 1 + 4 / (1 + 25 s^2) for s in [-1, 1], mapped to x in [0.5, 9.5]. */
function rungePoints(chebyshev: boolean): Vec2[] {
  const n = 11
  return Array.from({ length: n }, (_, k) => {
    const s = chebyshev ? -Math.cos(((2 * k + 1) * Math.PI) / (2 * n)) : -1 + (2 * k) / (n - 1)
    return [5 + 4.5 * s, 1 + 4 / (1 + 25 * s * s)] as Vec2
  })
}

const R2 = Math.SQRT1_2
const CIRCLE = {
  points: [
    [7.5, 3],
    [7.5, 5.5],
    [5, 5.5],
    [2.5, 5.5],
    [2.5, 3],
    [2.5, 0.5],
    [5, 0.5],
    [7.5, 0.5],
    [7.5, 3],
  ] as Vec2[],
  weights: [1, R2, 1, R2, 1, R2, 1, R2, 1],
  knots: [0, 0, 0, 0.25, 0.25, 0.5, 0.5, 0.75, 0.75, 1, 1, 1],
}

const PRESET_POINTS: Record<Exclude<Preset, 'initial' | 'circle'>, Vec2[]> = {
  runge: rungePoints(false),
  'runge-chebyshev': rungePoints(true),
  step: [
    [0.8, 1],
    [2, 1.1],
    [3.2, 1.2],
    [4.2, 1.25],
    [5, 4.6],
    [6.2, 4.7],
    [7.6, 4.75],
    [9.2, 4.8],
  ],
  uneven: [
    [1, 1],
    [1.6, 4.8],
    [2.1, 5],
    [6.5, 5.2],
    [7, 1.2],
    [9.2, 1.4],
  ],
}

type Alpha = '0' | '0.5' | '1'
type Lower = 'derivatives' | 'curvature'

export type SplinePlaygroundProps = {
  title?: string
  caption?: ReactNode
  initialType?: SplineType
  /** Spline types offered in the menu. Defaults to all of them. */
  types?: SplineType[]
  initialPoints?: Vec2[]
  initialWeights?: number[]
  /** Full knot vector for B-spline and NURBS types; must have points + degree + 1 entries. */
  initialKnots?: number[]
  initialDegree?: number
  initialKnotMode?: 'open' | 'uniform'
  initialEnd?: EndCondition
  initialAlpha?: 0 | 0.5 | 1
  initialTension?: number
  initialLogLambda?: number
  initialT?: number
  /** Presets offered in the menu. */
  presets?: Preset[]
  /** A second curve drawn dashed for comparison, e.g. a natural cubic spline under PCHIP. */
  overlay?: SplineType
  showPolygon?: boolean
  showComb?: boolean
  showConstruction?: boolean
  showOsculating?: boolean
  showBasis?: boolean
  showLower?: boolean
  initialLower?: Lower
  xRange?: [number, number]
  yRange?: [number, number]
}

/** Types drawn with a construction (de Casteljau, de Boor) at t. */
const CONSTRUCTED = new Set<unknown>(['bezier', 'bspline', 'nurbs'])

const clamp = (v: number, lo: number, hi: number) => Math.min(Math.max(v, lo), hi)
const MIN_POINTS = 3
const BASIS_RANGE: [number, number] = [-0.1, 1.05]
const MAX_POINTS = 16

const END_OPTIONS = [
  { value: 'natural' as const, label: 'natural' },
  { value: 'clamped' as const, label: 'clamped' },
  { value: 'not-a-knot' as const, label: 'not-a-knot' },
  { value: 'periodic' as const, label: 'periodic' },
]
const ALPHA_OPTIONS = [
  { value: '0' as const, label: 'uniform' },
  { value: '0.5' as const, label: 'centripetal' },
  { value: '1' as const, label: 'chordal' },
]
const KNOT_OPTIONS = [
  { value: 'open' as const, label: 'open uniform' },
  { value: 'uniform' as const, label: 'uniform' },
]
const LOWER_OPTIONS = [
  { value: 'derivatives' as const, label: 'first and second derivatives' },
  { value: 'curvature' as const, label: 'curvature' },
]

/** An axis range that only grows while `key` stays the same (a held, union-of-fits range), and starts again when it changes. */
function useHeldRange(fit: Range, key: string): Range {
  const [held, setHeld] = useState<{ key: string; range: Range }>({ key, range: fit })
  const next = held.key === key ? (unionRange([held.range, fit]) ?? fit) : fit
  if (held.key !== key || next[0] !== held.range[0] || next[1] !== held.range[1]) setHeld({ key, range: next })
  return next
}

/** Curves as one layer, or nothing when there are none. */
const curveLayer = (curves: Curve[]): Layer[] => (curves.length > 0 ? [lines(curves)] : [])

type Knobs = {
  type: SplineType
  end: EndCondition
  alpha: Alpha
  tension: number
  degree: number
  knotMode: 'open' | 'uniform'
  logLambda: number
  t: number
  polygon: boolean
  comb: boolean
  construction: boolean
  osculating: boolean
  lowerOn: boolean
  lower: Lower
  overlayOn: boolean
}

/**
 * A spline playground: draggable points, every common spline type, the basis functions below the curve, and
 * curvature, continuity and overshoot readouts. The maths lives in splines.ts.
 */
export function SplinePlayground({
  title = 'Spline playground',
  caption,
  initialType = 'cubic',
  types = ALL_TYPES,
  initialPoints = DEFAULT_POINTS,
  initialWeights,
  initialKnots,
  initialDegree = 3,
  initialKnotMode = 'open',
  initialEnd = 'natural',
  initialAlpha = 0.5,
  initialTension = 0,
  initialLogLambda = -1,
  initialT = 0.35,
  presets = ['initial', 'runge', 'runge-chebyshev', 'step', 'uneven', 'circle'],
  overlay,
  showPolygon = true,
  showComb = false,
  showConstruction = false,
  showOsculating = false,
  showBasis = true,
  showLower = false,
  initialLower = 'derivatives',
  xRange = [0, 10],
  yRange = [0, 6],
}: SplinePlaygroundProps) {
  const offered = types.filter((ty) => ALL_TYPES.includes(ty))
  const typeOptions = offered.map((ty) => ({ value: ty, label: LABELS[ty] }))
  const { values: state, set } = useParams<Knobs>({
    type: initialType,
    end: initialEnd,
    alpha: String(initialAlpha) as Alpha,
    tension: initialTension,
    degree: initialDegree,
    knotMode: initialKnotMode,
    logLambda: initialLogLambda,
    t: initialT,
    polygon: showPolygon,
    comb: showComb,
    construction: showConstruction,
    osculating: showOsculating,
    lowerOn: showLower,
    lower: initialLower,
    overlayOn: Boolean(overlay),
  })
  const tokens = useTokens()
  const { type, end, alpha, polygon, comb, construction, osculating, lowerOn, lower, overlayOn, knotMode } = state
  const [points, setPoints] = useState<Vec2[]>(initialPoints)
  const [weights, setWeights] = useState<number[]>(initialWeights ?? initialPoints.map(() => 1))
  const [selected, setSelected] = useState(0)
  const sig = (n: number, p: number, mode: string) => `${n}|${p}|${mode}`
  const [custom, setCustom] = useState<{ sig: string; knots: number[] } | null>(
    initialKnots
      ? {
          sig: sig(initialPoints.length, Math.min(initialDegree, initialPoints.length - 1), initialKnotMode),
          knots: initialKnots,
        }
      : null,
  )
  const [selectedKnot, setSelectedKnot] = useState<number | null>(null)
  const [preset, setPreset] = useState<Preset>('initial')

  // Shift-click removes a point. The handles report presses without modifier keys, so track Shift here.
  const shift = useRef(false)
  useEffect(() => {
    const track = (e: KeyboardEvent) => {
      shift.current = e.shiftKey
    }
    window.addEventListener('keydown', track)
    window.addEventListener('keyup', track)
    return () => {
      window.removeEventListener('keydown', track)
      window.removeEventListener('keyup', track)
    }
  }, [])

  const n = points.length
  const parametric = !isFunctionType(type)
  const usesKnots = type === 'bspline' || type === 'nurbs'
  const p = Math.min(state.degree, n - 1)
  const knotSig = sig(n, p, knotMode)
  const knots = useMemo(
    () => (custom?.sig === knotSig ? custom.knots : knotMode === 'open' ? openUniformKnots(n, p) : uniformKnots(n, p)),
    [custom, knotSig, knotMode, n, p],
  )

  const model = useMemo(
    () =>
      buildCurve({
        type,
        points,
        weights,
        end,
        alpha: Number(alpha),
        tension: state.tension,
        degree: p,
        knots,
        lambda: 10 ** state.logLambda,
      }),
    [type, points, weights, end, alpha, state.tension, p, knots, state.logLambda],
  )
  const overlayModel = useMemo(
    () =>
      overlay && overlayOn && overlay !== type
        ? buildCurve({
            type: overlay,
            points,
            weights,
            end: 'natural',
            alpha: 0.5,
            tension: 0,
            degree: p,
            knots,
            lambda: 10 ** state.logLambda,
          })
        : null,
    [overlay, overlayOn, type, points, weights, p, knots, state.logLambda],
  )
  const [lo, hi] = model.domain
  const u = lo + state.t * (hi - lo)

  const samples = useMemo(() => sampleCurve(model, 400), [model])
  const stats = useMemo(() => {
    const maxKappa = Math.max(...samples.map((s) => Math.abs(s.kappa)))
    const energy = bendingEnergy(samples)
    let overshoot: number | null = null
    if (!parametric && model.interpolates) {
      const ys = points.map((q) => q[1])
      const yMax = Math.max(...ys)
      const yMin = Math.min(...ys)
      const fs = samples.map((s) => s.e.p[1])
      const over = Math.max(0, Math.max(...fs) - yMax, yMin - Math.min(...fs))
      overshoot = yMax > yMin ? over / (yMax - yMin) : 0
    }
    return { maxKappa, energy, overshoot }
  }, [samples, parametric, model.interpolates, points])

  const current = model.at(u)
  const kappaAtT = (() => {
    const s = Math.hypot(...current.d1)
    return s < 1e-12 ? 0 : (current.d1[0] * current.d2[1] - current.d1[1] * current.d2[0]) / s ** 3
  })()

  // The slow-changing layers of the curve chart.
  const curveLayers = useMemo((): Layer[] => {
    const curves: Curve[] = []
    if (polygon && parametric) {
      curves.push({
        name: 'control polygon',
        x: points.map((q) => q[0]),
        y: points.map((q) => q[1]),
        colour: tokens.muted,
        dash: 'dashed',
      })
    }
    if (overlayModel && overlay) {
      const os = sampleCurve(overlayModel, 300)
      curves.push({
        name: LABELS[overlay],
        x: os.map((s) => s.e.p[0]),
        y: os.map((s) => s.e.p[1]),
        colour: tokens.tab1,
        dash: 'dashed',
      })
    }
    curves.push({
      name: LABELS[type],
      x: samples.map((s) => s.e.p[0]),
      y: samples.map((s) => s.e.p[1]),
      colour: tokens.tab0,
    })
    if (comb) {
      const scale = stats.maxKappa > 1e-9 ? 1.2 / stats.maxKappa : 0
      const tips: Vec2[] = []
      // The teeth of the comb, one curve broken by NaN.
      const teeth = { x: [] as number[], y: [] as number[] }
      samples.forEach((s, i) => {
        const nrm = unitNormal(s.e.d1)
        const tip: Vec2 = [s.e.p[0] - scale * s.kappa * nrm[0], s.e.p[1] - scale * s.kappa * nrm[1]]
        tips.push(tip)
        if (i % 4 === 0) {
          teeth.x.push(s.e.p[0], tip[0], NaN)
          teeth.y.push(s.e.p[1], tip[1], NaN)
        }
      })
      curves.push(
        { name: 'curvature comb', x: tips.map((q) => q[0]), y: tips.map((q) => q[1]), colour: tokens.muted },
        { x: teeth.x, y: teeth.y, colour: tokens.muted, width: 1 },
      )
    }
    const layers: Layer[] = curveLayer(curves)
    if (usesKnots && model.joins.length) {
      const at = model.joins.map((k) => model.at(k).p)
      layers.push(pointLayer([{ name: 'knots', x: at.map((q) => q[0]), y: at.map((q) => q[1]), colour: tokens.tab2 }]))
    }
    return layers
  }, [
    polygon,
    parametric,
    points,
    overlayModel,
    overlay,
    type,
    samples,
    comb,
    stats.maxKappa,
    usesKnots,
    model,
    tokens,
  ])

  // Fast-changing layers (at the parameter t) are built every render; they are small.
  const tCurves: Curve[] = []
  const tLayers: Layer[] = []
  if (construction && model.construction) {
    const levels = model.construction(u)
    levels.slice(1).forEach((level) => {
      if (level.length > 1)
        tCurves.push({
          name: 'construction',
          x: level.map((q) => q[0]),
          y: level.map((q) => q[1]),
          colour: tokens.tab3,
        })
    })
    const pts = levels.slice(1, -1).flat()
    if (pts.length)
      tLayers.push(
        pointLayer([{ name: 'construction', x: pts.map((q) => q[0]), y: pts.map((q) => q[1]), colour: tokens.tab3 }]),
      )
  }
  if (osculating && Math.abs(kappaAtT) > 1e-3) {
    const nrm = unitNormal(current.d1)
    const r = 1 / kappaAtT
    const c: Vec2 = [current.p[0] + r * nrm[0], current.p[1] + r * nrm[1]]
    const ring = Array.from({ length: 181 }, (_, i) => (2 * Math.PI * i) / 180)
    tCurves.push({
      name: 'osculating circle',
      x: ring.map((a) => c[0] + Math.abs(r) * Math.cos(a)),
      y: ring.map((a) => c[1] + Math.abs(r) * Math.sin(a)),
      colour: tokens.muted,
      dash: 'dashed',
    })
  }
  const chosen = points[selected]
  if (chosen) {
    const ring = Array.from({ length: 41 }, (_, i) => (2 * Math.PI * i) / 40)
    const [sx, sy] = chosen
    tCurves.push({
      name: 'selected point',
      x: ring.map((a) => sx + 0.28 * Math.cos(a)),
      y: ring.map((a) => sy + 0.28 * Math.sin(a)),
      colour: tokens.fg,
    })
  }
  tLayers.push(pointLayer([{ name: 'C(t)', x: [current.p[0]], y: [current.p[1]], colour: tokens.fg }]))

  const inView = inBox(xRange, yRange)
  const clampPoint = (q: Point2): Vec2 => {
    const [x, y] = inView(q)
    return [x, y]
  }
  const removePoint = (i: number) => {
    if (n <= MIN_POINTS) return
    setPoints((prev) => prev.filter((_, j) => j !== i))
    setWeights((prev) => prev.filter((_, j) => j !== i))
    setSelected((s) => Math.max(0, Math.min(s > i ? s - 1 : s, n - 2)))
  }
  /** Where a new point goes: parametric curves insert it where the control polygon grows least; function types sort by x. */
  const insertionIndex = (q: Vec2): number => {
    let at = n
    if (parametric) {
      const d = (a: Vec2, b: Vec2) => Math.hypot(a[0] - b[0], a[1] - b[1])
      const first = points[0] ?? q
      const last = points[n - 1] ?? q
      let best = d(last, q)
      if (d(first, q) < best) {
        best = d(first, q)
        at = 0
      }
      for (let i = 0; i < n - 1; i++) {
        const a = points[i] ?? q
        const b = points[i + 1] ?? q
        const cost = d(a, q) + d(q, b) - d(a, b)
        if (cost < best) {
          best = cost
          at = i + 1
        }
      }
    }
    return at
  }

  // The handle being dragged, the index a point added by a press went to (it follows the pointer until release), and
  // whether a Shift-press removed a point (its drag is ignored).
  const dragging = useRef(-1)
  const adding = useRef<number | null>(null)
  const removed = useRef(false)
  const onPoints = (next: Point2[]) => {
    if (removed.current) return
    if (adding.current !== null) {
      // A move of the point the press added: it is the last of the press-time list.
      const at = adding.current
      const q = next[next.length - 1]
      if (q) setPoints((prev) => prev.map((old, j) => (j === at ? clampPoint(q) : old)))
      return
    }
    if (next.length === n + 1) {
      const q = next[n]
      if (!q) return
      const added = clampPoint(q)
      const at = insertionIndex(added)
      adding.current = at
      setPoints((prev) => [...prev.slice(0, at), added, ...prev.slice(at)])
      setWeights((prev) => [...prev.slice(0, at), 1, ...prev.slice(at)])
      setSelected(at)
      return
    }
    // A drag (or an arrow-key nudge) moves one point: the dragged one, or the one whose entry changed.
    const i = dragging.current >= 0 ? dragging.current : next.findIndex((q, j) => q !== points[j])
    const q = next[i]
    if (i < 0 || !q) return
    setSelected(i)
    setPreset('initial')
    setPoints((prev) => prev.map((old, j) => (j === i ? clampPoint(q) : old)))
  }
  const onActive = (i: number) => {
    if (i < 0) {
      dragging.current = -1
      adding.current = null
      removed.current = false
      return
    }
    if (i < n && shift.current) {
      removed.current = true
      removePoint(i)
      return
    }
    if (i < n) {
      dragging.current = i
      setSelected(i)
    }
  }

  // Knots: interior ones (strictly inside the domain) can be dragged on the basis chart.
  const knotIndices = usesKnots ? knots.map((_, j) => j).filter((j) => j > p && j < knots.length - 1 - p) : []
  const setKnots = (next: number[]) => setCustom({ sig: knotSig, knots: next })
  const dragKnot = (j: number, v: number) => {
    const next = [...knots]
    next[j] = clamp(v, Math.max(knots[j - 1] ?? lo, lo + 1e-3), Math.min(knots[j + 1] ?? hi, hi - 1e-3))
    setSelectedKnot(j)
    setKnots(next)
  }
  const activeKnot =
    selectedKnot !== null && knotIndices.includes(selectedKnot)
      ? selectedKnot
      : knotIndices[Math.floor(knotIndices.length / 2)]
  const multiplicity = activeKnot === undefined ? 1 : knotIndices.filter((j) => knots[j] === knots[activeKnot]).length
  const setMultiplicity = (m: number) => {
    if (activeKnot === undefined) return
    const v = knots[activeKnot] ?? 0
    const group = knotIndices.filter((j) => knots[j] === v)
    const last = knotIndices[knotIndices.length - 1] ?? activeKnot
    let start = group[0] ?? activeKnot
    if (start + m - 1 > last) start = last - m + 1
    const next = [...knots]
    const inGroup = (j: number) => j >= start && j < start + m
    knotIndices.forEach((j) => {
      if (inGroup(j)) next[j] = v
    })
    // Knots that left the group spread evenly towards the next distinct knot, keeping the vector non-decreasing.
    const freed = group.filter((j) => !inGroup(j))
    if (freed.length) {
      const lastOfGroup = group[group.length - 1] ?? activeKnot
      const after = knots.find((k, j) => j > lastOfGroup && k > v) ?? hi
      freed.forEach((j, k) => {
        next[j] = v + ((after - v) * (k + 1)) / (freed.length + 1)
      })
    }
    for (let j = 1; j < next.length; j++) next[j] = Math.max(next[j] ?? 0, next[j - 1] ?? 0)
    setSelectedKnot(start)
    setKnots(next)
  }

  const setT = (v: number) => set({ t: hi > lo ? clamp((v - lo) / (hi - lo), 0, 1) : 0 })

  const basisChart = useMemo(() => {
    const basisOf = model.basis
    if (!basisOf) return null
    const us = Array.from({ length: 241 }, (_, i) => lo + ((hi - lo) * i) / 240)
    const rows = us.map((v) => basisOf(v))
    const count = rows[0]?.length ?? 0
    const sel = model.order.indexOf(selected)
    const curves: Curve[] = []
    for (let j = 0; j < count; j++) {
      if (j === sel) continue
      curves.push({
        ...(curves.length === 0 ? { name: 'basis functions' } : {}),
        x: us,
        y: rows.map((r) => r[j] ?? 0),
        colour: tokens.muted,
      })
    }
    if (sel >= 0)
      curves.push({
        name: 'basis function of the selected point',
        x: us,
        y: rows.map((r) => r[sel] ?? 0),
        colour: tokens.tab0,
      })
    const all = rows.flat()
    const yMin = Math.max(-1.5, Math.min(-0.1, ...all))
    const yMax = Math.min(2.5, Math.max(1.05, ...all))
    return { curves, yRange: [yMin, yMax] as [number, number] }
  }, [model, lo, hi, selected, tokens])

  const basisAtT = model.basis ? model.basis(u) : []
  const dotsAtT = basisAtT.filter((v) => Math.abs(v) > 1e-9)

  const lowerCurves = useMemo((): Curve[] => {
    const us = samples.map((s) => s.u)
    if (lower === 'curvature')
      return [{ name: 'curvature κ', x: us, y: samples.map((s) => s.kappa), colour: tokens.tab0 }]
    if (!parametric)
      return [
        { name: "f'(x)", x: us, y: samples.map((s) => s.e.d1[1]), colour: tokens.tab0 },
        { name: "f''(x)", x: us, y: samples.map((s) => s.e.d2[1]), colour: tokens.tab1 },
      ]
    return [
      { name: "x'(u)", x: us, y: samples.map((s) => s.e.d1[0]), colour: tokens.tab0 },
      { name: "y'(u)", x: us, y: samples.map((s) => s.e.d1[1]), colour: tokens.tab1 },
      { name: "x''(u)", x: us, y: samples.map((s) => s.e.d2[0]), colour: tokens.tab2 },
      { name: "y''(u)", x: us, y: samples.map((s) => s.e.d2[1]), colour: tokens.tab3 },
    ]
  }, [samples, lower, parametric, tokens])
  const lowerFit = useMemo((): Range => {
    const ys = lowerCurves.flatMap((c) => [...(c.y as readonly number[])]).filter(Number.isFinite)
    return niceRange(padRange(extentOf(ys) ?? [0, 1], 0.04))
  }, [lowerCurves])
  const lowerRange = useHeldRange(lowerFit, `${type}:${lower}`)

  const loadPreset = (pr: Preset) => {
    setPreset(pr)
    setSelected(0)
    setCustom(null)
    if (pr === 'circle') {
      set({ type: 'nurbs', degree: 2, knotMode: 'open' })
      setPoints(CIRCLE.points)
      setWeights(CIRCLE.weights)
      setCustom({ sig: sig(CIRCLE.points.length, 2, 'open'), knots: CIRCLE.knots })
      return
    }
    const pts = pr === 'initial' ? initialPoints : PRESET_POINTS[pr]
    setPoints(pts)
    setWeights(pr === 'initial' && initialWeights ? initialWeights : pts.map(() => 1))
    if (pr === 'initial' && initialKnots)
      setCustom({ sig: sig(pts.length, Math.min(initialDegree, pts.length - 1), initialKnotMode), knots: initialKnots })
  }

  const continuity =
    model.continuity === Infinity
      ? 'C∞'
      : model.continuity < 0
        ? 'discontinuous'
        : `C${String(model.continuity).replace(/\d/g, (d) => '⁰¹²³⁴⁵⁶⁷⁸⁹'[Number(d)] ?? d)}`

  // Rebuilt every render, with the small layers at t.
  const buildCurveChart = (fig: Figure) =>
    cartesian([...curveLayers, ...curveLayer(tCurves), ...tLayers], {
      figure: fig,
      aspect: 'equal',
      x: { limits: xRange },
      y: { limits: yRange },
    })

  const paramLabel = parametric ? 'parameter u' : 'x'
  const buildBasis = (fig: Figure) =>
    cartesian(
      [
        ...curveLayer(basisChart?.curves ?? []),
        ...(dotsAtT.length > 0
          ? [pointLayer([{ name: 'values at t', x: dotsAtT.map(() => u), y: dotsAtT, colour: tokens.fg }])]
          : []),
      ],
      {
        figure: fig,
        x: { label: paramLabel, limits: [lo, hi] },
        y: { label: 'basis value', limits: basisChart?.yRange ?? BASIS_RANGE },
      },
    )
  const buildLower = (fig: Figure) =>
    cartesian(curveLayer(lowerCurves), {
      figure: fig,
      x: { label: paramLabel, limits: [lo, hi] },
      y: { label: lower === 'curvature' ? 'curvature' : 'derivative', limits: lowerRange },
    })

  const tLine = <DraggableLine axis="x" value={u} onChange={setT} min={lo} max={hi} label="t" />

  const knotText = usesKnots ? knots.map((k) => formatNumber(Number(k.toFixed(3)))).join(', ') : null
  const inner = usesKnots ? interiorKnots(knots, p) : []

  const controls = (
    <>
      {offered.length > 1 && (
        <Select label="Spline type" value={type} options={typeOptions} onChange={(v) => set({ type: v })} />
      )}
      {type === 'cubic' && (
        <Select label="End condition" value={end} options={END_OPTIONS} onChange={(v) => set({ end: v })} />
      )}
      {type === 'catmull-rom' && (
        <>
          <Choice
            label="Parameterisation (α)"
            value={alpha}
            options={ALPHA_OPTIONS}
            onChange={(v) => set({ alpha: v })}
          />
          <NumberField
            label="Tension τ"
            value={state.tension}
            onChange={(v) => set({ tension: v })}
            min={0}
            max={1}
            step={0.05}
          />
        </>
      )}
      {usesKnots && (
        <>
          <NumberField
            label="Degree p"
            value={state.degree}
            onChange={(v) => set({ degree: v })}
            min={1}
            max={5}
            step={1}
            integer
          />
          <Choice label="Knots" value={knotMode} options={KNOT_OPTIONS} onChange={(v) => set({ knotMode: v })} />
        </>
      )}
      {type === 'smoothing' && (
        <NumberField
          label="log₁₀ λ"
          value={state.logLambda}
          onChange={(v) => set({ logLambda: v })}
          min={-4}
          max={3}
          step={0.05}
          format={(v) => `${formatNumber(v)} (λ = ${formatNumber(10 ** v)})`}
        />
      )}
      <NumberField
        label="Parameter t"
        value={state.t}
        onChange={(v) => set({ t: v })}
        min={0}
        max={1}
        step={0.005}
        format={(v) => v.toFixed(3)}
      />
      {presets.length > 1 && (
        <Select
          label="Load points"
          value={preset}
          options={presets.map((pr) => ({ value: pr, label: PRESET_LABELS[pr] }))}
          onChange={(v) => loadPreset(v)}
        />
      )}
      {usesKnots && activeKnot !== undefined && p > 1 && (
        <NumberField
          label={`Multiplicity of the knot at ${formatNumber(knots[activeKnot] ?? 0)}`}
          value={multiplicity}
          onChange={(m) => setMultiplicity(Math.round(m))}
          min={1}
          max={Math.min(p, knotIndices.length)}
          step={1}
          integer
        />
      )}
      {type === 'nurbs' && (
        <NumberField
          label={`Weight of point ${selected + 1}`}
          value={weights[selected] ?? 1}
          onChange={(v) => setWeights((prev) => prev.map((w, i) => (i === selected ? v : w)))}
          min={0.05}
          max={5}
          step={0.05}
        />
      )}
      {parametric && <Toggle label="control polygon" value={polygon} onChange={(v) => set({ polygon: v })} />}
      <Toggle label="curvature comb" value={comb} onChange={(v) => set({ comb: v })} />
      {CONSTRUCTED.has(type) && (
        <Toggle label="construction at t" value={construction} onChange={(v) => set({ construction: v })} />
      )}
      <Toggle label="osculating circle" value={osculating} onChange={(v) => set({ osculating: v })} />
      <Toggle label="derivative plots" value={lowerOn} onChange={(v) => set({ lowerOn: v })} />
      {lowerOn && (
        <Select label="Lower panel" value={lower} options={LOWER_OPTIONS} onChange={(v) => set({ lower: v })} />
      )}
      {overlay && overlay !== type && (
        <Toggle
          label={`compare with ${LABELS[overlay].toLowerCase()}`}
          value={overlayOn}
          onChange={(v) => set({ overlayOn: v })}
        />
      )}
      <div className="flex flex-wrap gap-2">
        {usesKnots && (
          <Button
            variant="outline"
            size="sm"
            disabled={n >= MAX_POINTS}
            onClick={() => {
              const r = insertKnot(points, type === 'nurbs' ? weights : points.map(() => 1), knots, p, u)
              setPoints(r.points)
              setWeights(r.weights)
              setCustom({ sig: sig(r.points.length, p, knotMode), knots: r.knots })
            }}
          >
            Insert knot at t
          </Button>
        )}
        {type === 'bezier' && (
          <Button
            variant="outline"
            size="sm"
            disabled={n >= MAX_POINTS}
            onClick={() => {
              setPoints(elevateBezier(points))
              setWeights((prev) => [...prev, 1])
            }}
          >
            Elevate degree
          </Button>
        )}
        <Button variant="outline" size="sm" disabled={n <= MIN_POINTS} onClick={() => removePoint(selected)}>
          Remove point {selected + 1}
        </Button>
      </div>
    </>
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title={title}
      caption={
        caption ?? (
          <>
            Drag a point to move it. Click empty space to add a point; Shift-click a point to remove it. Drag the t line
            {usesKnots ? ' or a knot line' : ''} in the lower panel.
          </>
        )
      }
      controls={controls}
      readouts={[
        { label: 'continuity', value: continuity },
        ...(usesKnots && inner.length > 0
          ? [{ label: 'knot multiplicities', value: inner.map((k) => k.multiplicity).join(', ') }]
          : []),
        {
          label: 'basis functions',
          value: model.basisCount === null ? 'none (not linear in the data)' : String(model.basisCount),
        },
        { label: 'max |κ|', value: formatNumber(stats.maxKappa) },
        { label: 'bending energy ∫κ² ds', value: formatNumber(stats.energy) },
        ...(stats.overshoot !== null
          ? [{ label: 'overshoot', value: `${formatNumber(100 * stats.overshoot)}% of the data range` }]
          : []),
        { label: parametric ? 'u at t' : 'x at t', value: formatNumber(u) },
        { label: 'κ at t', value: formatNumber(kappaAtT) },
        ...(type === 'cubic' && end === 'periodic'
          ? [{ label: 'periodic', value: "the last point takes the first point's height" }]
          : []),
        ...(knotText ? [{ label: 'knot vector', value: `[${knotText}]` }] : []),
      ]}
    >
      <div className="flex flex-col gap-2">
        <ResponsiveChart
          aspect={(xRange[1] - xRange[0]) / (yRange[1] - yRange[0])}
          narrowAspect={1.3}
          build={buildCurveChart}
          overlay={
            <DraggablePoints
              points={points}
              labels={points.map((_, i) => `point ${i + 1}`)}
              colour={tokens.fg}
              constrain={inView}
              add
              max={MAX_POINTS}
              onActive={onActive}
              onChange={onPoints}
            />
          }
        />
        {showBasis &&
          (basisChart ? (
            <ResponsiveChart
              aspect={3.3}
              narrowAspect={2}
              build={buildBasis}
              overlay={
                <>
                  {tLine}
                  {knotIndices.map((j) => (
                    <DraggableLine
                      key={j}
                      axis="x"
                      value={knots[j] ?? lo}
                      onChange={(v) => dragKnot(j, v)}
                      min={lo}
                      max={hi}
                      colour={tokens.muted}
                      label={`knot ${j}`}
                    />
                  ))}
                </>
              }
            />
          ) : (
            <p className="rounded-md bg-muted p-3 text-xs text-muted-foreground">
              {LABELS[type]} chooses its slopes from the data by a non-linear rule, so the curve is not a fixed linear
              combination of the data values and has no basis functions to plot.
            </p>
          ))}
        {lowerOn && <ResponsiveChart aspect={3.3} narrowAspect={2} build={buildLower} overlay={tLine} />}
      </div>
    </FigureFrame>
  )
}
