/**
 * The change of variables with omai-engine/dists: a base law pushed through a bijector (dists.bijectors) is the
 * transformed law (dists.compose.transformed), whose density carries the Jacobian factor; x², which has two preimages,
 * is the sum of two transformed laws, one per branch. Slopes come from autodiff (omai-engine/autodiff), integrals from
 * adaptive quadrature (numerics/quadrature).
 */
import { grad } from 'omai-engine/autodiff'
import * as D from 'omai-engine/dists'
import { quad } from 'omai-engine/numerics/quadrature'
import { keyFromPath } from 'omai-engine/random'
import { quantile } from 'omai-engine/stats'
import { item, tensor, toFlat, type Value } from 'omai-engine/tensor'
import { slot } from '@lab/kit/plot/data'
import { annotations, cartesian, histogram, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { live, tex } from 'omai-render/maths'
import {
  DraggableLine,
  Equation,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  Select,
  Toggle,
  useParams,
  useTokens,
  type ReadoutItem,
  useHeldRange,
} from 'omai-render/react'
import { formatNumber, type Tokens } from 'omai-render/theme'
import { useCallback, useMemo, type ReactNode } from 'react'

const clamp = (v: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, v))
/** Non-finite values become gaps in lines. */
const gap = (v: number) => (Number.isFinite(v) ? v : Number.NaN)
const grid = (lo: number, hi: number, n: number) => Array.from({ length: n }, (_, i) => lo + ((hi - lo) * i) / (n - 1))
/** A number, six significant digits at most. */
const fmt = (v: number) => (Number.isFinite(v) ? formatNumber(Number(v.toPrecision(6))) : String(v))

type Range = readonly [number, number]
/** An interval of the real line with open or closed ends. */
type Interval = { lower: number; upper: number; lowerOpen: boolean; upperOpen: boolean }

const BINS = 48
/** Width of the interval dx around x₀, as a share of the input axis. */
const DX = 0.04

/** A one-dimensional support or (co)domain as an interval; null for supports that are not one interval. */
function intervalOf(s: D.Support): Interval | null {
  switch (s.kind) {
    case 'real':
      return { lower: -Infinity, upper: Infinity, lowerOpen: true, upperOpen: true }
    case 'positive':
      return { lower: 0, upper: Infinity, lowerOpen: true, upperOpen: true }
    case 'nonNegative':
      return { lower: 0, upper: Infinity, lowerOpen: false, upperOpen: true }
    case 'unitInterval':
      return { lower: 0, upper: 1, lowerOpen: false, upperOpen: false }
    case 'interval':
      return { lower: item(s.low), upper: item(s.high), lowerOpen: false, upperOpen: false }
    case 'greaterThan':
      return { lower: item(s.low), upper: Infinity, lowerOpen: true, upperOpen: true }
    case 'lessThan':
      return { lower: -Infinity, upper: item(s.high), lowerOpen: true, upperOpen: true }
    default:
      return null
  }
}

const contains = (outer: Interval, inner: Interval) =>
  (inner.lower > outer.lower ||
    (inner.lower === outer.lower && (outer.lower === -Infinity || !outer.lowerOpen || inner.lowerOpen))) &&
  (inner.upper < outer.upper ||
    (inner.upper === outer.upper && (outer.upper === Infinity || !outer.upperOpen || inner.upperOpen)))

const intersect = (a: Interval, b: Interval): Interval | null => {
  const lower = Math.max(a.lower, b.lower)
  const upper = Math.min(a.upper, b.upper)
  if (!(lower <= upper)) return null
  return {
    lower,
    upper,
    lowerOpen: (a.lower === lower && a.lowerOpen) || (b.lower === lower && b.lowerOpen),
    upperOpen: (a.upper === upper && a.upperOpen) || (b.upper === upper && b.upperOpen),
  }
}

/** A number for TeX. */
const texNum = (v: number) => formatNumber(Number(v.toPrecision(3)))

/** An interval as TeX: \mathbb{R}, (0, \infty), [0, 1]. */
function intervalTex(i: Interval): string {
  if (i.lower === -Infinity && i.upper === Infinity) return String.raw`\mathbb{R}`
  const end = (v: number) => (v === Infinity ? String.raw`\infty` : v === -Infinity ? String.raw`-\infty` : texNum(v))
  return `${i.lowerOpen ? '(' : '['}${end(i.lower)}, ${end(i.upper)}${i.upperOpen ? ')' : ']'}`
}
/** An interval as text: (0, ∞), [0, 1]. */
const intervalText = (i: Interval) => {
  const end = (v: number) => (v === Infinity ? '∞' : v === -Infinity ? '−∞' : fmt(v))
  return `${i.lowerOpen ? '(' : '['}${end(i.lower)}, ${end(i.upper)}${i.upperOpen ? ')' : ']'}`
}

// ── Input distributions and maps ────────────────────────────────────────────────────────────────────────────────────

type BaseName = 'normal' | 'uniform' | 'exponential' | 'beta' | 'gamma'
type MapName = 'affine' | 'exp' | 'log' | 'sigmoid' | 'tanh' | 'softplus' | 'power' | 'square' | 'probit'
type Params = {
  mu: number
  sigma: number
  lowA: number
  highB: number
  rate: number
  alpha: number
  betaB: number
  shape: number
  gammaRate: number
  slopeA: number
  shiftB: number
  T: number
  p: number
}

const BASES: { value: BaseName; label: string }[] = [
  { value: 'normal', label: 'Normal' },
  { value: 'uniform', label: 'Uniform' },
  { value: 'exponential', label: 'Exponential' },
  { value: 'beta', label: 'Beta' },
  { value: 'gamma', label: 'Gamma' },
]

const baseOf = (name: BaseName, p: Params): D.Distribution =>
  name === 'normal'
    ? D.normal(p.mu, p.sigma)
    : name === 'uniform'
      ? D.uniform(p.lowA, p.highB)
      : name === 'exponential'
        ? D.exponential(p.rate)
        : name === 'beta'
          ? D.beta(p.alpha, p.betaB)
          : D.gamma(p.shape, p.gammaRate)

const BASE_TEX: Record<BaseName, (p: Params) => string> = {
  normal: (p) => String.raw`\mathcal{N}(${texNum(p.mu)}, ${texNum(p.sigma)}^2)`,
  uniform: (p) => String.raw`\mathrm{Uniform}(${texNum(p.lowA)}, ${texNum(p.highB)})`,
  exponential: (p) => String.raw`\mathrm{Exponential}(${texNum(p.rate)})`,
  beta: (p) => String.raw`\mathrm{Beta}(${texNum(p.alpha)}, ${texNum(p.betaB)})`,
  gamma: (p) => String.raw`\mathrm{Gamma}(${texNum(p.shape)}, ${texNum(p.gammaRate)})`,
}

const MAPS: { value: MapName; label: string }[] = [
  { value: 'affine', label: 'affine a·x + b' },
  { value: 'exp', label: 'exp' },
  { value: 'log', label: 'log' },
  { value: 'sigmoid', label: 'sigmoid σ(x / T)' },
  { value: 'tanh', label: 'tanh' },
  { value: 'softplus', label: 'softplus' },
  { value: 'power', label: 'power xᵖ' },
  { value: 'square', label: 'square x² (two preimages)' },
  { value: 'probit', label: 'normal cdf Φ (probability integral transform)' },
]

const FORMULA: Record<MapName, string> = {
  affine: 'g(x) = ax + b',
  exp: 'g(x) = e^x',
  log: String.raw`g(x) = \log x`,
  sigmoid: String.raw`g(x) = \sigma(x / T)`,
  tanh: String.raw`g(x) = \tanh x`,
  softplus: String.raw`g(x) = \log(1 + e^x)`,
  power: 'g(x) = x^p',
  square: 'g(x) = x^2',
  probit: String.raw`g(x) = \Phi(x)`,
}

/** A map: one bijector per monotone branch, each with the part of the domain it covers; the map's domain and codomain. */
type MapSpec = {
  branches: { bijector: D.bijectors.Bijector; domain: Interval }[]
  domain: Interval
  codomain: Interval
}

const REAL: Interval = { lower: -Infinity, upper: Infinity, lowerOpen: true, upperOpen: true }

/** One bijector as a map with a single branch on its whole domain. */
function single(b: D.bijectors.Bijector): MapSpec {
  const domain = intervalOf(b.domain) ?? REAL
  return { branches: [{ bijector: b, domain }], domain, codomain: intervalOf(b.codomain) ?? REAL }
}

function mapOf(name: MapName, p: Params): MapSpec {
  const B = D.bijectors
  switch (name) {
    case 'affine':
      if (p.slopeA === 0) throw new Error('An affine map with slope 0 is not invertible.')
      return single(B.affine(p.shiftB, p.slopeA))
    case 'exp':
      return single(B.exp())
    case 'log':
      return single(B.invert(B.exp()))
    case 'sigmoid':
      return single(B.chain([B.affine(0, 1 / p.T), B.sigmoid()]))
    case 'tanh':
      return single(B.tanh())
    case 'softplus':
      return single(B.softplus())
    case 'power':
      if (p.p === 0) throw new Error('x⁰ is constant: the power must be nonzero.')
      return single(B.power(p.p))
    case 'probit':
      return single(B.normalCdf())
    case 'square':
      // Two monotone branches: x² on (0, ∞), and (−x)² on (−∞, 0) (a reflection, then the square).
      return {
        branches: [
          { bijector: B.power(2), domain: { lower: 0, upper: Infinity, lowerOpen: true, upperOpen: true } },
          {
            bijector: B.chain([B.affine(0, -1), B.power(2)]),
            domain: { lower: -Infinity, upper: 0, lowerOpen: true, upperOpen: true },
          },
        ],
        domain: REAL,
        codomain: { lower: 0, upper: Infinity, lowerOpen: false, upperOpen: true },
      }
  }
}

/** The image of an interval under a monotone bijector (its ends mapped, infinite ends as limits). */
function imageOf(b: D.bijectors.Bijector, i: Interval): Interval {
  const ya = item(b.forward(i.lower))
  const yb = item(b.forward(i.upper))
  return ya <= yb
    ? { lower: ya, upper: yb, lowerOpen: i.lowerOpen, upperOpen: i.upperOpen }
    : { lower: yb, upper: ya, lowerOpen: i.upperOpen, upperOpen: i.lowerOpen }
}

/** A peak for a density axis: the curve's, but no more than 2.5 times the histogram's (densities can be infinite). */
const densityPeak = (curve: readonly number[], hist: readonly number[]) => {
  const h = Math.max(...hist)
  const c = Math.max(0, ...curve.filter(Number.isFinite))
  return 1.1 * Math.max(h, Math.min(c, 2.5 * h))
}

/** Bin heights as a density of all n draws (draws outside the window count towards n but are not drawn). */
const weightsFor = (n: number, [lo, hi]: Range) => new Array<number>(n).fill(BINS / (n * (hi - lo)))
const edgesFor = ([lo, hi]: Range) => grid(lo, hi, BINS + 1)

/** A support along a density axis (the r59 idiom): a thick bar on the axis with closed or open ends marked. */
function supportLayers(t: Tokens, i: Interval, w: Range, orient: 'x' | 'y') {
  const lo = Math.max(i.lower, w[0])
  const hi = Math.min(i.upper, w[1])
  const ends = [
    ...(Number.isFinite(i.lower) ? [{ at: i.lower, open: i.lowerOpen }] : []),
    ...(Number.isFinite(i.upper) ? [{ at: i.upper, open: i.upperOpen }] : []),
  ]
  const along = (vals: number[]) =>
    orient === 'x' ? { x: vals, y: vals.map(() => 0) } : { x: vals.map(() => 0), y: vals }
  return [
    annotations({
      regions: [
        ...(i.lower > w[0]
          ? [
              orient === 'x'
                ? { x: [w[0], i.lower] as Range, colour: t.muted }
                : { y: [w[0], i.lower] as Range, colour: t.muted },
            ]
          : []),
        ...(i.upper < w[1]
          ? [
              orient === 'x'
                ? { x: [i.upper, w[1]] as Range, colour: t.muted }
                : { y: [i.upper, w[1]] as Range, colour: t.muted },
            ]
          : []),
      ],
    }),
    lines([{ name: 'support', ...along([lo, hi]), colour: t.fg, width: 6, opacity: 0.35 }]),
    ...ends.map((e) =>
      points([{ ...along([e.at]), colour: t.fg, size: 9, symbol: e.open ? 'emptyCircle' : 'circle' }]),
    ),
  ]
}

// ── The figure ───────────────────────────────────────────────────────────────────────────────────────────────────────

/**
 * The change of variables as three aligned panels: the map y = g(x) at the top left, the input density p_X along the
 * bottom (sharing x), and the output density p_Y rotated on the right (sharing y), each with a histogram of draws.
 */
export function TransformedSpecimen() {
  const t = useTokens()
  const { values: v, set } = useParams({
    base: 'normal' as BaseName,
    map: 'exp' as MapName,
    mu: 0,
    sigma: 0.8,
    lowA: -1,
    highB: 1,
    rate: 1,
    alpha: 2,
    betaB: 3,
    shape: 2,
    gammaRate: 1,
    slopeA: 1.5,
    shiftB: 0,
    T: 1,
    p: 0.5,
    // Off: the naive density p_X(g⁻¹(y)) alone, which misses the histogram. On: the Jacobian-scaled p_Y, with the
    // naive curve kept dashed so the difference shows.
    jacobian: false as boolean,
    size: 5000,
    seed: 1,
    x0: 0.5,
  })
  const params: Params = v

  // The base, the map and the pushforward; a base whose support is not inside the map's domain is refused.
  const setup = useMemo(() => {
    let X: D.Distribution | null = null
    let g: MapSpec | null = null
    try {
      X = baseOf(v.base, params)
      g = mapOf(v.map, params)
      const xSet = intervalOf(X.support)
      if (!xSet) throw new Error('The support of X is not an interval.')
      if (!contains(g.domain, xSet))
        throw new Error(
          `The support of X, ${intervalText(xSet)}, is not inside the domain of g, ${intervalText(g.domain)}.`,
        )
      // Each branch with the part of X's support it covers, its image and the transformed law through it.
      const pieces = g.branches.flatMap(({ bijector, domain }) => {
        const part = intersect(domain, xSet)
        if (!part || !(part.upper > part.lower)) return []
        return [
          { bijector, part, image: imageOf(bijector, part), law: D.compose.transformed(X as D.Distribution, bijector) },
        ]
      })
      const first = pieces[0]
      if (!first) throw new Error('No branch of g meets the support of X.')
      const ySet = pieces.slice(1).reduce(
        (u, p) => ({
          lower: Math.min(u.lower, p.image.lower),
          upper: Math.max(u.upper, p.image.upper),
          lowerOpen:
            u.lower < p.image.lower
              ? u.lowerOpen
              : p.image.lower < u.lower
                ? p.image.lowerOpen
                : u.lowerOpen && p.image.lowerOpen,
          upperOpen:
            u.upper > p.image.upper
              ? u.upperOpen
              : p.image.upper > u.upper
                ? p.image.upperOpen
                : u.upperOpen && p.image.upperOpen,
        }),
        first.image,
      )
      return { ok: true as const, X, g, xSet, ySet, pieces }
    } catch (e) {
      return { ok: false as const, X, g, error: (e as Error).message }
    }
    // params holds every value; listing them all keeps the memo honest.
  }, [
    v.base,
    v.map,
    v.mu,
    v.sigma,
    v.lowA,
    v.highB,
    v.rate,
    v.alpha,
    v.betaB,
    v.shape,
    v.gammaRate,
    v.slopeA,
    v.shiftB,
    v.T,
    v.p,
  ])

  const key = setup.ok
    ? `${v.base}|${v.map}|${intervalText(setup.xSet)}|${intervalText(setup.ySet)}`
    : `${v.base}|${v.map}|error`

  // g at points: the branch whose domain holds each x (NaN outside every branch).
  const forward = useCallback(
    (xs: number[]): number[] => {
      if (!setup.ok) return xs.map(() => Number.NaN)
      return xs.map((x) => {
        const piece = setup.pieces.find((p) => x >= p.part.lower && x <= p.part.upper)
        return piece ? item(piece.bijector.forward(x)) : Number.NaN
      })
    },
    [setup],
  )

  // Draws of X and their images g(xᵢ).
  const draws = useMemo(() => {
    if (!setup.ok) return null
    const xs = toFlat(setup.X.sample(keyFromPath(v.seed, 'change-of-variables'), [v.size]))
    return { xs, ys: forward(xs) }
  }, [setup, v.seed, v.size, forward])

  // Axis windows: supports with finite ends as limits, quantiles elsewhere (of X, and of the draws of Y).
  const windows = useMemo(() => {
    if (!setup.ok || !draws) return null
    const { X, xSet, ySet } = setup
    const x: Range = [
      Number.isFinite(xSet.lower) ? xSet.lower : item(X.ppf(0.001)),
      Number.isFinite(xSet.upper) ? xSet.upper : item(X.ppf(0.999)),
    ]
    const finite = draws.ys.filter(Number.isFinite)
    const y: Range = [
      Number.isFinite(ySet.lower) ? ySet.lower : quantile(finite, 0.002),
      Number.isFinite(ySet.upper) ? ySet.upper : quantile(finite, 0.99),
    ]
    return { x, y }
  }, [setup, draws])
  const xw = useHeldRange(windows?.x ?? [0, 1], `${key}|x`)
  const yw = useHeldRange(windows?.y ?? [0, 1], `${key}|y`)

  // p_Y(y) = Σ over branches whose image holds y of the transformed law's density there.
  const densityY = useCallback(
    (ys: number[], withJacobian: boolean): number[] => {
      if (!setup.ok) return ys.map(() => Number.NaN)
      const { X, pieces } = setup
      const total = ys.map(() => 0)
      for (const p of pieces) {
        const inside = ys.map((y) => y >= p.image.lower && y <= p.image.upper)
        const values = withJacobian ? toFlat(p.law.prob(ys)) : toFlat(X.prob(toFlat(p.bijector.inverse(ys))))
        values.forEach((d, i) => {
          if (inside[i]) total[i] = (total[i] ?? 0) + d
        })
      }
      return total
    },
    [setup],
  )

  // Curves on the windows. The output curve is evaluated on the images of an even grid in x and on an even grid in y,
  // so that it is resolved both where g squashes and where it stretches.
  const curves = useMemo(() => {
    if (!setup.ok || !draws) return null
    const xs = grid(xw[0], xw[1], 401)
    const pX = toFlat(setup.X.prob(xs)).map(gap)
    const gx = forward(xs).map(gap)
    const ys = [...gx.filter((y) => y >= yw[0] && y <= yw[1]), ...grid(yw[0], yw[1], 301)].sort((a, b) => a - b)
    const pY = densityY(ys, true).map(gap)
    const naive = densityY(ys, false).map(gap)
    const count = (vals: number[], [lo, hi]: Range) => {
      const c = new Array<number>(BINS).fill(0)
      for (const u of vals)
        if (u >= lo && u <= hi) {
          const k = Math.min(BINS - 1, Math.floor(((u - lo) / (hi - lo)) * BINS))
          c[k] = (c[k] ?? 0) + 1
        }
      return c.map((k) => (k * BINS) / (vals.length * (hi - lo)))
    }
    return {
      xs,
      pX,
      gx,
      ys,
      pY,
      naive,
      peakX: densityPeak(pX, count(draws.xs, xw)),
      peakY: densityPeak(pY, count(draws.ys, yw)),
    }
  }, [setup, xw, yw, draws, forward, densityY])
  const dX = useHeldRange([0, curves?.peakX ?? 1], `${key}|dx`)
  const dY = useHeldRange([0, curves?.peakY ?? 1], `${key}|dy`)

  // ∫ p_Y dy and ∫ p_X(g⁻¹(y)) dy over the whole image, by adaptive quadrature.
  const integrals = useMemo(() => {
    if (!setup.ok) return null
    const { ySet } = setup
    const run = (withJacobian: boolean) => {
      try {
        // A density can be infinite (or 0 · ∞) at a support end, which a node rounded onto the end would hit; single
        // points carry no area, so they count as 0.
        const f = (y: Value): Value =>
          tensor(densityY(toFlat(y), withJacobian).map((d) => (Number.isFinite(d) ? d : 0)))
        const r = quad(f, ySet.lower, ySet.upper, { limit: 400 })
        const value = item(r.value)
        if (!r.converged && !(Math.abs(value) < 1e6)) return '∞ (diverges)'
        return `${fmt(Number(value.toPrecision(4)))}${r.converged ? '' : ' (not converged)'}`
      } catch {
        return '—'
      }
    }
    return { withJacobian: run(true), without: run(false) }
  }, [setup, densityY])

  const x0 = setup.ok ? clamp(v.x0, Math.max(xw[0], setup.xSet.lower), Math.min(xw[1], setup.xSet.upper)) : 0

  // The point x₀, its image and the interval dx around it; the slope from autodiff, log |g′| from the bijector.
  const probe = useMemo(() => {
    if (!setup.ok || !curves) return null
    const lo = Math.max(xw[0], setup.xSet.lower)
    const hi = Math.min(xw[1], setup.xSet.upper)
    const half = (DX * (xw[1] - xw[0])) / 2
    const a = clamp(x0 - half, lo, hi - 2 * half)
    const b = a + 2 * half
    const piece = setup.pieces.find((p) => x0 >= p.part.lower && x0 <= p.part.upper)
    const one = (x: number) => forward([x])[0] ?? Number.NaN
    const y0 = one(x0)
    const slope = piece ? item(grad((x: Value) => piece.bijector.forward(x))(tensor(x0))) : Number.NaN
    const logJ = piece ? item(piece.bijector.forwardLogDetJacobian(x0)) : Number.NaN
    const band = grid(a, b, 16)
    const [yA, yB] = one(a) <= one(b) ? [one(a), one(b)] : [one(b), one(a)]
    const bandY = grid(yA, yB, 16)
    return {
      a,
      b,
      ya: one(a),
      yb: one(b),
      yA,
      yB,
      y0,
      slope,
      logJ,
      piece,
      band,
      bandG: forward(band),
      bandP: toFlat(setup.X.prob(band)).map(gap),
      bandY,
      bandPY: densityY(bandY, true).map(gap),
      pX0: item(setup.X.prob(x0)),
      pY0: densityY([y0], true)[0] ?? Number.NaN,
    }
  }, [setup, curves, xw, x0, forward, densityY])

  // Dragging y₀ on the output axis moves x₀ to its preimage on the branch x₀ is on.
  const setY0 = (y: number) => {
    const piece = probe?.piece
    if (!piece) return
    const yy = clamp(y, piece.image.lower, piece.image.upper)
    const x = item(piece.bijector.inverse(yy))
    if (Number.isFinite(x)) set({ x0: x })
  }

  const xhi = xw[1]
  const ylo = yw[0]
  const span = 0.12 * (xw[1] - xw[0])
  const buildMap = useCallback(
    (fig: Figure) =>
      !curves || !probe
        ? cartesian([], { figure: fig })
        : cartesian(
            [
              lines([
                {
                  name: 'guides',
                  x: [
                    probe.a,
                    probe.a,
                    Number.NaN,
                    probe.b,
                    probe.b,
                    Number.NaN,
                    probe.a,
                    xhi,
                    Number.NaN,
                    probe.b,
                    xhi,
                  ],
                  y: [
                    ylo,
                    probe.ya,
                    Number.NaN,
                    ylo,
                    probe.yb,
                    Number.NaN,
                    probe.ya,
                    probe.ya,
                    Number.NaN,
                    probe.yb,
                    probe.yb,
                  ],
                  colour: t.muted,
                  dash: 'dashed',
                  width: 1,
                },
                {
                  name: 'tangent',
                  x: [x0 - span, x0 + span],
                  y: [probe.y0 - probe.slope * span, probe.y0 + probe.slope * span],
                  colour: slot(t, 3),
                  dash: 'dashed',
                },
                { name: 'y = g(x)', x: curves.xs, y: curves.gx, colour: t.fg, width: 2 },
                { name: 'g over dx', x: probe.band, y: probe.bandG, colour: slot(t, 0), width: 4 },
              ]),
              points([{ name: '(x₀, y₀)', x: [x0], y: [probe.y0], colour: t.fg, size: 9 }]),
            ],
            { figure: fig, legend: false, x: { label: 'x', limits: xw }, y: { label: 'y = g(x)', limits: yw } },
          ),
    [curves, probe, x0, xw, yw, xhi, ylo, span, t],
  )
  const buildOutput = useCallback(
    (fig: Figure) =>
      !curves || !probe || !draws || !setup.ok
        ? cartesian([], { figure: fig })
        : cartesian(
            [
              ...supportLayers(t, setup.ySet, yw, 'y'),
              histogram(draws.ys, {
                bins: edgesFor(yw),
                weights: weightsFor(draws.ys.length, yw),
                horizontal: true,
                colour: slot(t, 1),
                opacity: 0.45,
                name: 'draws g(xᵢ)',
              }),
              lines(
                v.jacobian
                  ? [
                      { name: 'p_Y(y), with the Jacobian', x: curves.pY, y: curves.ys, colour: slot(t, 1), width: 2 },
                      {
                        name: 'p_X(g⁻¹(y)), without',
                        x: curves.naive,
                        y: curves.ys,
                        colour: slot(t, 2),
                        dash: 'dashed',
                      },
                    ]
                  : [
                      {
                        name: 'p_X(g⁻¹(y)), without the Jacobian',
                        x: curves.naive,
                        y: curves.ys,
                        colour: slot(t, 2),
                        width: 2,
                      },
                    ],
              ),
              lines([
                {
                  name: 'dy',
                  x: [0, dY[1], Number.NaN, 0, dY[1]],
                  y: [probe.yA, probe.yA, Number.NaN, probe.yB, probe.yB],
                  colour: t.muted,
                  dash: 'dashed',
                  width: 1,
                },
                { name: 'p_Y over dy', x: probe.bandPY, y: probe.bandY, colour: t.fg, width: 3 },
              ]),
              points([{ name: 'y₀', x: [gap(probe.pY0)], y: [probe.y0], colour: t.fg, size: 9 }]),
            ],
            { figure: fig, legend: false, x: { label: 'p_Y(y)', limits: dY }, y: { label: 'y', limits: yw } },
          ),
    [curves, probe, draws, setup, v.jacobian, yw, dY, t],
  )
  const buildInput = useCallback(
    (fig: Figure) =>
      !curves || !probe || !draws || !setup.ok
        ? cartesian([], { figure: fig })
        : cartesian(
            [
              ...supportLayers(t, setup.xSet, xw, 'x'),
              histogram(draws.xs, {
                bins: edgesFor(xw),
                weights: weightsFor(draws.xs.length, xw),
                colour: slot(t, 0),
                opacity: 0.45,
                name: 'draws xᵢ',
              }),
              lines([
                { name: 'p_X(x)', x: curves.xs, y: curves.pX, colour: slot(t, 0), width: 2 },
                { name: 'P(X in dx)', x: probe.band, y: probe.bandP, colour: slot(t, 0), area: 0.5, width: 0 },
              ]),
            ],
            { figure: fig, legend: false, x: { label: 'x', limits: xw }, y: { label: 'p_X(x)', limits: dX } },
          ),
    [curves, probe, draws, setup, xw, dX, t],
  )

  // Each selector's statement: the support of X, the map's domain and codomain.
  const X = setup.X
  const g = setup.g
  const xInterval = X ? intervalOf(X.support) : null
  const baseTex =
    X && xInterval
      ? String.raw`X \sim ${BASE_TEX[v.base](params)}, \; X \in ${intervalTex(xInterval)}`
      : String.raw`\text{invalid parameters}`
  const mapTex = g
    ? String.raw`${FORMULA[v.map]}, \quad g: ${intervalTex(g.domain)} \to ${intervalTex(g.codomain)}`
    : FORMULA[v.map]

  const lognormal =
    setup.ok && v.base === 'normal' && v.map === 'exp' && probe ? item(D.logNormal(v.mu, v.sigma).prob(probe.y0)) : null

  const readouts: ReadoutItem[] =
    setup.ok && probe && integrals
      ? [
          { label: 'support of X', value: intervalText(setup.xSet) },
          { label: 'support of Y = g(X)', value: intervalText(setup.ySet) },
          { label: 'g′(x₀) (autodiff)', value: fmt(probe.slope) },
          { label: 'log |g′(x₀)| (log-det-Jacobian)', value: fmt(probe.logJ) },
          { label: 'stretch Δy / Δx over dx', value: fmt((probe.yb - probe.ya) / (probe.b - probe.a)) },
          ...(lognormal !== null ? [{ label: 'LogNormal(μ, σ) density at y₀', value: fmt(lognormal) }] : []),
          { label: '∫ p_Y dy (with the Jacobian)', value: integrals.withJacobian },
          { label: '∫ p_X(g⁻¹(y)) dy (without)', value: integrals.without },
        ]
      : []

  const num = (label: string, k: keyof Params, min: number, max: number, step?: number) => (
    <NumberField
      key={k}
      label={label}
      value={params[k]}
      onChange={(value) => set({ [k]: value } as Partial<typeof v>)}
      min={min}
      max={max}
      {...(step === undefined ? {} : { step })}
    />
  )
  const baseFields: Record<BaseName, ReactNode> = {
    normal: [num('mean μ', 'mu', -2, 2), num('sd σ', 'sigma', 0.2, 2)],
    uniform: [num('low a', 'lowA', -2, 2), num('high b', 'highB', -1.5, 3)],
    exponential: [num('rate λ', 'rate', 0.2, 4)],
    beta: [num('α', 'alpha', 0.3, 6), num('β', 'betaB', 0.3, 6)],
    gamma: [num('shape k', 'shape', 0.5, 8), num('rate λ', 'gammaRate', 0.2, 4)],
  }
  const mapFields: Partial<Record<MapName, ReactNode>> = {
    affine: [num('slope a', 'slopeA', -3, 3), num('shift b', 'shiftB', -3, 3)],
    sigmoid: [num('temperature T', 'T', 0.2, 3)],
    power: [num('power p', 'p', -2, 3)],
  }

  return (
    <FigureFrame
      id="change-of-variables"
      width="fill"
      height="auto"
      title="Change of variables: a density pushed through a map"
      purpose="Pushing X through y = g(x) spreads the probability in dx over dy ≈ |g′(x)| dx, so p_Y(y) = p_X(x) / |g′(x)|: without that Jacobian factor the density misses the draws and does not integrate to 1."
      controls={
        <>
          <Select label="distribution of X" value={v.base} options={BASES} onChange={(base) => set({ base })} />
          {baseFields[v.base]}
          <Select label="map g" value={v.map} options={MAPS} onChange={(map) => set({ map })} />
          {mapFields[v.map]}
          <Toggle label="Jacobian scaling" value={v.jacobian} onChange={(jacobian) => set({ jacobian })} />
          <Select
            label="draws"
            value={v.size}
            options={[
              { value: 1000, label: '1 000' },
              { value: 5000, label: '5 000' },
              { value: 20000, label: '20 000' },
            ]}
            onChange={(size) => set({ size })}
          />
          <NumberField
            label="seed"
            value={v.seed}
            onChange={(seed) => set({ seed })}
            min={1}
            max={20}
            step={1}
            integer
          />
        </>
      }
      readouts={readouts}
      caption="X is drawn along the bottom (density and histogram), the map y = g(x) at the top, and Y = g(X) rotated on the right, sharing the y-axis of g. Drag x₀ on the top or bottom panel, or y₀ on the right panel: the interval dx around x₀ maps to an interval dy whose length is about |g′(x₀)| dx. With Jacobian scaling off, the right panel shows p_X(g⁻¹(y)) alone: it misses the histogram of the draws g(xᵢ), and its integral is not 1. Turn it on and the solid curve includes the factor and follows the histogram, with the unscaled curve kept dashed. For x² every y > 0 has two preimages ±√y and the density adds both terms. Supports are marked along each density axis. The axes hold while parameters move and refit when the input distribution, the map or a support changes."
    >
      <div className="flex flex-col gap-2">
        <div className="flex flex-wrap gap-x-6 text-base">
          <Equation display={false}>{baseTex}</Equation>
          <Equation display={false}>{mapTex}</Equation>
        </div>
        {setup.ok && probe ? (
          <Equation>
            {v.map === 'square'
              ? tex`p_Y(${live(probe.y0, { digits: 3 })}) = \sum_{x = \pm\sqrt{y}} \frac{p_X(x)}{|g'(x)|} = ${live(probe.pY0, { digits: 4, strong: true })}`
              : tex`p_Y(${live(probe.y0, { digits: 3 })}) = \frac{p_X(${live(x0, { digits: 3 })})}{|g'(${live(x0, { digits: 3 })})|} = \frac{${live(probe.pX0, { digits: 4 })}}{${live(Math.abs(probe.slope), { digits: 4 })}} = ${live(probe.pY0, { digits: 4, strong: true })}`}
          </Equation>
        ) : null}
        {!setup.ok ? (
          <div className="flex min-h-40 flex-col items-start justify-center gap-2 rounded-md border border-dashed p-4 text-sm">
            <div className="font-medium">This map cannot be applied to this input distribution.</div>
            <div className="text-muted-foreground">{setup.error}</div>
          </div>
        ) : (
          <div className="grid grid-cols-[minmax(0,2fr)_minmax(0,1fr)] gap-x-2">
            <ResponsiveChart
              aspect={1.5}
              narrowAspect={1.2}
              build={buildMap}
              overlay={
                <DraggableLine
                  axis="x"
                  value={x0}
                  onChange={(x) => set({ x0: x })}
                  min={xw[0]}
                  max={xw[1]}
                  label="x₀"
                />
              }
            />
            <ResponsiveChart
              aspect={0.75}
              narrowAspect={0.6}
              build={buildOutput}
              overlay={
                <DraggableLine axis="y" value={probe?.y0 ?? 0} onChange={setY0} min={yw[0]} max={yw[1]} label="y₀" />
              }
            />
            <ResponsiveChart
              aspect={2.25}
              narrowAspect={1.8}
              build={buildInput}
              overlay={
                <DraggableLine
                  axis="x"
                  value={x0}
                  onChange={(x) => set({ x0: x })}
                  min={xw[0]}
                  max={xw[1]}
                  label="x₀"
                />
              }
            />
            <div />
          </div>
        )}
      </div>
    </FigureFrame>
  )
}
