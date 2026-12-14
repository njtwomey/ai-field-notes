import { useCallback, useMemo } from 'react'
import { cartesian, lines, points, columns } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  FigureFrame,
  NumberField,
  ResponsiveChart,
  useParams,
  useTokens,
  useHeldRange,
  Choice,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { fitRange } from 'omai-render/figure'
import { normal } from 'omai-engine/dists'
import { julierSigmaPoints, unscentedTransform } from 'omai-engine/dynamics/filtering'
import { asTensor, toFlat } from 'omai-engine/tensor'

type Fn = 'sin' | 'square' | 'exp'

const FUNCTIONS: Record<Fn, { g: (z: number) => number; dg: (z: number) => number; label: string }> = {
  sin: { g: Math.sin, dg: Math.cos, label: '$g(z) = \\sin z$' },
  square: { g: (z) => z * z, dg: (z) => 2 * z, label: '$g(z) = z^2$' },
  exp: { g: Math.exp, dg: Math.exp, label: '$g(z) = \\exp z$' },
}
const FN_OPTIONS: { value: Fn; label: string }[] = [
  { value: 'sin', label: '$\\sin z$' },
  { value: 'square', label: '$z^2$' },
  { value: 'exp', label: '$\\exp z$' },
]

const GRID = 4001
const BINS = 60
/** Julier's sigma points with κ = 2 in one dimension: μ and μ ± √3 σ, weights 2/3, 1/6, 1/6. */
const SIGMA = julierSigmaPoints(1, 2)

type Moments = { mean: number; variance: number }
const density = (ys: number[], m: number, v: number) => Array.from(toFlat(normal(m, Math.sqrt(v)).prob(ys)))

/**
 * Push z ~ N(μ, σ²) through g three ways: exactly (a fine grid over μ ± 6σ, weighted by the density), by linearising at
 * μ (the extended Kalman filter), and by the unscented transform with κ = 2.
 */
export function UnscentedTransform() {
  const t = useTokens()
  const { values, set } = useParams({ fn: 'sin' as Fn, mu: Math.PI / 2, sigma: 1 })

  const r = useMemo(() => {
    const { g, dg } = FUNCTIONS[values.fn]
    const m = values.mu
    const s = values.sigma
    // Exact moments and density of y = g(z), from a grid over z weighted by the normal density.
    const zs = Array.from({ length: GRID }, (_, i) => m + s * (-6 + (12 * i) / (GRID - 1)))
    const weights = density(zs, m, s * s)
    const total = weights.reduce((a, b) => a + b, 0)
    const ys = zs.map(g)
    const mean = ys.reduce((a, y, i) => a + weights[i] * y, 0) / total
    const variance = ys.reduce((a, y, i) => a + weights[i] * (y - mean) ** 2, 0) / total
    // Histogram over the range of g on μ ± 3.5σ, which holds all but 0.05% of the mass.
    const inner = ys.filter((_, i) => Math.abs(zs[i] - m) <= 3.5 * s)
    const lo = Math.min(...inner)
    const hi = Math.max(...inner)
    const width = (hi - lo) / BINS || 1
    const mass = new Array<number>(BINS).fill(0)
    ys.forEach((y, i) => {
      const b = Math.floor((y - lo) / width)
      if (b >= 0 && b < BINS) mass[b] += weights[i] / total
    })
    const centres = mass.map((_, b) => lo + (b + 0.5) * width)

    const ekf: Moments = { mean: g(m), variance: dg(m) ** 2 * s * s }
    const sigmas = toFlat(SIGMA.points(asTensor([m]), asTensor([[s * s]])))
    const pts = Array.from(sigmas)
    const images = pts.map(g)
    const transformed = unscentedTransform(
      images.map((y) => [y]),
      SIGMA.wm,
      SIGMA.wc,
    )
    const ut: Moments = { mean: toFlat(transformed.x)[0], variance: toFlat(transformed.P)[0] }
    return {
      g,
      dg,
      exact: { mean, variance },
      centres,
      density: mass.map((p) => p / width),
      width,
      lo,
      hi,
      ekf,
      ut,
      points: pts,
      images,
    }
  }, [values.fn, values.mu, values.sigma])

  const m = values.mu
  const s = values.sigma
  const zAxis = useMemo(() => Array.from({ length: 201 }, (_, i) => m - 3.5 * s + (7 * s * i) / 200), [m, s])
  const gz = useMemo(() => zAxis.map(r.g), [zAxis, r])
  const zRange = useHeldRange(fitRange(zAxis, [0, 1], 0.04))
  const gRange = useHeldRange(fitRange([...gz, ...r.images], [0, 1], 0.04))

  const buildTop = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: FUNCTIONS[values.fn].label, x: zAxis, y: gz, colour: t.fg },
            {
              name: 'tangent at $\\mu$ (EKF)',
              x: zAxis,
              y: zAxis.map((z) => r.g(m) + r.dg(m) * (z - m)),
              colour: t.tab0,
              dash: 'dashed',
            },
          ]),
          points([{ name: 'sigma points (UKF)', x: r.points, y: r.images, colour: t.tab1, size: 9 }]),
        ],
        { figure: fig, x: { label: '$z$', limits: zRange }, y: { label: '$g(z)$', limits: gRange } },
      ),
    [values.fn, zAxis, gz, r, m, t, zRange, gRange],
  )

  const span = r.hi - r.lo || 1
  const ys = useMemo(
    () => Array.from({ length: 301 }, (_, i) => r.lo - 0.15 * span + (1.3 * span * i) / 300),
    [r, span],
  )
  const peak = Math.max(...r.density)
  // Cap the density axis at the exact density's scale, so a near-degenerate linearised Gaussian does not flatten the rest.
  const yMax = 1.4 * Math.max(peak, 1 / Math.sqrt(2 * Math.PI * Math.max(r.exact.variance, 1e-9)))
  const yRange = useHeldRange(fitRange(ys, [0, 1], 0.04))

  const buildBottom = useCallback(
    (fig: Figure) => {
      const curve = (name: string, est: Moments, colour: string) =>
        est.variance < 1e-9
          ? // A zero-variance estimate is a point mass: draw it as a vertical line at its mean.
            { name, x: [est.mean, est.mean], y: [0, peak * 1.2], colour }
          : { name, x: ys, y: density(ys, est.mean, est.variance), colour }
      return cartesian(
        [
          columns([
            {
              name: 'true density of $y$',
              x: r.centres,
              height: r.density,
              width: r.width,
              colour: t.muted,
              opacity: 0.6,
            },
          ]),
          lines([
            curve('linearised (EKF)', r.ekf, t.tab0),
            curve('unscented (UKF)', r.ut, t.tab1),
            curve('Gaussian with the true moments', r.exact, t.tab2),
          ]),
        ],
        { figure: fig, x: { label: '$y$', limits: yRange }, y: { label: 'density', limits: [0, yMax] } },
      )
    },
    [r, ys, peak, yMax, t, yRange],
  )

  const fmt = (est: Moments) =>
    `${formatNumber(est.mean)}, ${formatNumber(est.variance < 1e-12 ? 0 : Math.sqrt(est.variance))}`

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="A Gaussian through a nonlinearity"
      controls={
        <>
          <Choice label="function" value={values.fn} options={FN_OPTIONS} onChange={(v) => set({ fn: v })} />
          <NumberField
            label="input mean $\mu$"
            value={values.mu}
            onChange={(v) => set({ mu: v })}
            min={-2}
            max={2}
            step={0.05}
          />
          <NumberField
            label="input sd $\sigma$"
            value={values.sigma}
            onChange={(v) => set({ sigma: v })}
            min={0.05}
            max={1.5}
            step={0.05}
          />
        </>
      }
      readouts={[
        { label: 'mean, sd of y: exact', value: fmt(r.exact) },
        { label: 'linearised', value: fmt(r.ekf) },
        { label: 'unscented', value: fmt(r.ut) },
      ]}
      caption="Top: the function $g$ (ink), its tangent at the input mean (dashed blue, what the extended Kalman filter uses) and the three sigma points of the unscented transform (orange). Bottom: the exact distribution of $y = g(z)$ for $z \sim \mathcal{N}(\mu, \sigma^2)$ (grey bars), with three Gaussian approximations. At $\mu = \pi/2$ the sine has zero slope, so linearisation reports no uncertainty at all, while the sigma points see the curvature. For $g(z) = z^2$ the unscented transform is exact."
    >
      <div className="space-y-4">
        <ResponsiveChart aspect={720 / 240} narrowAspect={1.8} build={buildTop} />
        <ResponsiveChart aspect={720 / 240} narrowAspect={1.8} build={buildBottom} />
      </div>
    </FigureFrame>
  )
}
