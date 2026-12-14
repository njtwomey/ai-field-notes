import { useCallback, useMemo } from 'react'
import palette from '@design/palette.json'
import { cartesian, heatmap, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, Toggle, useParams, useTokens, Choice } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { dirichlet, logisticNormal, multivariateNormal } from 'omai-engine/dists'
import { linspace as linspaceTensor, logSoftmax, softmax, sum, tensor, toFlat } from 'omai-engine/tensor'
import { MathText } from '@/components/content/MathText'

type View = 'simplex' | 'softmax'
const VIEWS: { value: View; label: string }[] = [
  { value: 'simplex', label: 'simplex $\\theta$' },
  { value: 'softmax', label: 'softmax basis $h$' },
]

const linspace = (a: number, b: number, n: number) => toFlat(linspaceTensor(a, b, n))
const N = 64
const SIMPLEX_AXIS = linspace(0.5 / N, 1 - 0.5 / N, N)
const SOFTMAX_AXIS = linspace(-6, 6, N)
// Integration grid for the total variation distance, in the softmax basis where both densities are smooth.
const TV_AXIS = linspace(-20, 20, 201)
const TV_CELL = (TV_AXIS[1] - TV_AXIS[0]) ** 2
const SIMPLEX_LIMITS: [number, number] = [0, 1]
const SOFTMAX_LIMITS: [number, number] = [-6, 6]
const EDGE_X = [0, 1]
const EDGE_Y = [1, 0]

/**
 * A grid in the softmax basis, rows y₂ and columns y₁: the points y = (h₁ − h₃, h₂ − h₃), their simplex images
 * θ = softmax(y₁, y₂, 0) and the log Jacobian Σ log θᵢ that turns a density over θ into one over y.
 */
function softmaxGrid(axis: number[]) {
  const ys = axis.flatMap((y2) => axis.map((y1) => [y1, y2]))
  const lifted = tensor(ys.map(([y1, y2]) => [y1, y2, 0]))
  return { ys, theta: softmax(lifted, -1), logJacobian: sum(logSoftmax(lifted, -1), -1) }
}
const SOFTMAX_GRID = softmaxGrid(SOFTMAX_AXIS)
const TV_GRID = softmaxGrid(TV_AXIS)
// Simplex cells (θ₁, θ₂, 1 − θ₁ − θ₂), rows θ₂ and columns θ₁; cells beyond the edge have θ₃ ≤ 0.
const SIMPLEX_CELLS = SIMPLEX_AXIS.flatMap((t2) => SIMPLEX_AXIS.map((t1) => [t1, t2, 1 - t1 - t2]))
const INSIDE = SIMPLEX_CELLS.map((c) => c[2] > 0)
const SIMPLEX_POINTS = tensor(SIMPLEX_CELLS.filter((_, i) => INSIDE[i]))

type Gauss2 = { m: [number, number]; c11: number; c12: number; c22: number }

/**
 * Laplace approximation in the softmax basis θ = softmax(h), with h constrained to sum to zero (MacKay 1998;
 * Hennig et al. 2012): mean log α − mean(log α), covariance P diag(1/α) P with P the centring matrix. ProdLDA keeps only
 * the diagonal. The 2-D coordinates y = (h₁ − h₃, h₂ − h₃) are Gaussian with covariance B Σ Bᵀ, B = [[1,0,−1],[0,1,−1]].
 */
function laplace(alpha: number[], diagonal: boolean) {
  const K = 3
  const logs = alpha.map(Math.log)
  const meanLog = logs.reduce((a, b) => a + b, 0) / K
  const mu = logs.map((l) => l - meanLog)
  const inv = alpha.map((a) => 1 / a)
  const s = inv.reduce((a, b) => a + b, 0)
  // Σ = P D P: Σᵢⱼ = δᵢⱼ/αᵢ − (1/αᵢ + 1/αⱼ)/K + Σₗ(1/αₗ)/K².
  const full = (i: number, j: number) => (i === j ? inv[i] : 0) - (inv[i] + inv[j]) / K + s / (K * K)
  const S = (i: number, j: number) => (diagonal && i !== j ? 0 : full(i, j))
  const cov = (a: [number, number, number], b: [number, number, number]) => {
    let t = 0
    for (let i = 0; i < K; i++) for (let j = 0; j < K; j++) t += a[i] * b[j] * S(i, j)
    return t
  }
  const b1: [number, number, number] = [1, 0, -1]
  const b2: [number, number, number] = [0, 1, -1]
  const g: Gauss2 = { m: [mu[0] - mu[2], mu[1] - mu[2]], c11: cov(b1, b1), c12: cov(b1, b2), c22: cov(b2, b2) }
  return { mu, diag: [0, 1, 2].map((i) => S(i, i)), g }
}

/** Rows of a flat row-major grid of side n. */
const rowsOf = (flat: ArrayLike<number>, n: number): number[][] =>
  Array.from({ length: n }, (_, r) => Array.from({ length: n }, (_, c) => flat[r * n + c]))

/** Laplace approximation of a three-topic Dirichlet by a logistic normal, on the simplex or in the softmax basis. */
export function LaplaceDirichlet() {
  const t = useTokens()
  const { values, set } = useParams({ a1: 2, a2: 1, a3: 1, view: 'simplex' as View, diagonal: true as boolean })
  const { a1, a2, a3, view, diagonal } = values

  const { dirichletZ, normalZ, range, tv, mu, diag } = useMemo(() => {
    const alpha = [a1, a2, a3]
    const { mu, diag, g } = laplace(alpha, diagonal)
    const covariance = {
      covariance: [
        [g.c11, g.c12],
        [g.c12, g.c22],
      ],
    }
    const dir = dirichlet(alpha)
    const gauss = multivariateNormal(g.m, covariance)
    // Densities in the softmax basis: the Dirichlet picks up the Jacobian θ₁θ₂θ₃, so its exponents are α, not α − 1.
    const inSoftmaxBasis = (grid: ReturnType<typeof softmaxGrid>) => {
      const logDir = toFlat(dir.logProb(grid.theta))
      const logJac = toFlat(grid.logJacobian)
      const logGauss = toFlat(gauss.logProb(grid.ys))
      return { dir: logDir.map((l, i) => Math.exp(l + logJac[i])), normal: logGauss.map(Math.exp) }
    }
    let dirichletZ: number[][]
    let normalZ: number[][]
    if (view === 'softmax') {
      const d = inSoftmaxBasis(SOFTMAX_GRID)
      dirichletZ = rowsOf(d.dir, N)
      normalZ = rowsOf(d.normal, N)
    } else {
      // Densities over (θ₁, θ₂): the logistic normal is the Gaussian of y = log(θ₁:₂ / θ₃) pushed onto the simplex.
      const logDir = toFlat(dir.logProb(SIMPLEX_POINTS))
      const logLn = toFlat(logisticNormal(g.m, covariance).logProb(SIMPLEX_POINTS))
      const fill = (inside: number[]) => {
        let k = 0
        return INSIDE.map((ok) => (ok ? Math.exp(inside[k++]) : 0))
      }
      dirichletZ = rowsOf(fill(logDir), N)
      normalZ = rowsOf(fill(logLn), N)
    }
    // Share one colour scale, capped at the 98th percentile: Dirichlet densities with α < 1 are infinite at the corners.
    const values = [...dirichletZ.flat(), ...normalZ.flat()].filter((v) => v > 0).sort((p, q) => p - q)
    const hi = values[Math.floor(0.98 * (values.length - 1))] ?? 1
    const both = inSoftmaxBasis(TV_GRID)
    let tv = 0
    for (let i = 0; i < both.dir.length; i++) tv += Math.abs(both.dir[i] - both.normal[i])
    return { dirichletZ, normalZ, range: [0, hi] as [number, number], tv: 0.5 * tv * TV_CELL, mu, diag }
  }, [a1, a2, a3, view, diagonal])

  const axis = view === 'simplex' ? SIMPLEX_AXIS : SOFTMAX_AXIS
  const limits = view === 'simplex' ? SIMPLEX_LIMITS : SOFTMAX_LIMITS
  const xLabel = view === 'simplex' ? '$\\theta_1$' : '$h_1 - h_3$'
  const yLabel = view === 'simplex' ? '$\\theta_2$' : '$h_2 - h_3$'
  const fmt = (xs: number[]) => `(${xs.map((x) => formatNumber(x)).join(', ')})`

  const dirichletLayer = useMemo(
    () => heatmap(dirichletZ, { x: axis, y: axis, ramp: palette.sequential, range, label: 'density' }),
    [dirichletZ, axis, range],
  )
  const normalLayer = useMemo(
    () => heatmap(normalZ, { x: axis, y: axis, ramp: palette.sequential, range, label: 'density' }),
    [normalZ, axis, range],
  )
  const panel = useCallback(
    (surface: ReturnType<typeof heatmap>) => (fig: Figure) =>
      cartesian(
        [
          surface,
          ...(view === 'simplex' ? [lines([{ name: 'simplex edge', x: EDGE_X, y: EDGE_Y, colour: t.fg }])] : []),
        ],
        { figure: fig, aspect: 'equal', x: { label: xLabel, limits }, y: { label: yLabel, limits } },
      ),
    [view, t, xLabel, yLabel, limits],
  )
  const buildDirichlet = useMemo(() => panel(dirichletLayer), [panel, dirichletLayer])
  const buildNormal = useMemo(() => panel(normalLayer), [panel, normalLayer])

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="The Laplace approximation of a Dirichlet"
      controls={
        <>
          <NumberField label="$\alpha_1$" value={a1} onChange={(v) => set({ a1: v })} min={0.3} max={10} step={0.1} />
          <NumberField label="$\alpha_2$" value={a2} onChange={(v) => set({ a2: v })} min={0.3} max={10} step={0.1} />
          <NumberField label="$\alpha_3$" value={a3} onChange={(v) => set({ a3: v })} min={0.3} max={10} step={0.1} />
          <Choice label="coordinates" value={view} options={VIEWS} onChange={(v) => set({ view: v })} />
          <Toggle label="diagonal covariance (ProdLDA)" value={diagonal} onChange={(v) => set({ diagonal: v })} />
        </>
      }
      caption={
        <MathText text="Left: the density of $\Dir(\alphavec)$ for three topics. Right: its Laplace approximation, a logistic normal whose Gaussian lives in the softmax basis $\thetavec = \operatorname{softmax}(\hvec)$. On the simplex, $\theta_3 = 1 - \theta_1 - \theta_2$ and the blank triangle beyond the edge is outside the simplex. In the softmax basis the Dirichlet is always unimodal, which is why the approximation is taken there. With the diagonal switched off, the covariance is the full $\Pmat\,\diag(1/\alphavec)\,\Pmat$; ProdLDA keeps only its diagonal. Colours share one scale, capped at the 98th percentile." />
      }
      readouts={[
        { label: '$\\mu_0$', value: fmt(mu) },
        { label: 'diag $\\Sigma_0$', value: fmt(diag) },
        { label: 'total variation distance', value: formatNumber(tv) },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
        <div className="min-w-0">
          <p className="mb-1 text-center text-xs text-muted-foreground">Dirichlet</p>
          <ResponsiveChart square build={buildDirichlet} />
        </div>
        <div className="min-w-0">
          <p className="mb-1 text-center text-xs text-muted-foreground">Laplace approximation (logistic normal)</p>
          <ResponsiveChart square build={buildNormal} />
        </div>
      </div>
    </FigureFrame>
  )
}
