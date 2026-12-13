import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens, Choice } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { svd } from 'omai-engine/numerics/linalg'
import {
  newtonSchulzCubic,
  newtonSchulzOrthogonalise,
  newtonSchulzQuintic,
  type NewtonSchulzCoefficients,
} from 'omai-engine/optim'
import { toFlat } from 'omai-engine/tensor'
import { withSpectrum } from '../_shared/matrix-optimisers'

type Rule = 'quintic' | 'cubic'
const SIGMA = Array.from({ length: 201 }, (_, i) => i / 200)
/** The odd polynomial p(σ) = aσ + bσ³ + cσ⁵ that one iteration applies to every singular value. */
const nsPolynomial = (sigma: number, [a, b, c]: NewtonSchulzCoefficients): number =>
  a * sigma + b * sigma ** 3 + c * sigma ** 5
const singularValues = (m: ReturnType<typeof withSpectrum>) => Array.from(toFlat(svd(m).s), Number)

/** Newton–Schulz orthogonalisation as a polynomial applied to every singular value. */
export function NewtonSchulz() {
  const t = useTokens()
  const { values, set } = useParams({ rule: 'quintic' as Rule, iterations: 5, rows: 16, cols: 8, spread: 100, seed: 1 })
  const { rule, iterations, rows, cols, spread, seed } = values
  const coefficients = rule === 'quintic' ? newtonSchulzQuintic : newtonSchulzCubic

  // A matrix with min(rows, cols) singular values spaced geometrically from 1 down to 1/spread.
  const matrix = useMemo(() => {
    const r = Math.min(rows, cols)
    const singular = Array.from({ length: r }, (_, i) => spread ** (-i / Math.max(1, r - 1)))
    return withSpectrum(rows, cols, singular, seed, 3)
  }, [rows, cols, spread, seed])

  // Singular values after each iteration, from the engine's SVD of the iterated matrix.
  const history = useMemo(
    () =>
      Array.from({ length: iterations + 1 }, (_, k) =>
        singularValues(newtonSchulzOrthogonalise(matrix, k, coefficients)),
      ),
    [matrix, iterations, coefficients],
  )
  const start = history[0] ?? []
  const end = history[iterations] ?? []

  const curve = useMemo(() => {
    let y = SIGMA
    for (let k = 0; k < iterations; k++) y = y.map((s) => nsPolynomial(s, coefficients))
    return y
  }, [iterations, coefficients])

  const buildMap = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: '$\\sigma = 1$', x: [0, 1], y: [1, 1], colour: t.muted, dash: 'dashed' },
            { name: `$p$ applied ${iterations} times`, x: SIGMA, y: curve, colour: t.tab0 },
          ]),
          points([
            {
              name: 'singular values of the iterated matrix',
              x: start,
              y: end,
              colour: t.fg,
              symbol: 'diamond',
              size: 8,
            },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'singular value after Frobenius normalisation', limits: [0, 1] },
          y: { label: 'singular value after the iterations', limits: [0, 1.4] },
        },
      ),
    [curve, start, end, iterations, t],
  )

  const buildHistory = useCallback(
    (fig: Figure) => {
      const ks = history.map((_, k) => k)
      return cartesian(
        [
          lines([
            { name: '$\\sigma = 1$', x: [0, Math.max(1, iterations)], y: [1, 1], colour: t.muted, dash: 'dashed' },
            ...start.map((_, i) => ({
              ...(i === 0 ? { name: 'each singular value' } : {}),
              x: ks,
              y: history.map((h) => h[i] ?? 0),
              colour: t.tab1,
              width: 1,
            })),
          ]),
        ],
        {
          figure: fig,
          x: { label: 'iteration $k$', limits: [0, Math.max(1, iterations)] },
          y: { label: 'singular value', limits: [0, 1.4] },
        },
      )
    },
    [history, start, iterations, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Newton–Schulz iteration on the singular values"
      caption="Left: the polynomial $p$ applied $k$ times (blue) to a singular value $\sigma$ of the normalised matrix, and the singular values of a random matrix before and after $k$ matrix iterations (ink diamonds), computed by a singular value decomposition of the iterated matrix. The diamonds lie on the curve because each iteration $X \leftarrow aX + b(XX^\top)X + c(XX^\top)^2 X$ keeps the singular vectors and maps every singular value through $p(\sigma) = a\sigma + b\sigma^3 + c\sigma^5$. Right: each singular value over the iterations. The quintic $(3.4445, -4.775, 2.0315)$ lifts small singular values quickly and leaves them oscillating in about $[0.7, 1.2]$; the cubic $(1.5, -0.5, 0)$ converges to exactly 1 but needs many iterations for small ones. The spread sets the ratio of the largest to the smallest singular value."
      controls={
        <>
          <Choice
            label="polynomial"
            value={rule}
            options={[
              { value: 'quintic', label: 'quintic (Muon)' },
              { value: 'cubic', label: 'cubic (classical)' },
            ]}
            onChange={(v) => set({ rule: v as Rule })}
          />
          <NumberField
            label="iterations $k$"
            value={iterations}
            onChange={(v) => set({ iterations: v })}
            min={0}
            max={20}
            integer
            ladder={[1, 3, 5, 10]}
          />
          <NumberField
            label="rows"
            value={rows}
            onChange={(v) => set({ rows: v })}
            min={2}
            max={64}
            integer
            ladder={[4, 8, 16, 32]}
          />
          <NumberField
            label="columns"
            value={cols}
            onChange={(v) => set({ cols: v })}
            min={2}
            max={64}
            integer
            ladder={[4, 8, 16, 32]}
          />
          <NumberField
            label="spread $\sigma_{\max} / \sigma_{\min}$"
            value={spread}
            onChange={(v) => set({ spread: v })}
            min={1}
            max={1e6}
            log
            ladder={[10, 100, 1000, 1e4]}
          />
          <NumberField label="seed" value={seed} onChange={(v) => set({ seed: v })} min={0} max={999} integer />
        </>
      }
      readouts={[
        { label: 'smallest after', value: formatNumber(Math.min(...end)) },
        { label: 'largest after', value: formatNumber(Math.max(...end)) },
        { label: 'smallest before (normalised)', value: formatNumber(Math.min(...start)) },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" aspect={4 / 3} build={buildMap} />
        <ResponsiveChart className="min-w-0" aspect={4 / 3} build={buildHistory} />
      </div>
    </FigureFrame>
  )
}
