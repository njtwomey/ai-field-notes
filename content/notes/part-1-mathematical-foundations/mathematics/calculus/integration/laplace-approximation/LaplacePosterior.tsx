import { useCallback, useMemo, useState } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import { type Figure, niceRange, type Range, unionRange } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { beta as betaDistribution, normal } from 'omai-engine/dists'
import { erfc, lbeta } from 'omai-engine/numerics/special'
import { item, linspace, toFlat } from 'omai-engine/tensor'

const GRID = toFlat(linspace(0.0005, 0.9995, 600))
const logBeta = (a: number, b: number) => item(lbeta(a, b))

/** An axis range that grows to cover each new fit of the data and never shrinks, so the axis holds still. */
function useHeldRange(fit: Range): Range {
  const [held, setHeld] = useState<Range>(fit)
  const next = unionRange([held, fit]) ?? fit
  if (next[0] !== held[0] || next[1] !== held[1]) setHeld(next)
  return next
}

/**
 * A coin's exact beta posterior against its Laplace approximation, a Gaussian at the MAP estimate with variance equal to
 * the inverse curvature of the negative log posterior there.
 */
export function LaplacePosterior() {
  const tokens = useTokens()
  const { values: state, set } = useParams({ heads: 7, tails: 3, alpha: 1, beta: 1 })

  const r = useMemo(() => {
    const a = state.alpha + state.heads
    const b = state.beta + state.tails
    const exact = toFlat(betaDistribution(a, b).prob(GRID))
    const mean = a / (a + b)
    const sd = Math.sqrt((a * b) / ((a + b) ** 2 * (a + b + 1)))
    // The mode is interior only when both exponents are positive; otherwise the maximum sits on the boundary.
    if (a <= 1 || b <= 1) return { exact, mean, sd, laplace: null }
    const mode = (a - 1) / (a + b - 2)
    const curvature = (a - 1) / mode ** 2 + (b - 1) / (1 - mode) ** 2
    const lsd = 1 / Math.sqrt(curvature)
    const gauss = toFlat(normal(mode, lsd).prob(GRID))
    // Evidence p(D) = B(a, b) / B(α, β), exactly and by Laplace: ℓ(mode) + ½ log(2π σ²) − log B(α, β).
    const logEvidence = logBeta(a, b) - logBeta(state.alpha, state.beta)
    const logLaplace =
      (a - 1) * Math.log(mode) +
      (b - 1) * Math.log1p(-mode) +
      0.5 * Math.log(2 * Math.PI * lsd * lsd) -
      logBeta(state.alpha, state.beta)
    const massOutside = 0.5 * (item(erfc(mode / (lsd * Math.SQRT2))) + item(erfc((1 - mode) / (lsd * Math.SQRT2))))
    return { exact, mean, sd, laplace: { gauss, mode, lsd, ratio: Math.exp(logLaplace - logEvidence), massOutside } }
  }, [state.heads, state.tails, state.alpha, state.beta])

  // The density axis starts at 0 and its top grows to cover every posterior shown.
  const top = Math.max(...r.exact, ...(r.laplace?.gauss ?? []))
  const yRange = useHeldRange(niceRange([0, Number.isFinite(top) && top > 0 ? top * 1.04 : 1]))
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'exact posterior', x: GRID, y: r.exact, colour: tokens.tab0, area: true },
            ...(r.laplace
              ? [
                  {
                    name: 'Laplace approximation',
                    x: GRID,
                    y: r.laplace.gauss,
                    colour: tokens.tab1,
                    dash: 'dashed' as const,
                  },
                ]
              : []),
          ]),
        ],
        { figure: fig, x: { label: 'θ', limits: [0, 1] }, y: { label: 'density', limits: yRange } },
      ),
    [r, yRange, tokens],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Exact posterior and its Laplace approximation"
      caption="A coin's bias θ after the given heads and tails, under a beta prior. The shaded curve is the exact beta posterior; the dashed curve is the Gaussian at its mode with variance from the curvature there. With few flips near 0 or 1 the posterior is skewed and the Gaussian spills outside [0, 1]; as the flips grow the two curves merge and the evidence ratio approaches 1. With no heads or no tails and a flat prior, the mode is on the boundary and there is no Laplace approximation."
      controls={
        <>
          <NumberField
            label="heads"
            value={state.heads}
            onChange={(v) => set({ heads: v })}
            min={0}
            max={200}
            step={1}
            integer
          />
          <NumberField
            label="tails"
            value={state.tails}
            onChange={(v) => set({ tails: v })}
            min={0}
            max={200}
            step={1}
            integer
          />
          <NumberField
            label="prior α"
            value={state.alpha}
            onChange={(v) => set({ alpha: v })}
            min={0.5}
            max={10}
            step={0.5}
          />
          <NumberField
            label="prior β"
            value={state.beta}
            onChange={(v) => set({ beta: v })}
            min={0.5}
            max={10}
            step={0.5}
          />
        </>
      }
      readouts={[
        { label: 'exact mean, sd', value: `${formatNumber(r.mean)}, ${formatNumber(r.sd)}` },
        {
          label: 'Laplace mean, sd',
          value: r.laplace ? `${formatNumber(r.laplace.mode)}, ${formatNumber(r.laplace.lsd)}` : 'mode on boundary',
        },
        { label: 'evidence, Laplace / exact', value: r.laplace ? formatNumber(r.laplace.ratio) : '—' },
        {
          label: 'Laplace mass outside [0, 1]',
          value: r.laplace ? `${(100 * r.laplace.massOutside).toFixed(2)}%` : '—',
        },
      ]}
    >
      <ResponsiveChart aspect={2} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}
