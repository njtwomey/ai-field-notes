import { useCallback, useMemo } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { posteriorPredictive, priorPosterior } from 'omai-engine/linear'
import { Generator } from 'omai-engine/random'
import { item, linspace, toFlat } from 'omai-engine/tensor'

const GRID = toFlat(linspace(-5, 5, 201))
const X_RANGE: [number, number] = [-5, 5]
const S_RANGE: [number, number] = [-4, 4]
/** Basis centres cover a wider interval than the plot, so the edges of the plot are not starved of bumps. */
const LO = -8
const HI = 8
const MAX_M = 80
const NORMALS = (() => {
  const g = new Generator(21)
  return Array.from({ length: 3 }, () => Array.from({ length: MAX_M }, () => item(g.normal([]))))
})()

/**
 * Bayesian linear regression on M Gaussian bumps of width λ, with weight variance proportional to the bump spacing Δ.
 * As M grows its covariance tends to the squared exponential kernel √π λ exp(−(x − x′)²/4λ²).
 */
export function BasisToKernel() {
  const t = useTokens()
  const { values: state, set } = useParams({ m: 8, lambda: 0.7 })

  const r = useMemo(() => {
    const centres = toFlat(linspace(LO, HI, state.m))
    const delta = (HI - LO) / (state.m - 1)
    const bump = (x: number, c: number) => Math.exp(-((x - c) ** 2) / (2 * state.lambda ** 2))
    const feats = GRID.map((x) => centres.map((c) => bump(x, c)))
    // The prior over the weights, N(0, Δ I): Bayesian linear regression before any data, with precision α = 1/Δ.
    const prior = priorPosterior(state.m, { alpha: 1 / delta, beta: 1 })
    const sd = prior.covariance.map((row, i) => Math.sqrt(row[i]))
    const draws = NORMALS.map((z) => feats.map((f) => f.reduce((s, v, i) => s + v * sd[i] * z[i], 0)))
    const at0 = centres.map((c) => bump(0, c))
    const kFinite = feats.map((f) =>
      f.reduce((s, v, i) => s + v * prior.covariance[i].reduce((t, cij, j) => t + cij * at0[j], 0), 0),
    )
    // The noise-free predictive variance (β = ∞) is the variance of f(x) itself.
    const varFinite = posteriorPredictive(prior, feats, Infinity).variance
    const amp = Math.sqrt(Math.PI) * state.lambda
    const kLimit = GRID.map((x) => amp * Math.exp(-(x * x) / (4 * state.lambda ** 2)))
    const spread = Math.max(...varFinite) - Math.min(...varFinite)
    const top = Math.max(...kFinite, ...varFinite, ...kLimit)
    return { draws, kFinite, varFinite, kLimit, amp, spread, delta, top }
  }, [state.m, state.lambda])

  const buildSamples = useCallback(
    (fig: Figure) => {
      const slots = [t.tab0, t.tab1, t.tab2]
      return cartesian([lines(r.draws.map((d, i) => ({ name: `sample ${i + 1}`, x: GRID, y: d, colour: slots[i] })))], {
        figure: fig,
        x: { label: 'x', limits: X_RANGE },
        y: { label: 'f(x)', limits: S_RANGE },
      })
    },
    [r, t],
  )
  const buildKernels = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'limit: SE kernel k(0, x)', x: GRID, y: r.kLimit, colour: t.tab2, dash: 'dashed' },
            { name: 'M bumps: k(0, x)', x: GRID, y: r.kFinite, colour: t.tab0 },
            { name: 'M bumps: variance k(x, x)', x: GRID, y: r.varFinite, colour: t.tab1 },
          ]),
        ],
        // The lower end is fixed at 0, as in the original; the top follows the curves.
        { figure: fig, x: { label: 'x', limits: X_RANGE }, y: { label: 'covariance', limits: [0, r.top * 1.05] } },
      ),
    [r, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="From basis functions to a kernel"
      caption="Left: three prior draws of a linear model $f(x) = \sum_m w_m \phi_m(x)$ on $M$ Gaussian bumps of width $\lambda$, centred evenly on $[-8, 8]$, with weights $w_m \sim \Gauss(0, \Delta)$ for spacing $\Delta$. Right: the model's covariance $k(0, x) = \sum_m \Delta \phi_m(0) \phi_m(x)$ and its variance $k(x, x)$, against the squared exponential limit. With few, widely spaced bumps the prior is lumpy: the variance rises and falls between centres, so the model is not stationary. When the spacing falls below about $\lambda$, the covariance matches the squared exponential kernel with length-scale $\sqrt{2} \lambda$, and the linear model is a Gaussian process with that kernel."
      controls={
        <>
          <NumberField
            label="basis functions M"
            value={state.m}
            onChange={(m) => set({ m })}
            min={2}
            max={MAX_M}
            step={1}
            integer
          />
          <NumberField
            label="bump width λ"
            value={state.lambda}
            onChange={(lambda) => set({ lambda })}
            min={0.3}
            max={1.5}
            step={0.05}
          />
        </>
      }
      readouts={[
        { label: 'spacing Δ / width λ', value: formatNumber(r.delta / state.lambda) },
        { label: 'variance ripple (max − min)', value: formatNumber(r.spread) },
        { label: 'limit variance √π λ', value: formatNumber(r.amp) },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" aspect={360 / 320} build={buildSamples} />
        <ResponsiveChart className="min-w-0" aspect={360 / 320} build={buildKernels} />
      </div>
    </FigureFrame>
  )
}
