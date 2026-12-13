import { useCallback, useMemo } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens, useHeldRange } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { fitRange } from 'omai-render/figure'
import { keyFromPath } from 'omai-engine/random'
import { acf, garchSimulate } from 'omai-engine/timeseries'

const T = 1000
const BURN_IN = 200
const MAX_LAG = 30
const LAGS = Array.from({ length: MAX_LAG }, (_, i) => i + 1)
const TIME = Array.from({ length: T }, (_, i) => i + 1)

/**
 * A GARCH(1,1) path with variance targeting (ω = 1 − α − β, so the unconditional variance is 1), with the burn-in
 * dropped. The engine simulates the returns from a start at the unconditional variance; the conditional variances
 * σ_t² = ω + α r_{t−1}² + β σ_{t−1}² are rebuilt from them along the same recursion and start.
 */
function simulate(alpha: number, beta: number, seed: number) {
  const omega = 1 - alpha - beta
  const all = garchSimulate(
    keyFromPath(0, seed),
    T + BURN_IN,
    { mean: 'zero', p: 1, q: 1 },
    { mu: 0, omega, alpha: [alpha], gamma: [], beta: [beta] },
    0,
  )
  const s2: number[] = []
  let prevR2 = 1
  let prevS2 = 1
  for (const x of all) {
    const v = omega + alpha * prevR2 + beta * prevS2
    s2.push(v)
    prevR2 = x * x
    prevS2 = v
  }
  return { r: all.slice(BURN_IN), s2: s2.slice(BURN_IN) }
}

export function GarchSimulator() {
  const t = useTokens()
  const { values, set } = useParams({ persistence: 0.95, alphaParam: 0.1, seed: 3 })

  // alpha cannot exceed the persistence, since beta = persistence - alpha must stay non-negative.
  const alpha = Math.min(values.alphaParam, values.persistence)
  const beta = values.persistence - alpha
  const omega = 1 - values.persistence

  const sim = useMemo(() => {
    const { r, s2 } = simulate(alpha, beta, values.seed)
    const r2 = r.map((v) => v * v)
    const m2 = r2.reduce((a, b) => a + b, 0) / T
    const m4 = r2.reduce((a, b) => a + b * b, 0) / T
    return { r, s2, acfR: acf(r, MAX_LAG).acf.slice(1), acfR2: acf(r2, MAX_LAG).acf.slice(1), kurtosis: m4 / (m2 * m2) }
  }, [alpha, beta, values.seed])

  const band = useMemo(() => sim.s2.map((v) => 2 * Math.sqrt(v)), [sim])
  const top = Math.max(4, Math.ceil(Math.max(...sim.r.map(Math.abs), ...band)))
  const bound = 1.96 / Math.sqrt(T)

  const buildReturns = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'return $r_t$', x: TIME, y: sim.r, colour: t.tab0 },
            { name: '$\\pm 2\\sigma_t$', x: TIME, y: band, colour: t.tab1 },
            { name: '$\\pm 2\\sigma_t$', x: TIME, y: band.map((v) => -v), colour: t.tab1 },
          ]),
        ],
        { figure: fig, x: { label: '$t$', limits: [1, T] }, y: { label: '$r_t$', limits: [-top, top] } },
      ),
    [sim, band, top, t],
  )
  const acfTop = useHeldRange(fitRange([...sim.acfR, ...sim.acfR2, -0.2], [0, 1], 0.04))
  const buildAcf = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'ACF of $r_t$', x: LAGS, y: sim.acfR, colour: t.tab0 },
            { name: 'ACF of $r_t^2$', x: LAGS, y: sim.acfR2, colour: t.tab1 },
            {
              name: '$\\pm 1.96/\\sqrt{T}$',
              x: [1, MAX_LAG, NaN, 1, MAX_LAG],
              y: [bound, bound, NaN, -bound, -bound],
              colour: t.muted,
              dash: 'dashed',
            },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'lag $k$', limits: [1, MAX_LAG] },
          y: { label: 'autocorrelation', limits: [-0.2, acfTop[1]] },
        },
      ),
    [sim, bound, t, acfTop],
  )

  const p = values.persistence
  const denom = 1 - p * p - 2 * alpha * alpha
  const kurtosis = denom > 0 ? formatNumber((3 * (1 - p * p)) / denom) : 'infinite'
  const halfLife = p > 0 ? formatNumber(Math.log(0.5) / Math.log(p)) : '0'

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Simulating GARCH(1,1)"
      controls={
        <>
          <NumberField
            label="persistence $\alpha + \beta$"
            value={values.persistence}
            onChange={(v) => set({ persistence: v })}
            min={0}
            max={0.995}
            step={0.005}
            format={(v) => v.toFixed(3)}
          />
          <NumberField
            label="reaction $\alpha$"
            value={values.alphaParam}
            onChange={(v) => set({ alphaParam: v })}
            min={0}
            max={0.3}
            step={0.01}
            format={(v) => v.toFixed(2)}
          />
          <NumberField
            label="seed"
            value={values.seed}
            onChange={(v) => set({ seed: v })}
            min={1}
            max={30}
            step={1}
            integer
          />
        </>
      }
      readouts={[
        { label: '$\\alpha, \\beta, \\omega$', value: `${alpha.toFixed(2)}, ${beta.toFixed(3)}, ${omega.toFixed(3)}` },
        { label: 'half-life of a variance shock', value: `${halfLife} steps` },
        { label: 'kurtosis: theory', value: kurtosis },
        { label: 'kurtosis: this sample', value: formatNumber(sim.kurtosis) },
      ]}
      caption="Returns $r_t = \sigma_t \varepsilon_t$ with $\sigma_t^2 = \omega + \alpha r_{t-1}^2 + \beta \sigma_{t-1}^2$ and Gaussian $\varepsilon_t$. $\omega$ is set to $1 - \alpha - \beta$ so that the unconditional variance is 1 in every setting. The persistence $\alpha + \beta$ sets how long a burst of volatility lasts; $\alpha$ sets how sharply $\sigma_t$ reacts to one large return. The lower panel shows the sample autocorrelation of the returns (near zero) and of the squared returns (positive and slowly decaying). At $\alpha = 0$ the variance is constant and both autocorrelations vanish."
    >
      <div className="space-y-4">
        <ResponsiveChart aspect={720 / 240} narrowAspect={1.8} build={buildReturns} />
        <ResponsiveChart aspect={720 / 200} narrowAspect={2} build={buildAcf} />
      </div>
    </FigureFrame>
  )
}
