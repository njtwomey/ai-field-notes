import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { mallowsCp } from 'omai-engine/learn/model-selection'
import { meanSquaredError } from 'omai-engine/metrics'
import { polyfit, polyval } from 'omai-engine/numerics/polynomial'
import { Generator, keyFromPath } from 'omai-engine/random'
import { linspace, toFlat } from 'omai-engine/tensor'

const P_MAX = 8
const PS = Array.from({ length: P_MAX }, (_, i) => i + 1)
const LOW = -2
const HIGH = 20
const clip = (v: number) => (Number.isFinite(v) ? Math.max(LOW, Math.min(HIGH, v)) : HIGH)
const fmt = (v: number) => (Number.isFinite(v) ? v.toFixed(2) : '—')
const argmin = (v: readonly number[]) => v.reduce((best, x, i) => (x < v[best] ? i : best), 0)

/** Least-squares polynomial with p coefficients (degree p − 1), fitted at the design and evaluated there. */
function fittedValues(p: number, x: readonly number[], y: readonly number[]) {
  return toFlat(polyval(x, polyfit(x, y, p - 1)))
}

/**
 * The Cp plot for polynomial regressions with p = 1, …, 8 coefficients on a fixed design: Mallows' Cp of one sample
 * against p, beside the truth it estimates, the scaled total squared error J_p = p + B_p / σ², and the line Cp = p.
 */
export function CpPlot() {
  const { values: state, set } = useParams({ cubic: 0.6, noise: 1, n: 40, seed: 0 })

  const result = useMemo(() => {
    const x = Array.from(toFlat(linspace(-1, 1, state.n)))
    const f = x.map((v) => 1 + 2 * v - 1.5 * v * v + state.cubic * v ** 3)
    const eps = new Generator(keyFromPath(0, 'cp-plot', state.seed)).normal([state.n], 0, state.noise).data
    const y = f.map((v, i) => v + eps[i])
    const rss = PS.map((p) => state.n * meanSquaredError(y, fittedValues(p, x, y)).estimate.value)
    const bias = PS.map((p) => state.n * meanSquaredError(f, fittedValues(p, x, f)).estimate.value)
    const sigma2 = rss[P_MAX - 1] / (state.n - P_MAX)
    // Mallows' classical form, RSS / σ̂² − n + 2p.
    const cp = PS.map((p, i) => mallowsCp(rss[i], sigma2, state.n, p))
    const truth = PS.map((p, i) => p + bias[i] / state.noise ** 2)
    return { cp, truth, sigma2 }
  }, [state.cubic, state.noise, state.n, state.seed])

  const t = useTokens()
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name: '$C_p = p$',
              x: [0.5, P_MAX + 0.5],
              y: [0.5, P_MAX + 0.5],
              colour: t.muted,
              width: 1,
              opacity: 0.7,
              dash: 'dashed',
            },
            { name: 'truth $J(p)$', x: PS, y: result.truth.map(clip), colour: t.fg, width: 2, dash: 'dashed' },
          ]),
          points([{ name: "Mallows' $C_p$", x: PS, y: result.cp.map(clip), colour: t.tab0 }]),
        ],
        {
          figure: fig,
          x: { label: 'coefficients $p$', limits: [0.5, P_MAX + 0.5] },
          y: { label: '$C_p$ (Mallows’ scale)', limits: [LOW, HIGH] },
        },
      ),
    [result, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="The $C_p$ plot"
      caption={`$n$ inputs equally spaced on $[-1, 1]$, $f(x) = 1 + 2x - 1.5x^2 + cx^3$ with $c$ the cubic coefficient, and Gaussian noise $\\sigma$. Candidates are least-squares polynomials with $p = 1$ to ${P_MAX} coefficients. Blue points: Mallows' $C_p$ of one sample, with $\\sigma^2$ estimated from the largest model. Ink, dashed: the quantity $C_p$ estimates, the scaled total squared error $J(p) = p + B(p)/\\sigma^2$, with $B(p)$ the squared bias of the $p$-coefficient fit, computed from the noise-free $f$. Grey, dashed: the line $C_p = p$, where unbiased candidates sit on average. $C_p$ scatters about $J(p)$ by several units at $n = 40$, and its points move together because they share one noise draw: change the seed to see the spread. With a small cubic coefficient, $p = 3$ has the smaller $J(p)$ although the true model has $p = 4$: dropping a weak term costs less bias than it saves variance. Raise the cubic coefficient or $n$ to see the minimum of $J(p)$ move to $p = 4$. Values are clipped to [${LOW}, ${HIGH}].`}
      controls={
        <>
          <NumberField
            label="cubic coefficient"
            value={state.cubic}
            onChange={(v) => set({ cubic: v })}
            min={0}
            max={2}
            step={0.05}
          />
          <NumberField
            label="noise $\sigma$"
            value={state.noise}
            onChange={(v) => set({ noise: v })}
            min={0.2}
            max={2}
            step={0.05}
          />
          <NumberField
            label="observations $n$"
            value={state.n}
            onChange={(v) => set({ n: v })}
            min={15}
            max={400}
            integer
            log
            ladder={[20, 40, 100, 400]}
          />
          <NumberField
            label="seed"
            value={state.seed}
            onChange={(v) => set({ seed: v })}
            min={0}
            integer
            slider={false}
          />
        </>
      }
      readouts={[
        { label: '$\\hat\\sigma^2$ from the largest model', value: fmt(result.sigma2) },
        { label: 'p chosen by Cp', value: String(PS[argmin(result.cp)]) },
        { label: 'p best on the truth J(p)', value: String(PS[argmin(result.truth)]) },
      ]}
    >
      <ResponsiveChart aspect={720 / 280} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}
