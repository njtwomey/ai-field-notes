import { useCallback, useMemo } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { DraggableLine, FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber, type Tokens } from 'omai-render/theme'
import { linspace, toFlat } from 'omai-engine/tensor'

// Rubin's (1981) eight schools: estimated coaching effects y_j and their standard errors σ_j, in SAT points.
const Y = [28, 8, -3, 7, -1, 1, 18, 12]
const SIGMA = [15, 10, 16, 11, 9, 11, 10, 18]
const NAMES = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H']
const TAU_MAX = 30
const TAUS = toFlat(linspace(0, TAU_MAX, 151))

/** Precision-weighted grand mean μ̂(τ), its variance, and the conditional posterior means of the eight effects. */
function atTau(tau: number) {
  const w = SIGMA.map((s) => 1 / (s * s + tau * tau))
  const sw = w.reduce((a, b) => a + b, 0)
  const mu = w.reduce((a, wj, j) => a + wj * Y[j], 0) / sw
  const shrink = SIGMA.map((s) => (s * s) / (s * s + tau * tau))
  const theta = Y.map((y, j) => shrink[j] * mu + (1 - shrink[j]) * y)
  // log p(τ | y) up to a constant, under a uniform prior on τ.
  const logPost =
    0.5 * Math.log(1 / sw) +
    SIGMA.reduce((a, s, j) => a - 0.5 * Math.log(s * s + tau * tau) - (Y[j] - mu) ** 2 / (2 * (s * s + tau * tau)), 0)
  return { mu, shrink, theta, logPost }
}

/** The site palette's colour of categorical slot k, from the theme tokens. */
const slotColour = (t: Tokens, k: number): string =>
  [t.tab0, t.tab1, t.tab2, t.tab3, t.tab4, t.tab5, t.tab6, t.tab7][k] ?? t.fg
const snap = (v: number) => Math.round(v / 0.5) * 0.5

const PATHS = TAUS.map(atTau)
const LOG_MAX = Math.max(...PATHS.map((p) => p.logPost))

/**
 * Conditional posterior means E[θ_j | τ, y] = B_j μ̂(τ) + (1 − B_j) y_j as the between-school standard deviation τ
 * varies. At τ = 0 every school gets the pooled mean; as τ grows each estimate returns to its own y_j.
 */
export function Shrinkage() {
  const tk = useTokens()
  const { values: state, set } = useParams({ tau: 8 })
  const now = useMemo(() => atTau(state.tau), [state.tau])

  const curves = useMemo(
    () => [
      ...NAMES.map((name, j) => ({
        name: `school ${name}`,
        x: TAUS,
        y: PATHS.map((p) => p.theta[j]),
        colour: slotColour(tk, j),
      })),
      {
        name: 'grand mean $\\hat{\\mu}(\\tau)$',
        x: TAUS,
        y: PATHS.map((p) => p.mu),
        colour: tk.fg,
        dash: 'dashed' as const,
      },
    ],
    [tk],
  )
  const build = useCallback(
    (fig: Figure) =>
      cartesian([lines(curves)], {
        figure: fig,
        x: { label: 'between-school standard deviation $\\tau$', limits: [0, TAU_MAX] },
        y: { label: '$\\mathbb{E}[\\theta_j \\mid \\tau, y]$', limits: [-5, 30] },
      }),
    [curves],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Partial pooling in the eight schools"
      caption="Each line is one school's conditional posterior mean effect as a function of the between-school standard deviation $\tau$. At $\tau = 0$ the model pools completely and every school gets the precision-weighted mean 7.7. As $\tau$ grows the shrinkage factor $B_j = \sigma_j^2/(\sigma_j^2 + \tau^2)$ falls and each estimate returns to the school's own result. Schools with large standard errors (A, C, H) are pulled hardest. Drag the red $\tau$ line or use the field."
      controls={
        <NumberField
          label="between-school sd $\tau$"
          value={state.tau}
          onChange={(v) => set({ tau: v })}
          min={0}
          max={TAU_MAX}
          step={0.5}
        />
      }
      readouts={[
        { label: 'grand mean $\\hat{\\mu}(\\tau)$', value: formatNumber(now.mu) },
        { label: 'school A: $y = 28 \\to$', value: formatNumber(now.theta[0]) },
        { label: 'shrinkage $B_A$', value: formatNumber(now.shrink[0]) },
        { label: '$p(\\tau \\mid y)$ relative to its maximum', value: formatNumber(Math.exp(now.logPost - LOG_MAX)) },
      ]}
    >
      <ResponsiveChart
        aspect={720 / 320}
        narrowAspect={1.4}
        build={build}
        overlay={
          <DraggableLine
            colour={tk.tab7}
            axis="x"
            value={state.tau}
            onChange={(v) => set({ tau: snap(v) })}
            min={0}
            max={TAU_MAX}
            step={0.5}
            label="$\tau$"
          />
        }
      />
    </FigureFrame>
  )
}
