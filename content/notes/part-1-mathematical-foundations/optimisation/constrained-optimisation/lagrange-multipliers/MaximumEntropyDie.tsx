import { useCallback, useMemo } from 'react'
import { brentq } from 'omai-engine/numerics/roots'
import { cartesian, histogram, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { SensitivityPanel } from './ConstrainedExplorer'

const FACES = [1, 2, 3, 4, 5, 6]
/** Bars 0.8 wide centred on the faces, with empty gaps between them. */
const EDGES = FACES.flatMap((k) => [k - 0.4, k + 0.4])
const MU = { min: 1.2, max: 5.8, step: 0.05 }

/** The Gibbs distribution pₖ ∝ exp(−λ₁k) on the faces, with its normaliser Z. */
function gibbs(l1: number) {
  const w = FACES.map((k) => Math.exp(-l1 * k))
  const z = w.reduce((a, b) => a + b, 0)
  return { p: w.map((v) => v / z), z }
}
const meanOf = (p: number[]) => p.reduce((s, v, i) => s + v * FACES[i], 0)

/** The multiplier λ₁ whose Gibbs distribution has the target mean: the root of mean(λ₁) − μ, which falls in λ₁. */
const multiplierFor = (mu: number): number => brentq((l1) => meanOf(gibbs(l1).p) - mu, -30, 30).root

/** The maximum entropy H*(μ) = log Z + λ₁μ, in nats. */
const maxEntropy = (mu: number) => {
  const l1 = multiplierFor(mu)
  return Math.log(gibbs(l1).z) + l1 * mu
}

export function MaximumEntropyDie() {
  const tokens = useTokens()
  const { values: state, set } = useParams({ mu: 4.5 })
  const l1 = multiplierFor(state.mu)
  const { p, z } = gibbs(l1)
  const entropy = Math.log(z) + l1 * state.mu
  const probs = useMemo(() => gibbs(multiplierFor(state.mu)).p, [state.mu])
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          histogram(FACES, {
            bins: EDGES,
            weights: probs,
            name: 'maximum-entropy pₖ',
            colour: tokens.tab0,
            opacity: 1,
          }),
          lines([
            { name: 'uniform 1/6', x: [0.5, 6.5], y: [1 / 6, 1 / 6], colour: tokens.muted, dash: 'dashed', width: 1 },
          ]),
        ],
        { figure: fig, x: { label: 'face k', limits: [0, 7] }, y: { label: 'pₖ', limits: [0, 1] } },
      ),
    [probs, tokens],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Maximum entropy on a die with a known mean"
      caption="Left: the distribution on the faces 1 to 6 with the largest entropy among those with mean $\mu$. It has the form $p_k \propto \exp(-\lambda_1 k)$, where $\lambda_1$ is the multiplier of the mean constraint. Set $\mu$ with the slider, or drag the vertical line on the right. Right: the maximum entropy $H^*(\mu)$; the dashed tangent has slope $\lambda_1$. At $\mu = 3.5$ the constraint costs nothing, $\lambda_1 = 0$, and the answer is uniform."
      controls={<NumberField label="target mean μ" value={state.mu} onChange={(mu) => set({ mu })} {...MU} />}
      readouts={[
        { label: 'p', value: `(${p.map((v) => v.toFixed(3)).join(', ')})` },
        { label: 'λ₁ (mean)', value: formatNumber(l1) },
        { label: 'λ₀ = log Z − 1 (normalisation)', value: formatNumber(Math.log(z) - 1) },
        { label: 'H* (nats)', value: formatNumber(entropy) },
        { label: 'log 6', value: formatNumber(Math.log(6)) },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart aspect={1.2} build={build} />
        <SensitivityPanel
          param={{ value: state.mu, ...MU, set: (mu) => set({ mu }) }}
          optimum={maxEntropy}
          multiplier={multiplierFor}
          xLabel="target mean μ"
          symbol="μ"
          yLabel="H*(μ)"
          height={300}
        />
      </div>
    </FigureFrame>
  )
}
