import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { DraggableLine, FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { betaincinv } from 'omai-engine/numerics/special'
import { toFlat } from 'omai-engine/tensor'

/** Pseudo-counts a + b at which the index is computed. */
const COUNTS = [2, 3, 4, 5, 6, 8, 10, 12, 16, 20, 25, 32, 40, 50, 64, 80, 100]
const BISECTIONS = 26

/**
 * Gittins index of a Bernoulli arm with posterior Beta(a, b) and discount γ, by calibration: the retirement reward λ
 * at which retiring now (worth λ / (1 − γ)) and playing on optimally are equally good. The value of playing on is a
 * backward recursion over the posteriors reachable in `depth` more pulls; beyond that depth the arm's mean is treated
 * as known, an error of order γ^depth.
 */
function gittins(a: number, b: number, gamma: number, depth: number): number {
  let lo = a / (a + b)
  let hi = 1
  const values = new Float64Array(depth + 2)
  for (let k = 0; k < BISECTIONS; k++) {
    const lambda = (lo + hi) / 2
    const retire = lambda / (1 - gamma)
    for (let i = 0; i <= depth; i++) values[i] = Math.max(retire, (a + i) / (a + b + depth) / (1 - gamma))
    for (let d = depth - 1; d >= 0; d--) {
      for (let i = 0; i <= d; i++) {
        const p = (a + i) / (a + b + d)
        // Success moves to i + 1 successes, failure keeps i; both add one to the depth.
        const play = p * (1 + gamma * values[i + 1]) + (1 - p) * gamma * values[i]
        values[i] = Math.max(retire, play)
      }
    }
    if (values[0] > retire + 1e-12) lo = lambda
    else hi = lambda
  }
  return (lo + hi) / 2
}

/**
 * The Gittins index of a Bernoulli arm against its posterior mean and a posterior quantile, as the number of
 * observations grows at a fixed posterior mean.
 */
export function GittinsIndex() {
  const t = useTokens()
  const { values, set } = useParams({ mean: 0.4, gamma: 0.95, count: 10 })
  const { mean: p, gamma: g, count: m } = values
  // Look far enough ahead that γ^depth < 0.001.
  const depth = Math.min(400, Math.ceil(Math.log(1e-3) / Math.log(g)))

  const curve = useMemo(() => COUNTS.map((c) => gittins(p * c, (1 - p) * c, g, depth)), [p, g, depth])
  // Bayes-UCB-style comparison: the posterior quantile at level 1 − 1/H, with H = 1/(1 − γ) the effective horizon.
  const quantiles = useMemo(
    () =>
      Array.from(
        toFlat(
          betaincinv(
            COUNTS.map((c) => p * c),
            COUNTS.map((c) => (1 - p) * c),
            g,
          ),
        ),
      ),
    [p, g],
  )
  const index = useMemo(() => gittins(p * m, (1 - p) * m, g, depth), [p, m, g, depth])

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'Gittins index', x: COUNTS, y: curve, colour: t.tab0, width: 2 },
            {
              name: 'posterior quantile at level $\\gamma$',
              x: COUNTS,
              y: quantiles,
              colour: t.tab1,
              dash: 'dashed',
              width: 2,
            },
            { name: 'posterior mean', x: [2, 100], y: [p, p], colour: t.fg, width: 2 },
          ]),
          points([{ name: 'index at $a + b$', x: [m], y: [index], colour: t.fg, symbol: 'diamond', size: 10 }]),
        ],
        {
          figure: fig,
          x: { label: 'observations $a + b$', limits: [0, 100] },
          y: {
            label: 'value per round',
            limits: [Math.max(0, p - 0.1), Math.min(1, Math.max(...curve, ...quantiles) + 0.05)],
          },
        },
      ),
    [curve, quantiles, p, m, index, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="The Gittins index of a Bernoulli arm"
      caption="An arm whose success probability has posterior $\mathrm{Beta}(a, b)$, with posterior mean $a / (a + b)$ held fixed while the number of observations $a + b$ grows. The Gittins index is the constant reward $\lambda$ at which a Bayesian who discounts by $\gamma$ per round is indifferent between retiring to $\lambda$ for ever and pulling the arm. It exceeds the posterior mean by an exploration bonus, the value of what the next pulls would reveal. The bonus shrinks as the posterior sharpens and grows with $\gamma$, which sets the effective horizon $1 / (1 - \gamma)$. Drag the line labelled $a + b$ to read the index (diamond) at a given number of observations."
      controls={
        <>
          <NumberField
            label="posterior mean $a / (a + b)$"
            value={p}
            onChange={(v) => set({ mean: v })}
            min={0.05}
            max={0.95}
            step={0.01}
          />
          <NumberField
            label="discount $\gamma$"
            value={g}
            onChange={(v) => set({ gamma: v })}
            min={0.5}
            max={0.98}
            step={0.01}
          />
          <NumberField
            label="observations $a + b$"
            value={m}
            onChange={(v) => set({ count: v })}
            min={2}
            max={100}
            step={1}
            integer
            format={(v) => String(v)}
          />
        </>
      }
      readouts={[
        { label: 'Gittins index', value: formatNumber(index) },
        { label: 'exploration bonus', value: formatNumber(index - p) },
        { label: 'effective horizon $1 / (1 - \\gamma)$', value: formatNumber(1 / (1 - g)) },
      ]}
    >
      <ResponsiveChart
        aspect={720 / 280}
        narrowAspect={1.4}
        build={build}
        overlay={
          <DraggableLine
            colour={t.tab2}
            axis="x"
            value={m}
            onChange={(x) => set({ count: Math.min(100, Math.max(2, Math.round(x))) })}
            min={2}
            max={100}
            step={1}
            label="$a + b$"
          />
        }
      />
    </FigureFrame>
  )
}
