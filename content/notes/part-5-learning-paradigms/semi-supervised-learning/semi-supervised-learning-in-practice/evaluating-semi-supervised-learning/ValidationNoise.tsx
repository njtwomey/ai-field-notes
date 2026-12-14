import { useCallback, useMemo } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { DraggableLine, FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { ndtr } from 'omai-engine/numerics/special'
import { toFlat } from 'omai-engine/tensor'

const N_MIN = 10
const N_MAX = 100000
const NS = Array.from({ length: 81 }, (_, i) => N_MIN * (N_MAX / N_MIN) ** (i / 80))
const Z95 = 1.6448536269514722

/**
 * How often a validation set of n points ranks two models correctly, when their true accuracies differ by Δ: the
 * normal approximation to the difference of two measured accuracies, with errors correlated across the two models.
 */
export function ValidationNoise() {
  const t = useTokens()
  const { values, set } = useParams({ accuracy: 0.9, gap: 0.01, correlation: 0, n: 250 })
  const { accuracy: a, gap, correlation: rho, n } = values
  const b = Math.min(0.999, a + gap)
  const va = a * (1 - a)
  const vb = b * (1 - b)
  const varianceOf = useCallback((r: number) => Math.max(1e-12, va + vb - 2 * r * Math.sqrt(va * vb)), [va, vb])
  /** P(the better model measures better) for each validation size in ms, one vector call. */
  const correct = useCallback(
    (r: number, ms: readonly number[]) => toFlat(ndtr(ms.map((m) => gap / Math.sqrt(varianceOf(r) / m)))),
    [gap, varianceOf],
  )
  const needed = (r: number) => (Z95 ** 2 * varianceOf(r)) / gap ** 2
  const hoeffding = Math.log(2 / 0.05) / (2 * gap ** 2)
  const curves = useMemo(() => ({ zero: correct(0, NS), chosen: correct(rho, NS) }), [correct, rho])

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'uncorrelated errors', x: NS, y: curves.zero, colour: t.tab0, dash: 'dashed' },
            { name: 'chosen correlation $\\rho$', x: NS, y: curves.chosen, colour: t.tab0 },
            {
              name: '95%',
              x: [N_MIN, N_MAX],
              y: [0.95, 0.95],
              colour: t.muted,
              dash: 'dashed',
              width: 1,
              opacity: 0.7,
            },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'validation points n', scale: 'log', limits: [N_MIN, N_MAX] },
          y: { label: 'P(validation ranks the better model first)', limits: [0.5, 1] },
        },
      ),
    [curves, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Small validation sets cannot rank close methods"
      caption="Two models have true accuracies $a$ and $a + \Delta$. A validation set of $n$ points measures each; the measured difference is approximately normal with mean $\Delta$ and variance $\big(a(1 - a) + b(1 - b) - 2\rho\sqrt{a(1 - a)\,b(1 - b)}\big)/n$, where $b = a + \Delta$ and $\rho$ is the correlation between the two models' per-point errors. The curves give the probability that the better model also measures better, for uncorrelated errors (dashed) and for the chosen $\rho$ (solid). Drag the vertical line to set $n$. With $a = 0.9$ and $\Delta = 0.01$, a validation set of 250 points ranks the models correctly about two times in three; about 4,700 points are needed for 95%, and Hoeffding's bound asks for about 18,000 to pin each accuracy to $\pm\Delta$."
      controls={
        <>
          <NumberField
            label="accuracy of the worse model"
            value={a}
            onChange={(v) => set({ accuracy: v })}
            min={0.5}
            max={0.99}
            step={0.01}
          />
          <NumberField
            label="true gap $\Delta$"
            value={gap}
            onChange={(v) => set({ gap: v })}
            min={0.001}
            max={0.1}
            step={0.001}
            ladder={[0.005, 0.01, 0.02, 0.05]}
          />
          <NumberField
            label="correlation of the two models’ errors $\rho$"
            value={rho}
            onChange={(v) => set({ correlation: v })}
            min={0}
            max={0.95}
            step={0.05}
          />
        </>
      }
      readouts={[
        { label: 'P(correct ranking) at n', value: formatNumber(correct(rho, [n])[0]) },
        { label: '$n$ for 95%, $\\rho = 0$', value: formatNumber(Math.ceil(needed(0))) },
        { label: '$n$ for 95%, chosen $\\rho$', value: formatNumber(Math.ceil(needed(rho))) },
        { label: 'Hoeffding $n$ for $\\pm\\Delta$ at 95%', value: formatNumber(Math.ceil(hoeffding)) },
      ]}
    >
      <ResponsiveChart
        aspect={720 / 280}
        narrowAspect={1.4}
        build={build}
        overlay={
          <DraggableLine
            colour={t.tab1}
            axis="x"
            value={n}
            min={N_MIN}
            max={N_MAX}
            label="n"
            onChange={(v) => set({ n: Math.round(Math.min(N_MAX, Math.max(N_MIN, v))) })}
          />
        }
      />
    </FigureFrame>
  )
}
