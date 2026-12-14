import { useCallback } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'

/**
 * The partial sums of the counterexample are spikes g_N = N on (0, 1/N): every one has area 1, yet at each x > 0 the
 * spikes are eventually 0. The integral of the limit (0) is not the limit of the integrals (1).
 */
export function VanishingSpike() {
  const tokens = useTokens()
  const { values, set } = useParams({ n: 3 })
  const N = values.n
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name: `partial sum $g_{${N}}$`,
              x: [0, 0, 1 / N, 1 / N, 1],
              y: [0, N, N, 0, 0],
              colour: tokens.tab0,
              area: true,
            },
          ]),
        ],
        { figure: fig, x: { label: 'x', limits: [0, 1] }, y: { label: 'partial sum', limits: [0, 42] } },
      ),
    [N, tokens],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="A spike that keeps its area"
      caption="The partial sum of the first $N$ terms is a spike of height $N$ on $(0, 1/N)$. Its area is always 1, so the sum of the integrals is 1. But at any fixed $x > 0$ the spike moves past $x$ once $N > 1/x$, so the partial sums tend to 0 everywhere and the integral of the sum is 0. Step $N$ up with the arrows."
      controls={
        <NumberField
          label="terms summed, N"
          value={N}
          onChange={(v) => set({ n: v })}
          min={1}
          max={40}
          step={1}
          integer
          format={(v) => String(v)}
        />
      }
      readouts={[
        { label: 'height N', value: N },
        { label: 'width 1/N', value: (1 / N).toFixed(3) },
        { label: 'area', value: '1' },
        { label: 'value at x = 0.1', value: N < 10 ? N : 0 },
      ]}
    >
      <div className="mx-auto w-full max-w-xl">
        <ResponsiveChart aspect={1.9} build={build} />
      </div>
    </FigureFrame>
  )
}
