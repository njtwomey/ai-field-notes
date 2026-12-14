import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { DraggableLine, FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { expectedStepsToEnd } from '../_shared/chain-depth'

const MAX_N = 30

/** Expected steps to the end of the chain against its length, for two dithering behaviours and a directed one. */
export function DepthCost() {
  const t = useTokens()
  const { values, set } = useParams({ epsilon: 0.1, n: 10 })
  const { epsilon, n } = values
  const ns = useMemo(() => Array.from({ length: MAX_N }, (_, i) => i + 1), [])
  const series = useMemo(
    () => ({
      random: ns.map((k) => expectedStepsToEnd(k, 0.5)),
      greedy: ns.map((k) => expectedStepsToEnd(k, epsilon / 2)),
      directed: ns.map((k) => k),
    }),
    [ns, epsilon],
  )
  const top = useMemo(
    () => Math.pow(10, Math.ceil(Math.log10(Math.max(10, ...series.random, ...series.greedy)))),
    [series],
  )

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'uniformly random ($p = 1/2$)', x: ns, y: series.random, colour: t.tab0, width: 2 },
            {
              name: '$\\varepsilon$-greedy, greedy action left ($p = \\varepsilon/2$)',
              x: ns,
              y: series.greedy,
              colour: t.tab3,
              width: 2,
            },
            { name: 'directed: always right', x: ns, y: series.directed, colour: t.tab2, width: 2 },
          ]),
          points([
            {
              name: 'chain length $N$',
              x: [n, n, n],
              y: [series.random[n - 1], series.greedy[n - 1], series.directed[n - 1]],
              colour: t.fg,
              symbol: 'diamond',
              size: 9,
            },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'chain length $N$', limits: [1, MAX_N] as [number, number] },
          y: { label: 'expected steps to the first reward', scale: 'log', limits: [1, top] as [number, number] },
        },
      ),
    [ns, series, n, top, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Dithering against depth"
      caption={`A chain of $N$ states: "right" moves one state on, "left" returns to the start, and the only reward is at the right end. A behaviour that moves right with probability $p$ needs $(p^{-N} - 1)/(1 - p)$ steps on average to reach it. Uniformly random actions ($p = 1/2$) need $2^{N+1} - 2$ steps. $\\varepsilon$-greedy whose greedy action is "left", which is what it learns from the small rewards of resting, moves right with probability $\\varepsilon/2$ and needs far more. A directed explorer that goes right on purpose needs $N$ steps. Drag the vertical line to choose $N$; the y axis is logarithmic.`}
      controls={
        <NumberField
          label="$\varepsilon$"
          value={epsilon}
          onChange={(v) => set({ epsilon: v })}
          min={0.01}
          max={1}
          step={0.01}
          ladder={[0.05, 0.1, 0.3, 1]}
        />
      }
      readouts={[
        { label: '$N$', value: String(n) },
        { label: 'random', value: formatNumber(series.random[n - 1]) },
        { label: '$\\varepsilon$-greedy', value: formatNumber(series.greedy[n - 1]) },
        { label: 'directed', value: String(n) },
      ]}
    >
      <ResponsiveChart
        aspect={720 / 300}
        narrowAspect={1.3}
        build={build}
        overlay={
          <DraggableLine
            colour={t.tab1}
            axis="x"
            value={n}
            onChange={(v) => set({ n: Math.min(MAX_N, Math.max(1, Math.round(v))) })}
            min={1}
            max={MAX_N}
            step={1}
            label="chain length $N$"
          />
        }
      />
    </FigureFrame>
  )
}
