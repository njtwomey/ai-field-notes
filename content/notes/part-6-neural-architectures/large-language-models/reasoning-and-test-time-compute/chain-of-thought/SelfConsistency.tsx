import { useCallback, useMemo } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { DraggableLine, FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { majorityVoteAccuracy } from 'omai-engine/stats'

const K_MAX = 40
const KS = Array.from({ length: K_MAX }, (_, i) => i + 1)

/** Majority-vote (self-consistency) accuracy against the number of sampled reasoning chains. */
export function SelfConsistency() {
  const t = useTokens()
  const { values: state, set } = useParams({ p: 0.4, m: 3, k: 9 })

  const curve = useMemo(() => KS.map((kk) => majorityVoteAccuracy(kk, state.p, state.m)), [state.p, state.m])

  const wrongEach = (1 - state.p) / state.m
  const acc = curve[state.k - 1]

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'majority vote of $k$ chains', x: KS, y: curve, colour: t.tab0, width: 2 },
            { name: 'one chain ($p$)', x: [1, K_MAX], y: [state.p, state.p], colour: t.tab1, width: 2, dash: 'dashed' },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'chains sampled $k$', limits: [1, K_MAX] },
          y: { label: 'accuracy', limits: [0, 1] },
        },
      ),
    [curve, state.p, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Self-consistency: majority vote over sampled chains"
      controls={
        <>
          <NumberField
            label="one-chain accuracy $p$"
            value={state.p}
            onChange={(p) => set({ p })}
            min={0.05}
            max={0.95}
            step={0.01}
          />
          <NumberField
            label="distinct wrong answers $m$"
            value={state.m}
            onChange={(m) => set({ m })}
            min={1}
            max={5}
            integer
          />
          <NumberField
            label="chains sampled $k$"
            value={state.k}
            onChange={(k) => set({ k })}
            min={1}
            max={K_MAX}
            step={1}
            integer
          />
        </>
      }
      caption="Each sampled chain of thought is independently correct with probability $p$. A wrong chain gives one of $m$ distinct wrong answers, each with probability $(1 - p)/m$. The blue line is the probability that the most common answer among $k$ chains is correct, with ties broken at random; the dashed orange line is one chain's accuracy. The vote converges to the correct answer when $p$ exceeds $(1 - p)/m$, even when $p$ is below one half, and to a wrong answer otherwise. Drag the line labelled $k$, or use its slider."

      readouts={[
        { label: 'accuracy with k chains', value: formatNumber(acc) },
        { label: 'gain over one chain', value: formatNumber(acc - state.p) },
        { label: 'each wrong answer $(1 - p)/m$', value: formatNumber(wrongEach) },
      ]}
    >
      <ResponsiveChart
        aspect={720 / 300}
        narrowAspect={1.3}
        build={build}
        overlay={
          <DraggableLine
            colour={t.tab2}
            axis="x"
            value={state.k}
            onChange={(k) => set({ k })}
            min={1}
            max={K_MAX}
            step={1}
            label="$k$"
          />
        }
      />
    </FigureFrame>
  )
}
