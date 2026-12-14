import { useCallback, useMemo, useState } from 'react'
import palette from '@design/palette.json'
import { cartesian, heatmap } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { multinomial } from 'omai-engine/dists'
import { toFlat } from 'omai-engine/tensor'

/** The joint pmf of a three-category multinomial, over the counts of the first two categories. */
export function MultinomialSimplex() {
  const { values: state, set } = useParams({ n: 12, w1: 0.5, w2: 0.3, w3: 0.2 })
  const weights = [state.w1, state.w2, state.w3]
  const total = weights.reduce((a, b) => a + b, 0)
  const pi = weights.map((w) => w / total)

  const grid = useMemo(() => {
    const counts = Array.from({ length: state.n + 1 }, (_, i) => i)
    // Every possible outcome (x1, x2, n − x1 − x2), evaluated in one call.
    const outcomes = counts.flatMap((x2) =>
      counts.filter((x1) => x1 + x2 <= state.n).map((x1) => [x1, x2, state.n - x1 - x2]),
    )
    const probs = toFlat(multinomial(state.n, pi).prob(outcomes))
    const top = Math.max(...probs)
    // Row-major: z[x2][x1]. Cells with x1 + x2 > n are impossible and left empty.
    const z = counts.map(() => counts.map(() => NaN))
    outcomes.forEach(([x1, x2], i) => (z[x2][x1] = probs[i]))
    return { counts, z, range: [0, top] as [number, number] }
  }, [state.n, pi[0], pi[1], pi[2]]) // eslint-disable-line react-hooks/exhaustive-deps

  const corr = -Math.sqrt((pi[0] * pi[1]) / ((1 - pi[0]) * (1 - pi[1])))

  // The cells are memoised apart from the chart, so the image is rebuilt only when the pmf changes.
  const cells = useMemo(
    () =>
      heatmap(grid.z, {
        x: grid.counts,
        y: grid.counts,
        smooth: 'cells',
        ramp: palette.sequential,
        range: grid.range,
        label: 'probability',
        cellText: (v, x2, x1) => `x₁ = ${x1}, x₂ = ${x2}: ${formatNumber(v)}`,
      }),
    [grid],
  )
  // Both count axes grow with n and never shrink.
  const held = useHeldTop(state.n + 0.5)

  const build = useCallback(
    (fig: Figure) =>
      cartesian([cells], {
        figure: fig,
        x: { label: 'count x₁', limits: [-0.5, held] },
        y: { label: 'count x₂', limits: [-0.5, held] },
      }),
    [cells, held],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Three categories, n draws"
      caption="Each cell is the probability of seeing $x_1$ draws of category 1 and $x_2$ of category 2 in $n$ draws; category 3 takes the remaining $n - x_1 - x_2$. Cells above the diagonal $x_1 + x_2 = n$ are impossible. The weights are normalised to probabilities $\pi$. The mass sits near $n\pi$ and tilts along the diagonal, because one more draw in one category means one fewer elsewhere."
      controls={
        <>
          <NumberField
            label="draws n"
            value={state.n}
            onChange={(n) => set({ n })}
            min={1}
            max={40}
            integer
            ladder={[5, 12, 20, 40]}
          />
          <NumberField
            label="weight of category 1"
            value={state.w1}
            onChange={(w1) => set({ w1 })}
            min={0.05}
            max={1}
            step={0.05}
          />
          <NumberField
            label="weight of category 2"
            value={state.w2}
            onChange={(w2) => set({ w2 })}
            min={0.05}
            max={1}
            step={0.05}
          />
          <NumberField
            label="weight of category 3"
            value={state.w3}
            onChange={(w3) => set({ w3 })}
            min={0.05}
            max={1}
            step={0.05}
          />
        </>
      }
      readouts={[
        { label: 'π', value: pi.map((p) => formatNumber(p)).join(', ') },
        { label: 'mean nπ', value: pi.map((p) => formatNumber(state.n * p)).join(', ') },
        { label: 'corr(X₁, X₂)', value: formatNumber(corr) },
      ]}
    >
      <ResponsiveChart aspect={720 / 360} narrowAspect={1.2} build={build} />
    </FigureFrame>
  )
}

/** The largest value seen so far: an axis end that grows and never shrinks. */
function useHeldTop(top: number): number {
  const [held, setHeld] = useState(top)
  if (top > held) setHeld(top)
  return Math.max(held, top)
}
