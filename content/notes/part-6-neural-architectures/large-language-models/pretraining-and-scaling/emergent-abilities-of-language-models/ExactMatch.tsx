import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { binomial } from 'omai-engine/dists'
import { keyFromPath } from 'omai-engine/random'
import { toFlat, type Value } from 'omai-engine/tensor'
import { DraggableLine, FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { powerOfTen } from '../_shared/scaling-laws'

/** Model sizes on the curves, and the sizes at which a benchmark is scored. */
const LOG_N = Array.from({ length: 201 }, (_, i) => 7 + i / 40)
const SCORED = Array.from({ length: 11 }, (_, i) => 7 + i / 2)
/** Per-token cross-entropy is (N / N0)^-alpha nats (Schaeffer et al.); N0 sets it to 1.5 nats at 10⁷ parameters. */
const LOSS_AT_SMALLEST = 1.5

const perToken = (n: number, alpha: number) => Math.exp(-LOSS_AT_SMALLEST * (n / 1e7) ** -alpha)
/** The size at which an accuracy curve n -> f(n) crosses a level, by bisection on log10 n over the plotted range. */
function crossing(f: (n: number) => number, level: number): number {
  let lo = 7
  let hi = 12
  if (f(10 ** hi) < level) return Number.NaN
  for (let i = 0; i < 60; i++) {
    const mid = (lo + hi) / 2
    if (f(10 ** mid) < level) lo = mid
    else hi = mid
  }
  return 10 ** hi
}

/** Exact match on an L-token answer as a steep function of per-token accuracy that improves smoothly with scale. */
export function ExactMatch() {
  const t = useTokens()
  const { values, set } = useParams({ alpha: 0.34, length: 10, items: 100, seed: 1, logN: 9.5 })
  const length = Math.max(1, Math.round(values.length))
  const items = Math.max(1, Math.round(values.items))
  const seed = Math.max(0, Math.round(values.seed))

  const curves = useMemo(() => {
    const p = LOG_N.map((l) => perToken(10 ** l, values.alpha))
    return { n: LOG_N.map((l) => 10 ** l), p, exact: p.map((q) => q ** length) }
  }, [values.alpha, length])

  const scored = useMemo(
    () =>
      SCORED.map((l, i) => {
        const q = perToken(10 ** l, values.alpha) ** length
        const correct = toFlat(binomial(items, q).sample(keyFromPath(0, seed, i)) as Value)[0]
        return correct / items
      }),
    [values.alpha, length, items, seed],
  )

  const n = 10 ** values.logN
  const p = perToken(n, values.alpha)
  const halfToken = crossing((m) => perToken(m, values.alpha), 0.5)
  const halfExact = crossing((m) => perToken(m, values.alpha) ** length, 0.5)

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'per-token accuracy p', x: curves.n, y: curves.p, colour: t.tab0, width: 2 },
            { name: `exact match p^${length}`, x: curves.n, y: curves.exact, colour: t.tab1, width: 2 },
          ]),
          points([
            {
              name: `exact match scored on ${items} items`,
              x: SCORED.map((l) => 10 ** l),
              y: scored,
              colour: t.tab1,
              size: 8,
            },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'parameters N (log scale)', scale: 'log', limits: [1e7, 1e12] },
          y: { label: 'accuracy', limits: [0, 1] },
        },
      ),
    [curves, scored, length, items, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Emergence from a nonlinear metric"
      caption={`The per-token cross-entropy falls as a power law in N, so the probability p that the model predicts each answer token correctly rises smoothly. Exact match requires all L tokens of the answer to be right, so its expected value is p^L: near zero while p is moderate, then a steep rise. The points score each model size on a finite benchmark; with few items, the smaller models score exactly zero, which reads as no ability at all. Drag the vertical line to read the two accuracies at one size.`}
      controls={
        <>
          <NumberField
            label="answer length L (tokens)"
            value={length}
            onChange={(v) => set({ length: v })}
            min={1}
            max={50}
            step={1}
            integer
            ladder={[1, 5, 10, 30]}
            slider={false}
          />
          <NumberField
            label="loss exponent α"
            value={values.alpha}
            onChange={(v) => set({ alpha: Math.min(1, Math.max(0.05, v)) })}
            min={0.05}
            max={1}
            step={0.01}
          />
          <NumberField
            label="benchmark items"
            value={items}
            onChange={(v) => set({ items: v })}
            min={1}
            max={10000}
            step={1}
            integer
            ladder={[10, 100, 1000, 10000]}
            slider={false}
          />
          <NumberField
            label="seed"
            value={seed}
            onChange={(v) => set({ seed: v })}
            min={0}
            max={999}
            step={1}
            integer
            slider={false}
          />
        </>
      }
      readouts={[
        { label: `per-token accuracy at N = ${powerOfTen(n)}`, value: formatNumber(p) },
        { label: 'exact match there', value: formatNumber(p ** length) },
        { label: 'N where p = 0.5', value: powerOfTen(halfToken) },
        { label: 'N where exact match = 0.5', value: powerOfTen(halfExact) },
      ]}
    >
      <ResponsiveChart
        aspect={720 / 300}
        narrowAspect={1.2}
        build={build}
        overlay={
          <DraggableLine
            axis="x"
            value={n}
            onChange={(v) => set({ logN: Number(Math.log10(v).toFixed(2)) })}
            min={1e7}
            max={1e12}
            label="N"
          />
        }
      />
    </FigureFrame>
  )
}
