import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { Generator } from 'omai-engine/random'
import { item as tensorItem } from 'omai-engine/tensor'

type Item = { x: number; y: number; rel: number; group: number }

const GROUP_NAMES = ['cluster A (most relevant)', 'cluster B', 'cluster C']

/** Twenty-four candidate items in a 2-D embedding space, in three taste clusters of decreasing relevance. */
const ITEMS: Item[] = (() => {
  const r = new Generator(5)
  const centres = [
    { x: 0.25, y: 0.7, rel: 0.9 },
    { x: 0.75, y: 0.7, rel: 0.7 },
    { x: 0.5, y: 0.2, rel: 0.55 },
  ]
  return Array.from({ length: 24 }, (_, i) => {
    const c = centres[i % 3]
    return {
      x: c.x + 0.07 * tensorItem(r.normal([])),
      y: c.y + 0.07 * tensorItem(r.normal([])),
      rel: Math.min(1, Math.max(0, c.rel + 0.08 * tensorItem(r.normal([])))),
      group: i % 3,
    }
  })
})()

const sim = (a: Item, b: Item) => Math.exp(-((a.x - b.x) ** 2 + (a.y - b.y) ** 2) / 0.05)

/** Greedy maximal marginal relevance: each step adds argmax λ·rel − (1 − λ)·max similarity to the chosen items. */
function mmr(lambda: number, k: number): number[] {
  const chosen: number[] = []
  while (chosen.length < k) {
    let best = -1
    let bestScore = -Infinity
    ITEMS.forEach((it, i) => {
      if (chosen.includes(i)) return
      const redundancy = chosen.length ? Math.max(...chosen.map((j) => sim(it, ITEMS[j]))) : 0
      const score = lambda * it.rel - (1 - lambda) * redundancy
      if (score > bestScore) {
        bestScore = score
        best = i
      }
    })
    chosen.push(best)
  }
  return chosen
}

/** MMR re-ranking of a candidate set: the trade-off weight λ and the list built one pick at a time. */
export function MmrFigure() {
  const t = useTokens()
  const { values, set } = useParams({ lambda: 0.7, k: 6 })
  const { lambda, k } = values
  const chosen = useMemo(() => mmr(lambda, k), [lambda, k])

  const meanRel = chosen.reduce((s, i) => s + ITEMS[i].rel, 0) / chosen.length
  let pairs = 0
  let dist = 0
  for (let a = 0; a < chosen.length; a++)
    for (let b = a + 1; b < chosen.length; b++) {
      dist += 1 - sim(ITEMS[chosen[a]], ITEMS[chosen[b]])
      pairs++
    }
  const clusters = new Set(chosen.map((i) => ITEMS[i].group)).size

  const build = useCallback(
    (fig: Figure) => {
      const slots = [t.tab0, t.tab1, t.tab2]
      return cartesian(
        [
          points(
            GROUP_NAMES.map((name, g) => {
              const members = ITEMS.filter((it) => it.group === g)
              return { name, x: members.map((it) => it.x), y: members.map((it) => it.y), colour: slots[g] }
            }),
          ),
          lines([
            {
              name: 'selected, in order',
              x: chosen.map((i) => ITEMS[i].x),
              y: chosen.map((i) => ITEMS[i].y),
              colour: t.fg,
              width: 2,
              markers: true,
            },
          ]),
        ],
        {
          figure: fig,
          aspect: 'equal',
          x: { label: 'embedding dimension 1', limits: [0, 1] },
          y: { label: 'embedding dimension 2', limits: [0, 1] },
        },
      )
    },
    [chosen, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Maximal marginal relevance"
      controls={
        <>
          <NumberField
            label="relevance weight $\lambda$"
            value={lambda}
            onChange={(v) => set({ lambda: v })}
            min={0}
            max={1}
            step={0.05}
          />
          <NumberField
            label="list length $k$"
            value={k}
            onChange={(v) => set({ k: v })}
            min={1}
            max={10}
            step={1}
            integer
          />
        </>
      }
      readouts={[
        { label: 'mean relevance', value: formatNumber(meanRel) },
        { label: 'intra-list diversity', value: pairs ? formatNumber(dist / pairs) : '–' },
        { label: 'clusters covered', value: `${clusters} of 3` },
      ]}
      caption="Twenty-four candidates in an embedding space, in three clusters; cluster A is the most relevant. MMR adds one item at a time, choosing the item with the best trade-off between relevance and similarity to the items already chosen. The ink path joins the selected items in the order chosen. With $\lambda = 1$ the list is the top items by relevance, all from cluster A; lowering $\lambda$ pulls in items from the other clusters. Step the list length $k$ with its field."
    >
      <div className="mx-auto max-w-md">
        <ResponsiveChart square build={build} />
      </div>
    </FigureFrame>
  )
}
