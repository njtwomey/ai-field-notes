import { useCallback, useMemo } from 'react'
import { cartesian, histogram, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  Player,
  ResponsiveChart,
  useParams,
  usePlayback,
  useTokens,
  useHeldRange,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { Generator, categorical, keyFromPath } from 'omai-engine/random'
import { item } from 'omai-engine/tensor'

const MAX_DOCS = 200

type Franchise = {
  /** Topics (dishes) in use after each document. */
  topics: number[]
  /** Tables in the franchise after each document. */
  tables: number[]
  /** For each document, the set of topics it uses. */
  uses: number[][]
}

/** The Chinese restaurant franchise under the prior: words sit at tables, tables order topics from a shared menu. */
function simulate(alpha0: number, gamma: number, words: number, seed: number): Franchise {
  const r = new Generator(keyFromPath(0, seed))
  const dishTables: number[] = []
  let tableCount = 0
  const out: Franchise = { topics: [], tables: [], uses: [] }
  for (let d = 0; d < MAX_DOCS; d++) {
    const customers: number[] = []
    const dishOf: number[] = []
    for (let i = 0; i < words; i++) {
      const t = item(categorical(r.nextKey(), [...customers, alpha0], []))
      if (t === customers.length) {
        const k = item(categorical(r.nextKey(), [...dishTables, gamma], []))
        if (k === dishTables.length) dishTables.push(0)
        dishTables[k]++
        tableCount++
        customers.push(1)
        dishOf.push(k)
      } else customers[t]++
    }
    out.topics.push(dishTables.length)
    out.tables.push(tableCount)
    out.uses.push([...new Set(dishOf)])
  }
  return out
}

/** Expected number of distinct topics when m tables each pick from a CRP with concentration γ. */
const expectedTopics = (m: number, gamma: number) => {
  let s = 0
  for (let i = 1; i <= m; i++) s += gamma / (gamma + i - 1)
  return s
}

export function TopicGrowth() {
  const { values: state, set } = useParams({ alpha0: 2, gamma: 3, words: 50, seed: 1 })
  const { alpha0, gamma, words, seed } = state
  const tk = useTokens()
  // Documents seen, minus one: the walk-through position, also moved by the document line on the chart.
  const walk = usePlayback(MAX_DOCS, { fps: 60 })
  const { seek } = walk
  const docIndex = walk.frame
  const sim = useMemo(() => simulate(alpha0, gamma, words, seed), [alpha0, gamma, words, seed])
  const D = docIndex + 1
  const expected = useMemo(() => sim.tables.map((m) => expectedTopics(m, gamma)), [sim, gamma])

  const docsPerTopic = useMemo(() => {
    const c = new Array<number>(sim.topics[D - 1]).fill(0)
    for (const u of sim.uses.slice(0, D)) for (const k of u) c[k]++
    return c
  }, [sim, D])

  const countTop = useHeldRange([
    0,
    Math.max(1, ...sim.topics.slice(0, D), ...sim.tables.slice(0, D).map((t) => t / 10), ...expected.slice(0, D)),
  ])
  const topicsTop = useHeldRange([0, Math.max(1, docsPerTopic.length)])
  const usesTop = useHeldRange([0, Math.max(1, ...docsPerTopic)])

  const buildGrowth = useCallback(
    (fig: Figure) => {
      const xs = Array.from({ length: D }, (_, d) => d + 1)
      return cartesian(
        [
          lines([
            { name: 'topics', x: xs, y: sim.topics.slice(0, D), colour: tk.tab0, width: 2 },
            {
              name: 'tables ÷ 10',
              x: xs,
              y: sim.tables.slice(0, D).map((t) => t / 10),
              colour: tk.tab1,
              width: 2,
              dash: 'dashed',
            },
            { name: 'expected topics', x: xs, y: expected.slice(0, D), colour: tk.muted, width: 1, opacity: 0.7 },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'documents', limits: [1, MAX_DOCS] },
          y: { label: 'count', limits: [0, countTop[1] * 1.05] },
        },
      )
    },
    [sim, expected, D, countTop, tk],
  )
  const buildUses = useCallback(
    (fig: Figure) => {
      const ks = docsPerTopic.map((_, k) => k + 1)
      return cartesian(
        [
          histogram(ks, {
            bins: ks.flatMap((k) => [k - 0.4, k + 0.4]),
            weights: docsPerTopic,
            name: 'documents per topic',
            colour: tk.tab0,
            opacity: 1,
          }),
        ],
        {
          figure: fig,
          x: { label: 'topic (order of first use)', limits: [0.5, topicsTop[1] + 0.5] },
          y: { label: 'documents using it', limits: [0, usesTop[1] * 1.05] },
        },
      )
    },
    [docsPerTopic, topicsTop, usesTop, tk],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="The number of topics grows with the data"
      playback={walk}
      controls={
        <div className="flex w-full flex-col gap-3">
          <div className="flex flex-wrap gap-2">
            <NumberField
              label="document concentration $\alpha_0$"
              value={alpha0}
              onChange={(v) => set({ alpha0: v })}
              min={0.2}
              max={10}
              step={0.1}
            />
            <NumberField
              label="top-level concentration $\gamma$"
              value={gamma}
              onChange={(v) => set({ gamma: v })}
              min={0.2}
              max={10}
              step={0.1}
            />
            <NumberField
              label="words per document"
              value={words}
              onChange={(v) => set({ words: v })}
              min={5}
              max={200}
              integer
              ladder={[10, 50, 100, 200]}
            />
            <NumberField label="seed" value={seed} onChange={(v) => set({ seed: v })} min={0} integer />
          </div>
          <Player controller={walk} stamp={(k) => `documents D = ${k + 1}`} />
        </div>
      }
      caption="Documents arrive one at a time under the HDP prior (the Chinese restaurant franchise, no words observed). Left: topics in use (blue) and tables in the franchise, divided by 10 (orange, dashed), against the number of documents, with the expected number of topics given the tables, the sum of $\gamma/(\gamma + i - 1)$ over tables $i$ (grey). Right: how many of the documents so far use each topic, in order of first appearance. Early topics are shared by most documents; new topics keep appearing, but ever more slowly. Drag the document line or play through the documents."
      readouts={[
        { label: 'topics in use', value: String(sim.topics[D - 1]) },
        { label: 'expected given tables', value: formatNumber(expected[D - 1]) },
        { label: 'tables', value: String(sim.tables[D - 1]) },
        {
          label: 'topics per document (mean)',
          value: formatNumber(sim.uses.slice(0, D).reduce((s, u) => s + u.length, 0) / D),
        },
      ]}
    >
      <div className="grid gap-4 lg:grid-cols-2">
        <ResponsiveChart
          className="min-w-0"
          aspect={720 / 300}
          narrowAspect={350 / 300}
          build={buildGrowth}
          overlay={
            <DraggableLine
              colour={tk.tab2}
              axis="x"
              value={D}
              onChange={(x) => seek(Math.min(MAX_DOCS, Math.max(1, Math.round(x))) - 1)}
              min={1}
              max={MAX_DOCS}
              step={1}
              label="D"
            />
          }
        />
        <ResponsiveChart className="min-w-0" aspect={720 / 300} narrowAspect={350 / 300} build={buildUses} />
      </div>
    </FigureFrame>
  )
}
