import { useEffect, useMemo, useState } from 'react'
import { ControlPanel, FigureFrame, Player, usePlayback, useParams, Choice } from 'omai-render/react'
import { Diagram } from '@/components/diagram/Diagram'
import type { Hypothesis, LabelledExample } from 'omai-engine/logic/ilp'
import type { DiagramEdge, DiagramNode, DiagramSpec, ElementState, Tone } from '@/components/diagram/types'
import {
  allConjunctions,
  allInstances,
  bottomUpSearch,
  conjunctionCoverage,
  conjunctionLevel,
  consistent,
  coversNothing,
  hasseEdges,
  sameConjunction,
  topDownSearch,
  type AttributeSpace,
  type SearchStep,
} from '../_shared/conjunction-lattice'

const SPACE: AttributeSpace = {
  names: ['a', 'b', 'c'],
  values: [
    ['0', '1'],
    ['0', '1'],
    ['0', '1'],
  ],
}
const HYPOTHESES = allConjunctions(SPACE)
const EDGES = hasseEdges(HYPOTHESES, SPACE)
const INSTANCES = allInstances(SPACE)
const keyOf = (x: readonly string[]) => `e${x.join('')}`

/** A conjunction as compact KaTeX: a for a = 1, ā for a = 0, juxtaposed; ⊤ and ⊥ at the ends. */
function tex(h: Hypothesis): string {
  if (coversNothing(h)) return '$\\bot$'
  const lits = h.flatMap((v, i) => (v === '?' ? [] : [v === '1' ? SPACE.names[i] : `\\bar{${SPACE.names[i]}}`]))
  return lits.length ? `$${lits.join('')}$` : '$\\top$'
}
const plain = (h: Hypothesis) =>
  tex(h)
    .replace(/\$/g, '')
    .replace(/\\bar\{(\w)\}/g, '¬$1')
    .replace('\\top', '⊤')
    .replace('\\bot', '⊥')

const LABEL: { value: Label; label: string }[] = [
  { value: 'pos', label: '+' },
  { value: 'neg', label: '−' },
  { value: 'none', label: 'unused' },
]
type Label = 'pos' | 'neg' | 'none'
type ExampleKey = 'e000' | 'e001' | 'e010' | 'e011' | 'e100' | 'e101' | 'e110' | 'e111'
const EXAMPLE_KEYS: ExampleKey[] = ['e000', 'e001', 'e010', 'e011', 'e100', 'e101', 'e110', 'e111']
const INITIAL: Record<ExampleKey, Label> = {
  e000: 'none',
  e001: 'none',
  e010: 'neg',
  e011: 'none',
  e100: 'pos',
  e101: 'none',
  e110: 'pos',
  e111: 'none',
}

/** Place each hypothesis by its level in the order (number of tests) and its position within the level. */
function layout(): Record<number, { x: number; y: number }> {
  const levels = new Map<number, number[]>()
  HYPOTHESES.forEach((h, i) => {
    const l = conjunctionLevel(h)
    levels.set(l, [...(levels.get(l) ?? []), i])
  })
  const out: Record<number, { x: number; y: number }> = {}
  for (const [l, ids] of levels) ids.forEach((id, k) => (out[id] = { x: (k - (ids.length - 1) / 2) * 1.9, y: l * 2.4 }))
  return out
}
const POS = layout()
const indexOf = (h: Hypothesis) => HYPOTHESES.findIndex((g) => sameConjunction(g, h))

type Runs = { top: SearchStep[]; bottom: SearchStep[]; consistentIds: Set<number> }
// Both searches and the consistent set, per labelling of the eight instances (3⁸ labellings at most), computed on
// first use and kept. Each search takes at most 3 refinement steps or 8 generalisations.
const RUNS = new Map<string, Runs>()
function runsOf(key: string, examples: LabelledExample[]): Runs {
  const cached = RUNS.get(key)
  if (cached) return cached
  const hasPositive = examples.some((e) => e.positive)
  const r: Runs = {
    top: hasPositive ? topDownSearch(SPACE, examples) : [],
    bottom: bottomUpSearch(SPACE, examples),
    consistentIds: new Set(HYPOTHESES.flatMap((h, i) => (consistent(h, examples) ? [i] : []))),
  }
  if (RUNS.size >= 200) RUNS.clear()
  RUNS.set(key, r)
  return r
}

/** The generality order of conjunctions over three binary attributes, searched top-down and bottom-up. */
export function HasseSearch() {
  const { values: labels, set } = useParams<Record<ExampleKey, Label>>(INITIAL)
  const [hover, setHover] = useState<number | null>(null)

  const examples: LabelledExample[] = useMemo(
    () =>
      INSTANCES.flatMap((x) => {
        const v = labels[keyOf(x) as ExampleKey]
        return v === 'none' ? [] : [{ values: x, positive: v === 'pos' }]
      }),
    [labels],
  )
  const key = examples.map((e) => `${e.values.join('')}${e.positive ? '+' : '-'}`).join(',')
  const runs = runsOf(key, examples)
  const count = Math.max(runs.top.length, runs.bottom.length, 1)
  // The walk-through goes back to step 0 whenever the labelling changes.
  const playback = usePlayback(count, { fps: 60 })
  const { pause, seek } = playback
  useEffect(() => {
    pause()
    seek(0)
  }, [key, pause, seek])
  const t = Math.min(playback.frame, count - 1)
  const topNow = runs.top.slice(0, t + 1)
  const bottomNow = runs.bottom.slice(0, t + 1)
  const topIds = useMemo(() => runs.top.slice(0, t + 1).map((s) => indexOf(s.hypothesis)), [runs, t])
  const bottomIds = useMemo(() => runs.bottom.slice(0, t + 1).map((s) => indexOf(s.hypothesis)), [runs, t])

  const spec: DiagramSpec = useMemo(() => {
    const onTop = new Set(topIds)
    const onBottom = new Set(bottomIds)
    const current = new Set([topIds[topIds.length - 1], bottomIds[bottomIds.length - 1]])
    const nodes: DiagramNode[] = HYPOTHESES.map((h, i) => {
      const tone: Tone = onTop.has(i) && onBottom.has(i) ? 2 : onTop.has(i) ? 0 : onBottom.has(i) ? 1 : 'neutral'
      const st: ElementState = current.has(i) ? 'active' : onTop.has(i) || onBottom.has(i) ? 'done' : 'idle'
      return {
        id: `h${i}`,
        ...POS[i],
        shape: 'pill' as const,
        w: 1.6,
        h: 0.8,
        label: tex(h),
        tone,
        state: st,
        filled: runs.consistentIds.has(i),
      }
    })
    const pathEdges = (ids: number[], tone: Tone): DiagramEdge[] =>
      ids.slice(1).map((id, k) => ({
        from: `h${ids[k]}`,
        to: `h${id}`,
        tone,
        highlight: true,
        arrow: 'end' as const,
        route: 'straight' as const,
      }))
    const onPath = new Set(
      [
        ...topIds.slice(1).map((id, k) => [topIds[k], id]),
        ...bottomIds.slice(1).map((id, k) => [bottomIds[k], id]),
      ].flatMap(([a, b]) => [`${a}-${b}`, `${b}-${a}`]),
    )
    const edges: DiagramEdge[] = [
      ...EDGES.filter(([a, b]) => !onPath.has(`${a}-${b}`)).map(([a, b]) => ({
        from: `h${a}`,
        to: `h${b}`,
        route: 'straight' as const,
        arrow: 'none' as const,
        state: 'idle' as const,
      })),
      ...pathEdges(topIds, 0),
      ...pathEdges(bottomIds, 1),
    ]
    return { unit: 40, nodes, edges }
  }, [topIds, bottomIds, runs])

  const describe = (s: SearchStep | undefined) =>
    s ? `${plain(s.hypothesis)}: covers ${s.positives.length}+ ${s.negatives.length}−` : 'no positive example'
  const topStep = topNow[topNow.length - 1]
  const bottomStep = bottomNow[bottomNow.length - 1]
  const hoveredCov = hover === null ? null : conjunctionCoverage(HYPOTHESES[hover], examples)

  return (
    <FigureFrame
      width="fill"
      height="auto"
      exportFormats={[]}
      title="Searching the generality order from both ends"
      playback={playback}
      controls={
        <div className="flex w-full flex-col gap-3">
          <ControlPanel title="examples" columns={4} collapsible={false}>
            {EXAMPLE_KEYS.map((k) => (
              <Choice
                key={k}
                label={`abc = ${k.slice(1)}`}
                value={labels[k]}
                options={LABEL}
                onChange={(v) => set({ [k]: v })}
              />
            ))}
          </ControlPanel>
          <Player controller={playback} stamp={(k) => `step ${Math.min(k, count - 1)} of ${count - 1}`} />
        </div>
      }
      readouts={[
        {
          label: 'examples',
          value: `${examples.filter((e) => e.positive).length}+ ${examples.filter((e) => !e.positive).length}−`,
        },
        { label: 'consistent hypotheses (shaded)', value: runs.consistentIds.size },
        {
          label: hover === null ? 'hover a hypothesis' : `hypothesis ${plain(HYPOTHESES[hover])}`,
          value: hoveredCov ? `covers ${hoveredCov.positives.length}+ ${hoveredCov.negatives.length}−` : '—',
        },
      ]}
      caption="Each node is a conjunction of literals over three binary attributes ($a$ means $a = 1$, $\bar a$ means $a = 0$); $\top$ at the top covers every instance and $\bot$ at the bottom covers none. An edge joins a hypothesis to a one-step specialisation below it. Label each of the eight instances positive, negative or unused, then step. The top-down search (blue) starts at $\top$ and adds the literal with the best score, positives minus negatives covered, until no negative is covered. The bottom-up search (orange) starts at $\bot$ and generalises just enough to cover each positive in turn. Shaded nodes are consistent with the examples; nodes both searches visit are green."
    >
      <div className="mb-3">
        <div className="grid gap-2 text-left text-sm md:grid-cols-2">
          <div>
            <div className="text-xs text-muted-foreground">top-down (general to specific)</div>
            <div>{describe(topStep)}</div>
            <div className="text-muted-foreground">{topStep?.note ?? ''}</div>
            {topStep && topStep.candidates.length > 0 && (
              <div className="font-mono text-xs">
                {topStep.candidates.map((c) => `${plain(c.hypothesis)} ${c.p}+${c.n}− (${c.score})`).join('   ')}
              </div>
            )}
          </div>
          <div>
            <div className="text-xs text-muted-foreground">bottom-up (specific to general)</div>
            <div>{describe(bottomStep)}</div>
            <div className="text-muted-foreground">{bottomStep?.note ?? ''}</div>
          </div>
        </div>
      </div>
      <Diagram
        spec={spec}
        ariaLabel="Hasse diagram of the 28 conjunctions over three binary attributes, with the paths of a top-down and a bottom-up search"
        onNodeHover={(id) => setHover(id === null ? null : Number(id.slice(1)))}
      />
    </FigureFrame>
  )
}
