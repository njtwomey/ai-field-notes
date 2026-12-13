import { useEffect, useMemo } from 'react'
import { consult, parseTerm } from 'omai-engine/logic'
import { bottomClause, parseMode } from 'omai-engine/logic/ilp'
import { FigureFrame, Player, usePlayback, useParams, Select } from 'omai-render/react'
import { Diagram } from '@/components/diagram/Diagram'
import type { DiagramEdge, DiagramNode, DiagramSpec, ElementState, Tone } from '@/components/diagram/types'
import { showTerm } from '../../_shared/prolog-text'
import { bottomClauseSearch, type BottomSearchStep } from '../_shared/bottom-search'
import { FAMILY_TEXT } from '../_shared/family'

const BACKGROUND = consult(FAMILY_TEXT)
const POSITIVES = ['daughter(cid, ann)', 'daughter(dee, bob)', 'daughter(eve, bob)', 'daughter(fay, cid)']
const NEGATIVES = ['daughter(bob, ann)', 'daughter(gus, eve)', 'daughter(ann, cid)', 'daughter(dee, ann)']
const HEAD = parseMode('modeh(1, daughter(+person, +person))')
const BODY = ['female(+person)', 'parent(+person, -person)', 'parent(-person, +person)'].map((m) =>
  parseMode(`modeb(*, ${m})`),
)

const SEED_OPTIONS = POSITIVES.map((p) => ({ value: p, label: p }))

const DECISION: Record<BottomSearchStep['decision'], string> = {
  refine: 'refined',
  consistent: 'covers no negative',
  pruned: 'pruned',
  leaf: 'nothing to add',
}
const keyOf = (s: readonly number[]) => s.join(',')

/** Progol's bottom clause for one seed example and the general-to-specific search of the clauses above it. */
export function BottomClauseSearch() {
  const { values: state, set } = useParams({ seed: POSITIVES[0] as string })

  const run = useMemo(() => {
    const bottom = bottomClause(parseTerm(state.seed), BACKGROUND, HEAD, BODY, { depth: 1 })
    const steps = bottomClauseSearch(
      bottom,
      BACKGROUND,
      POSITIVES.map((p) => parseTerm(p)),
      NEGATIVES.map((n) => parseTerm(n)),
    )
    const k = bottom.clause.body.length
    const subsets: number[][] = []
    for (let m = 0; m < 1 << k; m++) subsets.push(Array.from({ length: k }, (_, i) => i).filter((i) => m & (1 << i)))
    return { bottom, steps, subsets }
  }, [state.seed])
  const last = run.steps.length - 1
  const playback = usePlayback(run.steps.length, { fps: 60 })
  const { pause, seek } = playback
  useEffect(() => {
    pause()
    seek(0)
  }, [state.seed, pause, seek])
  const t = Math.min(playback.frame, last)
  const s = run.steps[t]

  const spec: DiagramSpec = useMemo(() => {
    const visited = new Map<string, BottomSearchStep>()
    run.steps.slice(0, t + 1).forEach((x) => visited.set(keyOf(x.clause.subset), x))
    const levels = new Map<number, number[][]>()
    run.subsets.forEach((sub) => levels.set(sub.length, [...(levels.get(sub.length) ?? []), sub]))
    const place = new Map<string, { x: number; y: number }>()
    for (const [l, subs] of levels)
      subs.forEach((sub, i) => place.set(keyOf(sub), { x: (i - (subs.length - 1) / 2) * 1.9, y: l * 1.9 }))
    const best = s.best ? keyOf(s.best.subset) : null
    const current = keyOf(s.clause.subset)
    const nodes: DiagramNode[] = run.subsets.map((sub) => {
      const k = keyOf(sub)
      const v = visited.get(k)
      const tone: Tone = !v ? 'neutral' : v.decision === 'consistent' ? 2 : v.decision === 'pruned' ? 'neutral' : 0
      const st: ElementState = k === current ? 'active' : v ? 'done' : 'idle'
      return {
        id: `s${k}`,
        ...place.get(k)!,
        shape: 'pill' as const,
        w: 1.6,
        h: 0.75,
        label: sub.length ? sub.map((i) => i + 1).join(' ') : '∅',
        tone,
        state: st,
        filled: v?.decision === 'consistent',
        selected: k === best,
      }
    })
    const edges: DiagramEdge[] = []
    for (const sub of run.subsets)
      for (let i = 0; i < run.bottom.clause.body.length; i++)
        if (!sub.includes(i)) {
          const sup = [...sub, i].sort((a, b) => a - b)
          edges.push({
            from: `s${keyOf(sub)}`,
            to: `s${keyOf(sup)}`,
            route: 'straight',
            arrow: 'none',
            state: visited.has(keyOf(sup)) ? undefined : 'idle',
          })
        }
    return { unit: 40, nodes, edges }
  }, [run, t, s])

  const evaluated = run.steps.slice(0, t + 1).length
  return (
    <FigureFrame
      width="fill"
      height="auto"
      exportFormats={[]}
      title="The bottom clause and the search above it"
      playback={playback}
      controls={
        <>
          <Select label="seed example" value={state.seed} options={SEED_OPTIONS} onChange={(v) => set({ seed: v })} />
          <div className="w-full">
            <Player controller={playback} stamp={(k) => `clause ${Math.min(k, last) + 1} of ${last + 1}`} />
          </div>
        </>
      }
      readouts={[
        { label: 'clauses evaluated', value: `${evaluated} of ${run.subsets.length}` },
        {
          label: 'this clause',
          value: `${s.clause.positives.length}+ ${s.clause.negatives.length}−, score ${s.clause.score}, ${DECISION[s.decision]}`,
        },
        { label: 'best so far (ringed)', value: s.best ? `${s.best.text} score ${s.best.score}` : 'none' },
      ]}
      caption="Background knowledge: the family's parent and female facts. Modes: daughter(+person, +person) in the head; female(+person), parent(+person, −person) and parent(−person, +person) in the body. Pick a seed example: its bottom clause (top left) lists every literal the modes allow that the background makes true of it, with its constants replaced by variables. Each node of the lattice is a clause whose body is a subset of those literals (numbers), from the empty body at the top to the bottom clause at the bottom. Step through the breadth-first search, scored on 4 positive and 4 negative examples by P − N − L + 1 (L literals including the head). Visited clauses take the first colour, clauses that cover no negative are shaded in the third colour and not refined, and grey visited clauses were pruned; the best clause so far is ringed."
    >
      <div className="mb-3">
        <div className="grid gap-2 text-left text-sm md:grid-cols-2">
          <div>
            <div className="text-xs text-muted-foreground">bottom clause of {state.seed}</div>
            <ol className="font-mono text-xs leading-relaxed">
              <li>head {showTerm(run.bottom.clause.head)}</li>
              {run.bottom.clause.body.map((l, i) => (
                <li key={i}>
                  {i + 1}. {showTerm(l)}
                </li>
              ))}
            </ol>
          </div>
          <div>
            <div className="font-mono text-xs">{s.clause.text}</div>
            <div className="font-prose text-[15px] leading-snug">{s.note}</div>
          </div>
        </div>
      </div>
      <Diagram
        spec={spec}
        ariaLabel="Lattice of clauses between the empty body and the bottom clause, with the search's visited clauses"
      />
    </FigureFrame>
  )
}
