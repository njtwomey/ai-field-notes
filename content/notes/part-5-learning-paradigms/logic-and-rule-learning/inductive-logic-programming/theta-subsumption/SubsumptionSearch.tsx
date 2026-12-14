import { useEffect, useMemo } from 'react'
import { ilp, parseClause, type Term } from 'omai-engine/logic'
import { FigureFrame, Player, usePlayback, useParams, Select } from 'omai-render/react'
import { Diagram } from '@/components/diagram/Diagram'
import type { DiagramEdge, DiagramNode, DiagramSpec } from '@/components/diagram/types'
import { showTerm } from '../../_shared/prolog-text'
import { thetaSubsumptionTrace } from '../_shared/generalisation'

const PAIRS = [
  {
    value: 'grandparent',
    label: 'grandparent onto a ground clause',
    c: 'grandparent(X, Y) :- parent(X, Z), parent(Z, Y).',
    d: 'grandparent(ann, dee) :- parent(ann, cid), parent(ann, bob), parent(bob, dee), female(dee).',
  },
  {
    value: 'daughter',
    label: 'daughter: no substitution',
    c: 'daughter(X, Y) :- female(X), parent(Y, X).',
    d: 'daughter(ann, cid) :- female(ann), female(cid), parent(ann, cid).',
  },
  {
    value: 'longer',
    label: 'a longer clause subsumes a shorter one',
    c: 'p(X) :- q(X, Y), q(X, Z).',
    d: 'p(A) :- q(A, B).',
  },
  {
    value: 'recursive',
    label: 'entailment without subsumption',
    c: 'p(f(X)) :- p(X).',
    d: 'p(f(f(Y))) :- p(Y).',
  },
  {
    value: 'triangle',
    label: 'a triangle in a 4-cycle (hard case)',
    c: 'cyclic :- e(X, Y), e(Y, Z), e(Z, X).',
    d: 'cyclic :- e(a, b), e(b, a), e(b, c), e(c, b), e(c, d), e(d, c), e(d, a), e(a, d).',
  },
] as const

type PairName = (typeof PAIRS)[number]['value']

const show = (t: Term) => showTerm(t)

/** The backtracking search for a substitution θ that maps every literal of C onto a literal of D. */
export function SubsumptionSearch() {
  const { values, set } = useParams({ pair: 'grandparent' as PairName })
  const pair = PAIRS.find((p) => p.value === values.pair) ?? PAIRS[0]

  const run = useMemo(() => {
    const c = parseClause(pair.c)
    const d = parseClause(pair.d)
    const steps = thetaSubsumptionTrace(c, d, show)
    return { c: [c.head, ...c.body], d: [d.head, ...d.body], steps, engine: ilp.thetaSubsumes(c, d) !== null }
  }, [pair])
  const last = run.steps.length - 1
  const playback = usePlayback(run.steps.length, { fps: 60 })
  const { pause, seek } = playback
  useEffect(() => {
    pause()
    seek(0)
  }, [pair, pause, seek])
  const t = Math.min(playback.frame, last)
  const s = run.steps[t]

  const spec: DiagramSpec = useMemo(() => {
    const rowGap = 1.1
    const n = Math.max(run.c.length, run.d.length)
    const offset = (len: number) => ((n - len) * rowGap) / 2
    const mapped = new Set(s.assignment.map((j, i) => `${i}-${j}`))
    const nodes: DiagramNode[] = [
      ...run.c.map((lit, i) => ({
        id: `c${i}`,
        x: 0,
        y: offset(run.c.length) + i * rowGap,
        shape: 'box' as const,
        w: 5.4,
        h: 0.8,
        label: `${i === 0 ? 'head ' : ''}${show(lit)}`,
        tone: i < s.assignment.length ? 0 : ('ink' as const),
        state: s.literal === i ? ('active' as const) : i < s.assignment.length ? ('done' as const) : undefined,
      })),
      ...run.d.map((lit, j) => ({
        id: `d${j}`,
        x: 8,
        y: offset(run.d.length) + j * rowGap,
        shape: 'box' as const,
        w: 5.4,
        h: 0.8,
        label: `${j === 0 ? 'head ' : ''}${show(lit)}`,
        tone: s.assignment.includes(j) ? 0 : ('ink' as const),
        state: s.target === j ? ('active' as const) : undefined,
      })),
    ]
    const edges: DiagramEdge[] = s.assignment.map((j, i) => ({
      from: `c${i}:e`,
      to: `d${j}:w`,
      route: 'straight' as const,
      arrow: 'end' as const,
      tone: 0,
      highlight: true,
    }))
    if ((s.event === 'clash' || s.event === 'match') && s.literal !== null && s.target !== null) {
      if (!mapped.has(`${s.literal}-${s.target}`))
        edges.push({
          from: `c${s.literal}:e`,
          to: `d${s.target}:w`,
          route: 'straight',
          arrow: 'end',
          tone: 1,
          dashed: true,
          highlight: true,
        })
    }
    return { unit: 40, nodes, edges }
  }, [run, s])

  const theta = s.theta.length ? s.theta.map(([name, value]) => `${name} ↦ ${show(value)}`).join(', ') : '∅'
  const verdict = run.steps[last].event === 'subsumes' ? 'C θ-subsumes D' : 'C does not θ-subsume D'

  return (
    <FigureFrame
      width="fill"
      height="auto"
      exportFormats={[]}
      title="Searching for a substitution"
      playback={playback}
      controls={
        <>
          <Select
            label="clauses C and D"
            value={values.pair}
            options={PAIRS.map(({ value, label }) => ({ value, label }))}
            onChange={(v) => set({ pair: v })}
          />
          <div className="w-full">
            <Player controller={playback} stamp={(k) => `step ${Math.min(k, last)} of ${last}`} />
          </div>
        </>
      }
      readouts={[
        { label: 'θ so far', value: theta },
        { label: 'literals mapped', value: `${s.assignment.length} of ${run.c.length}` },
        {
          label: 'result',
          value: `${verdict} (${last} steps; engine agrees: ${run.engine === (run.steps[last].event === 'subsumes') ? 'yes' : 'no'})`,
        },
      ]}
      caption="Clause $C$ is on the left and clause $D$ on the right, heads first. Pick a pair and step through the search. Each step tries to map the current literal of $C$ (outlined) onto the next literal of $D$ with the same predicate, binding the variables of $C$ by one-way matching; the variables of $D$ are renamed apart and act as constants. A solid blue arrow is a literal already mapped; a dashed orange arrow is the attempt of this step. When a literal of $C$ has no target left, the search undoes the previous choice and tries that literal's next target."
    >
      <div className="mb-3 text-left font-prose text-[15px] leading-snug">{s.note}</div>
      <Diagram spec={spec} ariaLabel="Literals of C mapped onto literals of D by the substitution found so far" />
    </FigureFrame>
  )
}
