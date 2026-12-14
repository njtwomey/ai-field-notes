import { useCallback, useEffect } from 'react'
import { cartesian, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, Player, ResponsiveChart, usePlayback, useParams, useTokens, Select } from 'omai-render/react'
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from '@/components/ui/table'
import { cn } from '@/lib/utils'
import {
  allInstances,
  candidateEliminationTrace,
  conjunctionText,
  instanceText,
  members as versionSpaceMembers,
  vote as versionSpaceVote,
  type AttributeInstance,
  type AttributeSpace,
  type CandidateEliminationStep,
  type Hypothesis,
  type LabelledInstance,
} from './versionSpace'

/** Four attributes of a day; the concept is "a good day for a picnic". */
const SPACE: AttributeSpace = {
  names: ['sky', 'temp', 'humidity', 'wind'],
  values: [
    ['sunny', 'cloudy', 'rainy'],
    ['warm', 'cold'],
    ['normal', 'high'],
    ['weak', 'strong'],
  ],
}

const CLEAN: LabelledInstance[] = [
  { x: [0, 0, 0, 0], positive: true },
  { x: [0, 0, 1, 0], positive: true },
  { x: [2, 1, 1, 1], positive: false },
  { x: [0, 1, 1, 0], positive: true },
  { x: [1, 0, 0, 0], positive: false },
  { x: [0, 0, 0, 1], positive: false },
]

const PRESETS: Record<string, { label: string; examples: LabelledInstance[] }> = {
  clean: { label: 'six noise-free examples', examples: CLEAN },
  negativesFirst: { label: 'the same six, negatives first', examples: [2, 4, 5, 0, 1, 3].map((i) => CLEAN[i]) },
  mislabelled: {
    label: 'a repeated day with the opposite label',
    examples: [...CLEAN, { x: [0, 1, 1, 0], positive: false }],
  },
  disjunctive: {
    label: 'target: sky = sunny or wind = weak',
    examples: [
      { x: [0, 0, 0, 1], positive: true },
      { x: [2, 0, 0, 0], positive: true },
      { x: [1, 0, 0, 1], positive: false },
    ],
  },
}

const COLUMNS = ['sunny warm', 'sunny cold', 'cloudy warm', 'cloudy cold', 'rainy warm', 'rainy cold']
const ROWS = ['normal weak', 'normal strong', 'high weak', 'high strong']
const cell = (x: AttributeInstance) => ({ col: x[0] * 2 + x[1], row: x[2] * 2 + x[3] })
const INSTANCES = allInstances(SPACE)

// Each preset's trace, and the version space and its vote on the 24 days at each step, are computed on first use and
// kept (at most 8 steps per preset, 109 hypotheses, 24 days).
type StepView = {
  members: Hypothesis[]
  votes: { x: AttributeInstance; verdict: ReturnType<typeof versionSpaceVote> }[]
}
const TRACES = new Map<string, CandidateEliminationStep[]>()
const VIEWS = new Map<string, StepView>()
function traceOf(preset: string): CandidateEliminationStep[] {
  let states = TRACES.get(preset)
  if (!states) {
    states = candidateEliminationTrace(SPACE, PRESETS[preset].examples)
    TRACES.set(preset, states)
  }
  return states
}
function viewOf(preset: string, t: number, s: CandidateEliminationStep): StepView {
  const key = `${preset}/${t}`
  let view = VIEWS.get(key)
  if (!view) {
    const members = versionSpaceMembers(SPACE, s)
    view = { members, votes: INSTANCES.map((x) => ({ x, verdict: versionSpaceVote(SPACE, s, members.length, x) })) }
    VIEWS.set(key, view)
  }
  return view
}

const PRESET_OPTIONS = Object.entries(PRESETS).map(([value, p]) => ({ value, label: p.label }))

/** Candidate elimination, one example per step: the S and G boundaries and how the version space labels every day. */
export function CandidateEliminationStepper() {
  const tk = useTokens()
  const { values, set } = useParams({ preset: 'clean' as string })
  const examples = PRESETS[values.preset].examples
  const states = traceOf(values.preset)
  const last = states.length - 1
  // One position per example used; the walk-through goes back to step 0 when the sequence changes.
  const playback = usePlayback(states.length, { fps: 60 })
  const { pause, seek } = playback
  useEffect(() => {
    pause()
    seek(0)
  }, [values.preset, pause, seek])
  const t = Math.min(playback.frame, last)
  const s = states[t]
  const { members, votes } = viewOf(values.preset, t, s)
  const layer = (verdict: string) => {
    const pts = votes.filter((v) => v.verdict === verdict).map((v) => cell(v.x))
    return { x: pts.map((p) => p.col), y: pts.map((p) => p.row) }
  }
  const positive = layer('positive')
  const negative = layer('negative')
  const disagree = layer('disagree')
  const seen = examples.slice(0, s.seen).map((e, i) => ({ ...cell(e.x), label: `${i + 1}${e.positive ? '+' : '−'}` }))

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          points([
            { name: 'all say positive', ...positive, colour: tk.tab0, size: 18 },
            { name: 'all say negative', ...negative, colour: tk.tab1, size: 18 },
            { name: 'they disagree', ...disagree, colour: tk.tab2, size: 18 },
          ]),
          points([
            {
              name: 'examples used',
              x: seen.map((p) => p.col),
              y: seen.map((p) => p.row),
              labels: seen.map((p) => p.label),
              colour: tk.fg,
              size: 7,
            },
          ]),
        ],
        {
          figure: fig,
          x: {
            label: 'sky and temperature',
            limits: [-0.5, COLUMNS.length - 0.5],
            ticks: { interval: 1 },
            // Two lines per column label, so all six fit across the grid.
            format: (v) => (Number.isInteger(v) ? (COLUMNS[v] ?? '').replace(' ', '\n') : ''),
          },
          y: {
            label: 'humidity and wind',
            limits: [-0.5, ROWS.length - 0.5],
            ticks: { interval: 1 },
            format: (v) => (Number.isInteger(v) ? (ROWS[v] ?? '') : ''),
          },
        },
      ),
    [positive, negative, disagree, seen, tk],
  )

  const event = s.event
  const what =
    event.kind === 'start'
      ? 'Start: S holds only the empty hypothesis ∅, which covers nothing, and G holds ⟨?, ?, ?, ?⟩, which covers everything. Every hypothesis lies between them.'
      : event.kind === 'positive'
        ? `Example ${event.example + 1} is positive. ${event.droppedFromG.length ? `G loses ${event.droppedFromG.map((h) => conjunctionText(h)).join(', ')}, which exclude it. ` : 'Every member of G covers it. '}${event.generalised.length ? event.generalised.map((g) => `S member ${conjunctionText(g.from)} is generalised just enough to cover it: ${g.to.length ? g.to.map((h) => conjunctionText(h)).join(', ') : 'no generalisation stays below G, so it is dropped'}.`).join(' ') : 'S already covers it.'}`
        : `Example ${event.example + 1} is negative. ${event.droppedFromS.length ? `S loses ${event.droppedFromS.map((h) => conjunctionText(h)).join(', ')}, which covers it. ` : 'No member of S covers it. '}${event.specialised.length ? event.specialised.map((g) => `G member ${conjunctionText(g.from)} covers it and is replaced by its minimal specialisations that exclude it and stay above S: ${g.to.length ? g.to.map((h) => conjunctionText(h)).join(', ') : 'none'}.`).join(' ') : 'No member of G covers it.'}`

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Candidate elimination on the picnic table"
      playback={playback}
      controls={
        <>
          <Select
            label="training sequence"
            value={values.preset}
            options={PRESET_OPTIONS}
            onChange={(v) => set({ preset: v })}
          />
          <div className="w-full">
            <Player controller={playback} stamp={(k) => `examples used: ${Math.min(k, last)} of ${last}`} />
          </div>
        </>
      }
      readouts={[
        { label: 'S', value: s.S.length ? s.S.map((h) => conjunctionText(h)).join('  ') : '∅ (empty set)' },
        { label: 'G', value: s.G.length ? s.G.map((h) => conjunctionText(h)).join('  ') : '∅ (empty set)' },
        { label: 'hypotheses in the version space', value: `${members.length} of 109` },
        {
          label: 'days labelled unanimously',
          value: `${positive.x.length} positive, ${negative.x.length} negative, ${disagree.x.length} in dispute`,
        },
      ]}
      caption="Pick a training sequence and step through it. Each step uses one example. The grid shows all 24 possible days, coloured by how the hypotheses still in the version space label them: every one says positive, every one says negative, or they disagree. Numbered marks are the examples used so far. The version space contains exactly the conjunctions above some member of S and below some member of G."
    >
      <div className="mb-3 text-left font-prose text-[15px] leading-snug">
        {what}
        {s.collapsed ? ' A boundary is empty: no conjunction is consistent with the examples.' : ''}
      </div>
      <div className="grid gap-4 md:grid-cols-[minmax(0,1.3fr)_minmax(0,1fr)]">
        <ResponsiveChart className="min-w-0" aspect={1.3} build={build} />
        {/* not-prose and the size on the wrapper: the note's prose table rule sets the table's own size (0.95em). */}
        <div className="not-prose min-w-0 overflow-x-auto font-sans text-xs">
          <Table>
            <TableHeader>
              <TableRow>
                <TableHead>#</TableHead>
                <TableHead className="whitespace-normal">day ({SPACE.names.join(', ')})</TableHead>
                <TableHead>label</TableHead>
              </TableRow>
            </TableHeader>
            <TableBody>
              {examples.map((e, i) => (
                <TableRow
                  key={i}
                  className={cn(i >= s.seen && 'text-muted-foreground', i === s.seen - 1 && 'bg-muted font-semibold')}
                >
                  <TableCell>{i + 1}</TableCell>
                  <TableCell className="font-mono whitespace-normal">{instanceText(e.x, SPACE)}</TableCell>
                  <TableCell>{e.positive ? 'yes' : 'no'}</TableCell>
                </TableRow>
              ))}
            </TableBody>
          </Table>
          {members.length > 0 && members.length <= 16 && (
            <div className="mt-2 text-xs">
              <div className="text-muted-foreground">the version space</div>
              <div className="font-mono">{members.map((h) => conjunctionText(h)).join('  ')}</div>
            </div>
          )}
        </div>
      </div>
    </FigureFrame>
  )
}
