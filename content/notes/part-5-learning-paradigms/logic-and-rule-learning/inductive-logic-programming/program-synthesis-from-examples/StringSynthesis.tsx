import { useCallback, useMemo } from 'react'
import { cartesian, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, Select, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from '@/components/ui/table'
import { cn } from '@/lib/utils'
import {
  atomText,
  countByLength,
  runStringProgram,
  topPrograms,
  versionSpace,
  type StringExample,
} from '../_shared/string-synthesis'

const TASKS: Record<'names' | 'dates' | 'emails', { label: string; examples: StringExample[] }> = {
  names: {
    label: 'names to “Last, F.”',
    examples: [
      { input: 'jane doe', output: 'Doe, J.' },
      { input: 'alan turing', output: 'Turing, A.' },
      { input: 'grace brewster hopper', output: 'Hopper, G.' },
      { input: 'ada lovelace', output: 'Lovelace, A.' },
      { input: 'john von neumann', output: 'Neumann, J.' },
    ],
  },
  dates: {
    label: 'ISO dates to day/month/year',
    examples: [
      { input: '2026-10-17', output: '17/10/2026' },
      { input: '1999-01-01', output: '01/01/1999' },
      { input: '2024-02-29', output: '29/02/2024' },
      { input: '1969-07-20', output: '20/07/1969' },
    ],
  },
  emails: {
    label: 'e-mail addresses to names',
    examples: [
      { input: 'jane.doe@example.com', output: 'Jane Doe' },
      { input: 'alan.turing@cam.ac.uk', output: 'Alan Turing' },
      { input: 'grace.hopper@navy.mil', output: 'Grace Hopper' },
      { input: 'ada.lovelace@analytical.org', output: 'Ada Lovelace' },
    ],
  },
}

type TaskName = keyof typeof TASKS
type Ranking = 'fewest-atoms' | 'fewest-constants'
const TASK_OPTIONS = (Object.keys(TASKS) as TaskName[]).map((k) => ({ value: k, label: TASKS[k].label }))
const RANKINGS: { value: Ranking; label: string }[] = [
  { value: 'fewest-atoms', label: 'fewest atoms' },
  { value: 'fewest-constants', label: 'fewest constant characters' },
]

/** Programming by example: the version space of string programs as examples arrive, and the top-ranked programs. */
export function StringSynthesis() {
  const tk = useTokens()
  const { values: state, set } = useParams({
    task: 'names' as TaskName,
    given: 1,
    ranking: 'fewest-constants' as Ranking,
  })
  const { examples } = TASKS[state.task]
  const given = examples.slice(0, state.given)
  const space = useMemo(() => versionSpace(given), [state.task, state.given]) // eslint-disable-line react-hooks/exhaustive-deps
  const counts = useMemo(() => countByLength(space), [space])
  const top = useMemo(() => topPrograms(space, 5, state.ranking), [space, state.ranking])
  const total = counts.reduce((s, x) => s + x, 0)
  const best = top[0]

  const lengths = counts.map((c, k) => ({ k, c })).filter(({ c }) => c > 0)
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          points([
            {
              name: 'programs of each length',
              x: lengths.map((l) => l.k),
              y: lengths.map((l) => l.c),
              colour: tk.tab0,
            },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'atoms in the program', limits: [0, 11], ticks: { interval: 1 } },
          y: { label: 'consistent programs', scale: 'log', limits: [0.5, 2e5] },
        },
      ),
    [lengths, tk],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Programs consistent with the examples so far"
      controls={
        <>
          <Select label="task" value={state.task} options={TASK_OPTIONS} onChange={(v) => set({ task: v })} />
          <NumberField
            label="examples given"
            value={state.given}
            onChange={(v) => set({ given: v })}
            min={1}
            max={3}
            step={1}
            integer
            ladder={[1, 2, 3]}
            slider={false}
          />
          <Select label="ranking" value={state.ranking} options={RANKINGS} onChange={(v) => set({ ranking: v })} />
        </>
      }
      readouts={[
        { label: 'consistent programs', value: formatNumber(total) },
        { label: 'version-space graph', value: `${space.nodes.length} nodes, ${space.edges.length} edges` },
        { label: 'top program', value: best ? best.atoms.map(atomText).join(' + ') : 'none' },
      ]}
      caption="The language: a program concatenates atoms, each a constant string, a token of the input (a run of letters or digits, counted from the start, or from the end when negative) with a case change, or a token's first character. The version space of the given examples is a graph over output positions whose paths are the consistent programs; the plot counts them by length on a log scale. Pick a task, add examples one at a time, and switch the ranking: with one example the cheapest program by number of atoms is the output itself as a constant. Rows below the line are held out: the top program's output is compared with the expected one."
    >
      <div className="grid gap-3 md:grid-cols-[minmax(0,0.9fr)_minmax(0,1.1fr)]">
        <ResponsiveChart aspect={1.1} build={build} />
        <div className="overflow-auto">
          <Table className="text-xs">
            <TableHeader>
              <TableRow>
                <TableHead>input</TableHead>
                <TableHead>expected</TableHead>
                <TableHead>top program gives</TableHead>
              </TableRow>
            </TableHeader>
            <TableBody>
              {examples.map((e, i) => {
                const out = best ? runStringProgram(best.atoms, e.input) : null
                const ok = out === e.output
                return (
                  <TableRow key={e.input} className={cn(i === state.given && 'border-t-2 border-foreground')}>
                    <TableCell className="font-mono">{e.input}</TableCell>
                    <TableCell className="font-mono">{e.output}</TableCell>
                    <TableCell className={cn('font-mono', !ok && 'font-semibold text-destructive')}>
                      {i < state.given ? 'given' : (out ?? '(undefined)')}
                      {i >= state.given && (ok ? ' ✓' : ' ✗')}
                    </TableCell>
                  </TableRow>
                )
              })}
            </TableBody>
          </Table>
          <div className="mt-3 text-xs text-muted-foreground">top programs ({state.ranking.replace('-', ' ')})</div>
          <ol className="font-mono text-xs leading-relaxed">
            {top.map((p, i) => (
              <li key={i}>
                {i + 1}. {p.atoms.map(atomText).join(' + ')}
              </li>
            ))}
          </ol>
        </div>
      </div>
    </FigureFrame>
  )
}
