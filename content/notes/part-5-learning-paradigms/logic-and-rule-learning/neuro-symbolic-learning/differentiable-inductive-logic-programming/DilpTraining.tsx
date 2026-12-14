import { useCallback, useEffect, useMemo, useState } from 'react'
import { cartesian, heatmap, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  FigureFrame,
  NumberField,
  Player,
  ResponsiveChart,
  useJob,
  useParams,
  usePlayback,
  useTokens,
  Choice,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import palette from '@design/palette.json'
import { contentStage } from '@/workers/stage'
import { type FamilyTask, PEOPLE } from '../_shared/family'
import type { DilpInput, DilpResult } from './dilp.stage'

const TASKS: { value: FamilyTask; label: string }[] = [
  { value: 'grandparent', label: 'grandparent' },
  { value: 'ancestor', label: 'ancestor (recursive)' },
]
const N = PEOPLE.length
/** Heatmap rows run bottom-up, so row r shows the person N − 1 − r and Ann sits at the top. */
const ROWS = Array.from({ length: N }, (_, r) => r)
const COLUMNS = Array.from({ length: N }, (_, c) => c)
const personOfRow = (r: number) => PEOPLE[N - 1 - Math.round(r)] ?? ''
const personOfColumn = (c: number) => PEOPLE[Math.round(c)] ?? ''
const fmt = (v: number) => (Number.isFinite(v) ? formatNumber(v, { digits: 3 }) : '—')

/** The last finished result of a job, kept while a new one runs. */
function useLastResult<R>(result: R | undefined): R | undefined {
  const [held, setHeld] = useState<R | undefined>(undefined)
  if (result !== undefined && result !== held) setHeld(result)
  return result ?? held
}

/**
 * Differentiable ILP learning grandparent or ancestor on the family database, trained in the worker and scrubbed with
 * a player: the softmax probabilities of each template's leading candidate clauses, and the valuation of the target
 * relation over all 49 pairs of people at the current step.
 */
export function DilpTraining() {
  const t = useTokens()
  const { values, set } = useParams({
    task: 'grandparent' as FamilyTask,
    steps: 200,
    rate: 0.1,
    noise: 0,
    seed: 1,
  })
  const { task, steps, rate, noise, seed } = values

  const stages = useMemo(() => {
    const input: DilpInput = { task, steps, rate, noise, seed }
    return [
      contentStage<undefined, DilpResult>({
        name: 'differentiable ILP',
        module: 'differentiable-inductive-logic-programming/dilp',
        fn: 'trainDilp',
        input: () => input,
      }),
    ]
  }, [task, steps, rate, noise, seed])
  const job = useJob<DilpResult>({ stages, inputs: [task, steps, rate, noise, seed] })
  const result = useLastResult(job.phase === 'done' ? job.result : undefined)
  const stale = job.phase === 'running'

  const frames = result ? result.frames.length : 1
  const playback = usePlayback(frames, { fps: 60 })
  const { pause, seek } = playback
  useEffect(() => {
    pause()
    seek(0)
  }, [result, pause, seek])
  const k = Math.min(playback.frame, frames - 1)
  const step = result ? (result.frames[k] ?? 0) : 0

  const series = useMemo(() => {
    if (!result) return []
    const colours = [t.tab0, t.tab1, t.tab2, t.tab3, t.tab4, t.tab5, t.tab6, t.tab7]
    let c = 0
    return result.slots.flatMap((slot, s) =>
      slot.clauses.map((text, i) => ({
        name: result.slots.length > 1 ? `template ${s + 1}: ${text}` : text,
        x: result.frames,
        y: slot.probability[i] ?? [],
        colour: colours[c++ % colours.length],
        width: 2,
        dash: s === 0 ? ('solid' as const) : ('dashed' as const),
      })),
    )
  }, [result, t])

  const buildProbabilities = useCallback(
    (fig: Figure) =>
      cartesian(
        [lines([...series, { name: 'now', x: [step, step], y: [0, 1], colour: t.muted, dash: 'dotted', width: 1 }])],
        {
          figure: fig,
          title: 'softmax probability of the leading candidate clauses',
          x: { label: 'Adam step', limits: [0, Math.max(1, steps)] },
          y: { label: 'probability', limits: [0, 1] },
        },
      ),
    [series, step, steps, t],
  )

  const cells = useMemo(() => {
    const v = result?.valuation[k]
    if (!v) return null
    return ROWS.map((r) => v[N - 1 - r] ?? [])
  }, [result, k])
  const marks = useMemo(() => {
    const pos = { x: [] as number[], y: [] as number[] }
    const flip = { x: [] as number[], y: [] as number[] }
    if (!result) return { pos, flip }
    result.clean.forEach((row, i) =>
      row.forEach((label, j) => {
        if (label === 1) {
          pos.x.push(j)
          pos.y.push(N - 1 - i)
        }
      }),
    )
    for (const [i, j] of result.flipped) {
      flip.x.push(j)
      flip.y.push(N - 1 - i)
    }
    return { pos, flip }
  }, [result])

  const buildValuation = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          ...(cells
            ? [
                heatmap(cells, {
                  x: COLUMNS,
                  y: ROWS,
                  smooth: 'cells',
                  ramp: palette.sequential,
                  range: [0, 1],
                  label: `${task}(X, Y)`,
                  opacity: stale ? 0.5 : 1,
                  cellText: (v, r, c) => `${task}(${personOfRow(r)}, ${personOfColumn(c)}): ${v.toFixed(3)}`,
                }),
              ]
            : []),
          ...(marks.pos.x.length
            ? [points([{ name: 'true pair', ...marks.pos, colour: t.fg, symbol: 'diamond', size: 9 }])]
            : []),
          ...(marks.flip.x.length
            ? [points([{ name: 'flipped label', ...marks.flip, colour: t.tab3, symbol: 'triangle', size: 11 }])]
            : []),
        ],
        {
          figure: fig,
          title: `valuation of ${task}(X, Y) after forward chaining`,
          legend: false,
          x: { label: 'Y', limits: [-0.5, N - 0.5], format: personOfColumn, ticks: { interval: 1 } },
          y: { label: 'X', limits: [-0.5, N - 0.5], format: personOfRow, ticks: { interval: 1 } },
        },
      ),
    [cells, marks, task, stale, t],
  )

  const program = result ? result.program.map((c) => `${c.text} (p = ${fmt(c.probability)})`).join('; ') : '—'
  return (
    <FigureFrame
      width="fill"
      height="auto"
      playback={playback}
      title="Differentiable ILP on the family database"
      caption={`The family of the inductive logic programming notes (Ann is the parent of Bob and Cid; Bob of Dee and Eve; Cid of Fay; Eve of Gus; Ann, Cid, Dee, Eve and Fay are female) with all 49 ordered pairs labelled for the target relation under the closed-world assumption. Each template's candidates are every safe clause of at most two body atoms over the language${result ? ` (${result.slots.map((s) => s.candidates).join(' and ')} candidates)` : ''}; a softmax over learned weights mixes them. The valuation is forward-chained ${task === 'grandparent' ? 'one step' : 'four steps'} with the product as conjunction and the maximum over the existential variable, and the cross-entropy of the labels is minimised by Adam in the worker (omai-engine combines each step with the previous valuation by the elementwise maximum rather than the probabilistic sum). Play or scrub the steps. Top: the probabilities of the four candidates each template ends with as most probable (dashed lines belong to the second template). Bottom: the truth value the soft program gives target(X, Y) at the current step; ink diamonds mark the pairs for which the relation truly holds and amber triangles the labels flipped at random. With clean labels the grandparent rule wins within a few dozen steps. A tenth of flipped labels lowers its probability but usually leaves it the winner; ancestor, which needs recursion, is easier to derail into a non-recursive rule. Training length and rate are typed fields.${stale ? ` (Training: ${Math.round(100 * job.progress)}%.)` : ''}${job.phase === 'error' ? ` (Training failed: ${String(job.error)}.)` : ''}`}
      controls={
        <>
          <Choice
            label="target relation"
            value={task}
            options={TASKS}
            onChange={(v) => set({ task: v })}
            width="auto"
          />
          <NumberField
            label="Adam steps"
            value={steps}
            onChange={(v) => set({ steps: v })}
            min={10}
            max={2000}
            step={10}
            integer
            ladder={[100, 200, 500]}
          />
          <NumberField
            label="learning rate"
            value={rate}
            onChange={(v) => set({ rate: v })}
            min={0.001}
            max={2}
            step={0.01}
            ladder={[0.03, 0.1, 0.3]}
          />
          <NumberField
            label="fraction of labels flipped"
            value={noise}
            onChange={(v) => set({ noise: v })}
            min={0}
            max={0.4}
            step={0.02}
            ladder={[0, 0.1, 0.2]}
          />
          <NumberField label="seed" value={seed} onChange={(v) => set({ seed: v })} min={1} max={999} integer />
          <div className="w-full">
            <Player controller={playback} stamp={() => `step ${step}`} />
          </div>
        </>
      }
      readouts={[
        { label: 'step', value: String(step) },
        { label: 'cross-entropy', value: fmt(result ? (result.loss[k] ?? Number.NaN) : Number.NaN) },
        { label: 'flipped labels', value: result ? String(result.flipped.length) : '—' },
        { label: 'program extracted at the end', value: program },
        { label: 'its accuracy on the clean labels', value: fmt(result ? result.accuracy : Number.NaN) },
      ]}
    >
      <ResponsiveChart aspect={720 / 300} narrowAspect={1.1} build={buildProbabilities} />
      <div className="mx-auto w-full max-w-md">
        <ResponsiveChart square build={buildValuation} />
      </div>
    </FigureFrame>
  )
}
