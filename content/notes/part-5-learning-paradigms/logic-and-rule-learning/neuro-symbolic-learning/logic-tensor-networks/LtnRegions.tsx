import { useCallback, useEffect, useMemo, useState } from 'react'
import { cartesian, heatmap, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  FigureFrame,
  NumberField,
  Player,
  ResponsiveChart,
  Toggle,
  useJob,
  useParams,
  usePlayback,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import palette from '@design/palette.json'
import { contentStage } from '@/workers/stage'
import type { LtnInput, LtnResult } from './ltn.stage'

const LIMITS: [number, number] = [-4, 4]
const fmt = (v: number | undefined) => (v !== undefined && Number.isFinite(v) ? formatNumber(v, { digits: 3 }) : '—')

/** The last finished result of a job, kept while a new one runs. */
function useLastResult<R>(result: R | undefined): R | undefined {
  const [held, setHeld] = useState<R | undefined>(undefined)
  if (result !== undefined && result !== held) setHeld(result)
  return result ?? held
}

/**
 * Two predicates of a Logic Tensor Network trained on 2-d points from a few labels and optional axioms, in the worker:
 * the truth of A(x) and of B(x) over the plane at the current step, and the truth of each axiom during training.
 */
export function LtnRegions() {
  const t = useTokens()
  const { values, set } = useParams({
    labelled: 5,
    exclusion: true as boolean,
    coverage: false as boolean,
    p: 2,
    steps: 300,
    rate: 0.05,
    seed: 1,
  })
  const { labelled, exclusion, coverage, p, steps, rate, seed } = values

  const stages = useMemo(() => {
    const input: LtnInput = { labelled, exclusion, coverage, p, steps, rate, seed }
    return [
      contentStage<undefined, LtnResult>({
        name: 'logic tensor network',
        module: 'logic-tensor-networks/ltn',
        fn: 'trainLtn',
        input: () => input,
      }),
    ]
  }, [labelled, exclusion, coverage, p, steps, rate, seed])
  const job = useJob<LtnResult>({ stages, inputs: [labelled, exclusion, coverage, p, steps, rate, seed] })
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

  const groups = useMemo(() => {
    if (!result) return []
    const take = (r: number) => ({
      x: result.x.filter((_, i) => result.role[i] === r),
      y: result.y.filter((_, i) => result.role[i] === r),
    })
    return [
      { name: 'unlabelled', ...take(-1), colour: t.muted, size: 4, opacity: 0.8 },
      { name: 'labelled A', ...take(0), colour: t.tab0, size: 8 },
      { name: 'labelled B', ...take(1), colour: t.tab1, size: 8 },
    ].filter((g) => g.x.length > 0)
  }, [result, t])

  const panel = useCallback(
    (which: 'a' | 'b', title: string) => (fig: Figure) => {
      const field = result?.[which][k]
      return cartesian(
        [
          ...(result && field
            ? [
                heatmap(field, {
                  x: result.axis,
                  y: result.axis,
                  ramp: palette.sequential,
                  range: [0, 1],
                  label: 'truth value',
                  opacity: stale ? 0.5 : 1,
                }),
              ]
            : []),
          ...(groups.length ? [points(groups)] : []),
        ],
        {
          figure: fig,
          title,
          aspect: 'equal',
          legend: false,
          x: { label: 'x₁', limits: LIMITS },
          y: { label: 'x₂', limits: LIMITS },
        },
      )
    },
    [result, k, groups, stale],
  )
  const buildA = useMemo(() => panel('a', 'truth of A(x)'), [panel])
  const buildB = useMemo(() => panel('b', 'truth of B(x)'), [panel])

  const buildAxioms = useCallback(
    (fig: Figure) => {
      const colours = [t.tab0, t.tab1, t.tab2, t.tab3]
      return cartesian(
        [
          lines([
            ...(result
              ? result.axioms.map((name, a) => ({
                  name,
                  x: result.frames,
                  y: result.truth[a] ?? [],
                  colour: colours[a % colours.length],
                  width: 2,
                }))
              : []),
            {
              name: 'aggregate satisfaction',
              x: result ? result.frames : [],
              y: result ? result.satisfaction : [],
              colour: t.fg,
              width: 2,
              dash: 'dashed',
            },
            { name: 'now', x: [step, step], y: [0, 1], colour: t.muted, dash: 'dotted', width: 1 },
          ]),
        ],
        {
          figure: fig,
          title: 'truth of each axiom during training',
          x: { label: 'Adam step', limits: [0, Math.max(1, steps)] },
          y: { label: 'truth value', limits: [0, 1] },
        },
      )
    },
    [result, step, steps, t],
  )

  const share = (test: (a: number, b: number) => boolean) => {
    const a = result?.a[k]
    const b = result?.b[k]
    if (!a || !b) return Number.NaN
    let hit = 0
    let all = 0
    a.forEach((row, r) =>
      row.forEach((v, c) => {
        all += 1
        if (test(v, b[r]?.[c] ?? 0)) hit += 1
      }),
    )
    return hit / all
  }
  return (
    <FigureFrame
      width="fill"
      height="auto"
      playback={playback}
      title="A Logic Tensor Network on labelled and unlabelled points"
      caption={`150 points in three Gaussian blobs. A few points of the first blob are labelled A (blue) and a few of the second B (orange); the rest, grey, carry no label. The predicates $A(x)$ and $B(x)$ are two small networks (one hidden layer of 16 tanh units, sigmoid output) trained in the worker by Adam to maximise the satisfaction of the knowledge base: the product t-norm, the Reichenbach implication, the p-mean error with the chosen $p$ for "for all", and the axioms' truths combined by the p-mean error with $p = 2$. The labels alone are satisfied by making both predicates true over large overlapping regions. The axiom "A implies not B" (on by default) forces the two regions apart, and "every point is A or B" removes the region where neither holds, which claims the unlabelled third blob for one of them. Play or scrub the steps to watch the regions form. Training length and rate are typed fields.${stale ? ` (Training: ${Math.round(100 * job.progress)}%.)` : ''}${job.phase === 'error' ? ` (Training failed: ${String(job.error)}.)` : ''}`}
      controls={
        <>
          <Toggle label="axiom: A implies not B" value={exclusion} onChange={(v) => set({ exclusion: v })} />
          <Toggle label="axiom: every point is A or B" value={coverage} onChange={(v) => set({ coverage: v })} />
          <NumberField
            label="labelled points per class"
            value={labelled}
            onChange={(v) => set({ labelled: v })}
            min={1}
            max={50}
            step={1}
            integer
          />
          <NumberField
            label="p of the p-mean error"
            value={p}
            onChange={(v) => set({ p: v })}
            min={1}
            max={20}
            step={1}
            ladder={[1, 2, 4, 8]}
          />
          <NumberField
            label="Adam steps"
            value={steps}
            onChange={(v) => set({ steps: v })}
            min={10}
            max={3000}
            step={10}
            integer
            ladder={[100, 300, 1000]}
          />
          <NumberField
            label="learning rate"
            value={rate}
            onChange={(v) => set({ rate: v })}
            min={0.001}
            max={1}
            step={0.005}
            ladder={[0.01, 0.05, 0.2]}
          />
          <NumberField label="seed" value={seed} onChange={(v) => set({ seed: v })} min={1} max={999} integer />
          <div className="w-full">
            <Player controller={playback} stamp={() => `step ${step}`} />
          </div>
        </>
      }
      readouts={[
        { label: 'step', value: String(step) },
        { label: 'aggregate satisfaction', value: fmt(result?.satisfaction[k]) },
        { label: 'share of the plane where A and B both exceed 0.5', value: fmt(share((a, b) => a > 0.5 && b > 0.5)) },
        { label: 'share where neither exceeds 0.5', value: fmt(share((a, b) => a <= 0.5 && b <= 0.5)) },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" square build={buildA} />
        <ResponsiveChart className="min-w-0" square build={buildB} />
      </div>
      <ResponsiveChart aspect={720 / 240} narrowAspect={1.4} build={buildAxioms} />
    </FigureFrame>
  )
}
