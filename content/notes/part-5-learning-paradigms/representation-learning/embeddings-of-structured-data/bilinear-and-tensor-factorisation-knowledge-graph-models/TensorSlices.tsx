import { useCallback, useMemo, useState } from 'react'
import palette from '@design/palette.json'
import { cartesian, heatmap } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useJob, useParams, Select } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { contentStage } from '@/workers/stage'
import { HOUSEHOLD, PEOPLE, RELATIONS } from '../_shared/family'
import type { SlicesInput, SlicesResult } from './slices.stage'

const N = PEOPLE.length
/** The relations the family graph uses: parentOf, marriedTo and siblingOf. */
const SHOWN = [0, 2, 3].map((value) => ({ value, label: RELATIONS[value] }))
/** The known triples as 0/1 slices, one per relation. */
const TRUTH = RELATIONS.map((_, r) =>
  PEOPLE.map((_h, h) => PEOPLE.map((_t, t) => (HOUSEHOLD.some((x) => x[0] === h && x[1] === r && x[2] === t) ? 1 : 0))),
)

/** The last finished result of a job, kept while a new one runs. */
function useLastResult<R>(result: R | undefined): R | undefined {
  const [held, setHeld] = useState<R | undefined>(undefined)
  if (result !== undefined && result !== held) setHeld(result)
  return result ?? held
}

/** Mean absolute difference between a predicted slice and the known one. */
const sliceError = (p: number[][], truth: number[][]) =>
  p.reduce((s, row, h) => s + row.reduce((a, v, t) => a + Math.abs(v - truth[h][t]), 0), 0) / (N * N)

/** The largest |σ(f(h, r, t)) − σ(f(t, r, h))| over all pairs: 0 for a model that is symmetric in head and tail. */
const asymmetry = (p: number[][]) => Math.max(...p.flatMap((row, h) => row.map((v, t) => Math.abs(v - p[t][h]))))

/**
 * The family graph as a stack of 0/1 matrices, one per relation, and the probabilities DistMult and ComplEx assign to
 * every (head, tail) pair of one relation after training on the known triples.
 */
export function TensorSlices() {
  const { values, set } = useParams({ relation: 0, dimension: 4, steps: 600, negatives: 16, l2: 0.001, seed: 4 })
  const { relation, dimension, steps, negatives, l2, seed } = values

  const stages = useMemo(() => {
    const input: SlicesInput = { dimension, steps, negatives, l2, seed }
    return [
      contentStage<undefined, SlicesResult>({
        name: 'training DistMult and ComplEx',
        module: 'bilinear-and-tensor-factorisation-knowledge-graph-models/slices',
        fn: 'tensorSlices',
        input: () => input,
      }),
    ]
  }, [dimension, steps, negatives, l2, seed])
  const job = useJob<SlicesResult>({ stages, inputs: [dimension, steps, negatives, l2, seed] })
  const result = useLastResult(job.phase === 'done' ? job.result : undefined)
  const stale = job.phase === 'running'

  const panel = useCallback(
    (m: number[][] | undefined, title: string, bar: boolean) => (fig: Figure) =>
      cartesian(
        m
          ? [
              heatmap([...m].reverse(), {
                ramp: palette.sequential,
                range: [0, 1],
                colourBar: bar,
                opacity: stale ? 0.5 : 1,
                cellText: (v, row, col) =>
                  `(${PEOPLE[N - 1 - row]}, ${RELATIONS[relation]}, ${PEOPLE[col]}): ${formatNumber(v, { digits: 3 })}`,
              }),
            ]
          : [],
        {
          figure: fig,
          title,
          x: {
            label: 'tail',
            limits: [-0.5, N - 0.5],
            format: (v) => PEOPLE[v] ?? '',
            ticks: { interval: 1, rotate: 90 },
            splitLine: false,
          },
          y: {
            label: 'head',
            limits: [-0.5, N - 0.5],
            format: (v) => PEOPLE[N - 1 - v] ?? '',
            ticks: { interval: 1 },
            splitLine: false,
          },
        },
      ),
    [relation, stale],
  )
  const buildTruth = useMemo(() => panel(TRUTH[relation], `known: ${RELATIONS[relation]}`, false), [panel, relation])
  const buildDistmult = useMemo(
    () => panel(result?.distmult.probabilities[relation], 'DistMult σ(f)', false),
    [panel, result, relation],
  )
  const buildComplex = useMemo(
    () => panel(result?.complex.probabilities[relation], 'ComplEx σ(f)', true),
    [panel, result, relation],
  )

  const fmt = (v: number | undefined) => (v === undefined || !Number.isFinite(v) ? '—' : formatNumber(v, { digits: 3 }))
  const dm = result?.distmult.probabilities[relation]
  const cx = result?.complex.probabilities[relation]

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Slices of the triple tensor, reconstructed"
      caption={`Ten people and three relations: 9 parentOf triples, and 6 marriedTo and 6 siblingOf triples stored in both directions. Each relation is a 10 × 10 slice of the triple tensor, rows the head and columns the tail. Left: the known triples. Middle and right: the probability $\\sigma(f(h, r, t))$ that DistMult and ComplEx assign to every pair after training on all 21 triples, in the worker, with the same dimension, steps and negatives. DistMult's score is unchanged when head and tail swap, so every slice it predicts is a symmetric matrix: for parentOf it must give a child the same probability of being the parent as the parent of being the child. ComplEx conjugates the tail, so it fits the one-way parentOf slice and the two-way marriedTo and siblingOf slices alike.${stale ? ` (Training: ${Math.round(100 * job.progress)}%.)` : ''}${job.phase === 'error' ? ` (Training failed: ${String(job.error)}.)` : ''}`}
      controls={
        <>
          <Select label="relation" value={relation} options={SHOWN} onChange={(v) => set({ relation: v })} />
          <NumberField
            label="dimension"
            value={dimension}
            onChange={(v) => set({ dimension: v })}
            min={1}
            max={32}
            integer
            ladder={[2, 4, 8, 16]}
          />
          <NumberField
            label="training steps"
            value={steps}
            onChange={(v) => set({ steps: v })}
            min={50}
            max={3000}
            integer
            ladder={[200, 600, 1500, 3000]}
          />
          <NumberField
            label="negatives per triple"
            value={negatives}
            onChange={(v) => set({ negatives: v })}
            min={1}
            max={64}
            integer
            ladder={[4, 8, 16, 32]}
          />
          <NumberField
            label="L2 penalty"
            value={l2}
            onChange={(v) => set({ l2: v })}
            min={1e-5}
            max={0.1}
            log
            ladder={[1e-4, 1e-3, 1e-2]}
          />
          <NumberField label="seed" value={seed} onChange={(v) => set({ seed: v })} min={0} max={999} integer />
        </>
      }
      readouts={[
        { label: 'slice error, DistMult', value: fmt(dm && sliceError(dm, TRUTH[relation])) },
        { label: 'slice error, ComplEx', value: fmt(cx && sliceError(cx, TRUTH[relation])) },
        { label: 'largest $|P(h, r, t) - P(t, r, h)|$, DistMult', value: fmt(dm && asymmetry(dm)) },
        { label: 'largest $|P(h, r, t) - P(t, r, h)|$, ComplEx', value: fmt(cx && asymmetry(cx)) },
        { label: 'filtered MRR, DistMult', value: fmt(result?.distmult.mrr) },
        { label: 'filtered MRR, ComplEx', value: fmt(result?.complex.mrr) },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-3">
        <ResponsiveChart className="min-w-0" square build={buildTruth} />
        <ResponsiveChart className="min-w-0" square build={buildDistmult} />
        <ResponsiveChart className="min-w-0" square build={buildComplex} />
      </div>
    </FigureFrame>
  )
}
