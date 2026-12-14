import { useCallback, useMemo, useState } from 'react'
import { cartesian, histogram, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useJob, useParams, useTokens, Select } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { contentStage } from '@/workers/stage'
import type { PatternsInput, PatternsResult } from './patterns.stage'

/** Short names of the kinship relations, in the generator's order. */
const SHORT = ['parent', 'child', 'spouse', 'sibling', 'grandparent', 'aunt/uncle']
const RELATION_OPTIONS = SHORT.map((label, value) => ({ value, label }))
const CIRCLE = Array.from({ length: 129 }, (_, k) => (2 * Math.PI * k) / 128)

/** The last finished result of a job, kept while a new one runs. */
function useLastResult<R>(result: R | undefined): R | undefined {
  const [held, setHeld] = useState<R | undefined>(undefined)
  if (result !== undefined && result !== held) setHeld(result)
  return result ?? held
}

/**
 * TransE against RotatE on a synthetic kinship graph with six relations, two of them symmetric (spouse, sibling) and
 * two inverse to each other (parent, child): held-out accuracy per relation, and the phases RotatE learns.
 */
export function RelationPatterns() {
  const t = useTokens()
  const { values, set } = useParams({
    dimension: 8,
    steps: 600,
    margin: 6,
    negatives: 8,
    observed: 0.8,
    seed: 3,
    relation: 0,
    compare: 1,
  })
  const { dimension, steps, margin, negatives, observed, seed, relation, compare } = values

  const stages = useMemo(() => {
    const input: PatternsInput = { dimension, steps, margin, negatives, observed, seed }
    return [
      contentStage<undefined, PatternsResult>({
        name: 'training TransE and RotatE',
        module: 'translational-and-rotational-knowledge-graph-models/patterns',
        fn: 'relationPatterns',
        input: () => input,
      }),
    ]
  }, [dimension, steps, margin, negatives, observed, seed])
  const job = useJob<PatternsResult>({ stages, inputs: [dimension, steps, margin, negatives, observed, seed] })
  const result = useLastResult(job.phase === 'done' ? job.result : undefined)
  const stale = job.phase === 'running'

  const buildBars = useCallback(
    (fig: Figure) => {
      const layers = result
        ? (['transe', 'rotate'] as const).map((m, j) => {
            const offset = j === 0 ? -0.2 : 0.2
            const ks = SHORT.map((_, k) => k).filter((k) => Number.isFinite(result[m].perRelation[k]))
            return histogram(
              ks.map((k) => k + offset),
              {
                bins: ks.flatMap((k) => [k + offset - 0.18, k + offset + 0.18]),
                weights: ks.map((k) => result[m].perRelation[k]),
                name: m === 'transe' ? 'TransE' : 'RotatE',
                colour: j === 0 ? t.tab0 : t.tab1,
                opacity: stale ? 0.4 : 0.85,
              },
            )
          })
        : []
      return cartesian(layers, {
        figure: fig,
        title: 'held-out filtered MRR by relation',
        x: { format: (v) => SHORT[v] ?? '', ticks: { interval: 1 }, limits: [-0.6, SHORT.length - 0.4] },
        y: { label: 'MRR', limits: [0, 1] },
      })
    },
    [result, stale, t],
  )

  const buildCircle = useCallback(
    (fig: Figure) => {
      const phases = (k: number) => result?.rotate.relations[k] ?? []
      const a = phases(relation)
      const b = phases(compare)
      return cartesian(
        [
          lines([
            { x: CIRCLE.map(Math.cos), y: CIRCLE.map(Math.sin), colour: t.muted, width: 1 },
            { x: [-1.15, 1.15], y: [0, 0], colour: t.muted, width: 0.5, dash: 'dotted' },
          ]),
          ...(a.length > 0
            ? [
                points([
                  {
                    name: SHORT[relation],
                    x: a.map(Math.cos),
                    y: a.map(Math.sin),
                    colour: t.tab1,
                    size: 10,
                    labels: a.map((_, i) => String(i + 1)),
                    labelPosition: 'right' as const,
                    opacity: stale ? 0.4 : 1,
                  },
                  ...(compare !== relation && b.length > 0
                    ? [
                        {
                          name: SHORT[compare],
                          x: b.map(Math.cos),
                          y: b.map(Math.sin),
                          colour: t.tab2,
                          symbol: 'triangle',
                          size: 10,
                          labels: b.map((_, i) => String(i + 1)),
                          labelPosition: 'left' as const,
                          opacity: stale ? 0.4 : 1,
                        },
                      ]
                    : []),
                ]),
              ]
            : []),
        ],
        {
          figure: fig,
          title: 'RotatE phases, one point per coordinate',
          aspect: 'equal',
          x: { label: '$\\cos \\theta$', limits: [-1.3, 1.3] },
          y: { label: '$\\sin \\theta$', limits: [-1.3, 1.3] },
        },
      )
    },
    [result, relation, compare, stale, t],
  )

  const offAxis = (k: number) => {
    const ph = result?.rotate.relations[k]
    return ph && ph.length > 0 ? Math.max(...ph.map((v) => Math.abs(Math.sin(v)))) : Number.NaN
  }
  const translation = (k: number) => result?.transe.relations[k]?.[0] ?? Number.NaN
  const fmt = (v: number) => (Number.isFinite(v) ? formatNumber(v, { digits: 3 }) : '—')

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Which relations a translation can express"
      caption={`A synthetic kinship graph (five families over three generations${result ? `, ${result.entities} people, ${result.train} training triples and ${result.test} held out` : ''}) with six relations. TransE (blue) and RotatE (orange) are trained in the worker with the same dimension, loss, negatives and steps. Left: filtered mean reciprocal rank on the held-out triples of each relation, heads and tails. Spouse and sibling are symmetric, and TransE can fit a symmetric relation only by shrinking its translation towards zero, which makes spouses and siblings nearly coincide; it scores far lower on them than RotatE. Right: RotatE's learned rotation for a relation, one point $e^{i\\theta}$ per complex coordinate, labelled by coordinate. A symmetric relation puts every phase at 0 or $\\pi$ (on the horizontal axis); child is the inverse of parent, so its phases mirror parent's ($\\theta$ against $-\\theta$).${stale ? ` (Training: ${Math.round(100 * job.progress)}%.)` : ''}${job.phase === 'error' ? ` (Training failed: ${String(job.error)}.)` : ''}`}
      controls={
        <>
          <Select
            label="relation on the circle"
            value={relation}
            options={RELATION_OPTIONS}
            onChange={(v) => set({ relation: v })}
          />
          <Select
            label="compare with"
            value={compare}
            options={RELATION_OPTIONS}
            onChange={(v) => set({ compare: v })}
          />
          <NumberField
            label="dimension"
            value={dimension}
            onChange={(v) => set({ dimension: v })}
            min={2}
            max={32}
            integer
            ladder={[4, 8, 16, 32]}
          />
          <NumberField
            label="training steps"
            value={steps}
            onChange={(v) => set({ steps: v })}
            min={50}
            max={3000}
            integer
            ladder={[200, 600, 1200, 3000]}
          />
          <NumberField
            label="loss shift $\gamma$"
            value={margin}
            onChange={(v) => set({ margin: v })}
            min={0.5}
            max={24}
            step={0.5}
            ladder={[3, 6, 9, 12]}
          />
          <NumberField
            label="negatives per triple"
            value={negatives}
            onChange={(v) => set({ negatives: v })}
            min={1}
            max={64}
            integer
            ladder={[2, 8, 16, 32]}
          />
          <NumberField
            label="share of triples observed"
            value={observed}
            onChange={(v) => set({ observed: v })}
            min={0.3}
            max={0.95}
            step={0.05}
          />
          <NumberField label="seed" value={seed} onChange={(v) => set({ seed: v })} min={0} max={999} integer />
        </>
      }
      readouts={[
        { label: 'held-out MRR, TransE', value: fmt(result?.transe.mrr ?? Number.NaN) },
        { label: 'held-out MRR, RotatE', value: fmt(result?.rotate.mrr ?? Number.NaN) },
        { label: `TransE $\\|r\\|$, ${SHORT[relation]}`, value: fmt(translation(relation)) },
        { label: `TransE $\\|r\\|$, ${SHORT[compare]}`, value: fmt(translation(compare)) },
        {
          label: `RotatE largest $|\\sin \\theta|$, ${SHORT[relation]} (0 if symmetric)`,
          value: fmt(offAxis(relation)),
        },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-5">
        <div className="min-w-0 md:col-span-3">
          <ResponsiveChart aspect={1.4} build={buildBars} />
        </div>
        <div className="min-w-0 md:col-span-2">
          <ResponsiveChart square build={buildCircle} />
        </div>
      </div>
    </FigureFrame>
  )
}
