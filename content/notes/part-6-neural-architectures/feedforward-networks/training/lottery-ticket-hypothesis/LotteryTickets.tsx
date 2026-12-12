import { useCallback, useMemo, useState } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useJob, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { contentStage } from '@/workers/stage'
import { N_TRAIN, type LotteryInput, type LotteryStudy } from '../_shared/lottery-run'

const percent = (v: number) => `${formatNumber(100 * v)}%`

/** Iterative magnitude pruning on two spirals: winning tickets against their two controls. */
export function LotteryTickets() {
  const t = useTokens()
  const { values, set } = useParams({
    width: 32,
    steps: 150,
    rounds: 6,
    pruneFraction: 0.4,
    learningRate: 0.01,
    seed: 1,
  })
  const input = useMemo((): LotteryInput => ({ ...values }), [values])
  const stages = useMemo(
    () => [
      contentStage<undefined, LotteryStudy>({
        name: 'pruning',
        module: 'training/_shared/lottery-run',
        fn: 'study',
        input: () => input,
      }),
    ],
    [input],
  )
  const job = useJob<LotteryStudy>({ stages, inputs: [input] })
  const [last, setLast] = useState<LotteryStudy | undefined>(undefined)
  const finished = job.phase === 'done' ? job.result : undefined
  if (finished !== undefined && finished !== last) setLast(finished)
  const result = finished ?? last
  const status =
    job.phase === 'running'
      ? `pruning and training… ${Math.round(100 * job.progress)}%`
      : job.phase === 'error'
        ? `failed: ${String(job.error)}`
        : 'done'

  const build = useCallback(
    (fig: Figure) => {
      const lowest = result ? Math.min(...result.remaining) : 0.05
      const limits: [number, number] = [lowest * 0.8, 1.15]
      if (!result) return cartesian([], { figure: fig, x: { scale: 'log', inverse: true, limits } })
      const pruned = result.remaining.slice(1)
      return cartesian(
        [
          lines([
            { name: 'chance', x: limits, y: [0.5, 0.5], colour: t.muted, dash: 'dashed' },
            {
              name: 'dense network',
              x: limits,
              y: [result.ticket[0] ?? 0, result.ticket[0] ?? 0],
              colour: t.fg,
              dash: 'dotted',
            },
            {
              name: 'winning ticket (original initialisation)',
              x: result.remaining,
              y: result.ticket,
              colour: t.tab0,
              markers: true,
            },
            { name: 'same mask, fresh initialisation', x: pruned, y: result.reinit, colour: t.tab1, markers: true },
            {
              name: 'random mask, original initialisation',
              x: pruned,
              y: result.random,
              colour: t.tab2,
              markers: true,
            },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'weights remaining', scale: 'log', inverse: true, limits, format: 'percent' },
          y: { label: 'test accuracy', limits: [0.4, 1] },
        },
      )
    },
    [result, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Iterative magnitude pruning on two spirals"
      caption={`A network with two hidden layers of ${values.width} ReLU units on ${N_TRAIN} points of two spirals, trained by full-batch Adam for ${values.steps} steps per round. Each round trains the masked network, removes the fraction ${values.pruneFraction} of the surviving weights with the smallest magnitudes across all layers, and resets the survivors to their initial values. Three networks are trained at every sparsity: each mask from the original initial weights (the winning ticket), the same mask from a fresh initialisation, and a random mask with the same number of weights per layer from the original initialisation. The horizontal axis runs from the dense network on the left to the sparsest on the right, on a log scale. Random masks lose the dense accuracy first; the pruned masks from fresh weights lose it next, and the winning tickets keep most of it down to a few per cent of the weights.`}
      controls={
        <>
          <NumberField
            label="hidden width"
            value={values.width}
            onChange={(v) => set({ width: v })}
            min={8}
            max={128}
            integer
            ladder={[16, 32, 64]}
          />
          <NumberField
            label="steps per round"
            value={values.steps}
            onChange={(v) => set({ steps: v })}
            min={20}
            max={1000}
            integer
            ladder={[100, 150, 300]}
          />
          <NumberField
            label="rounds"
            value={values.rounds}
            onChange={(v) => set({ rounds: v })}
            min={1}
            max={12}
            integer
          />
          <NumberField
            label="pruned per round"
            value={values.pruneFraction}
            onChange={(v) => set({ pruneFraction: v })}
            min={0.05}
            max={0.9}
            step={0.05}
            ladder={[0.2, 0.4, 0.6]}
          />
          <NumberField
            label="learning rate"
            value={values.learningRate}
            onChange={(v) => set({ learningRate: v })}
            min={1e-4}
            max={0.1}
            log
            ladder={[0.003, 0.01, 0.03]}
          />
          <NumberField label="seed" value={values.seed} onChange={(v) => set({ seed: v })} min={0} max={999} integer />
        </>
      }
      readouts={[
        { label: 'dense test accuracy', value: result ? formatNumber(result.ticket[0] ?? NaN) : '…' },
        {
          label: 'weights kept per layer (input side first)',
          value: result ? result.layerRemaining.map(percent).join(', ') : '…',
        },
        { label: 'status', value: status },
      ]}
    >
      <ResponsiveChart aspect={720 / 320} narrowAspect={350 / 320} build={build} />
    </FigureFrame>
  )
}
