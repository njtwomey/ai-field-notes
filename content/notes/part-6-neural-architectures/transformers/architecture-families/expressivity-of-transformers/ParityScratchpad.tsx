import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useJob, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { contentStage } from '@/workers/stage'
import { useLastResult } from '../../_shared/figure'
import type { ParityInput, ParityResult } from '../_shared/parity'

const percent = (v: number | undefined) => (v === undefined ? '…' : `${formatNumber(100 * v, { digits: 3 })}%`)
const lastOf = (xs: readonly number[] | undefined) => (xs === undefined ? undefined : xs[xs.length - 1])

/** Parity of n bits learned by a small causal transformer, answering at once or writing a scratchpad first. */
export function ParityScratchpad() {
  const t = useTokens()
  const { values, set } = useParams({ bits: 6, steps: 200, learningRate: 0.02, seed: 1 })
  const input: ParityInput = useMemo(
    () => ({ bits: values.bits, steps: values.steps, learningRate: values.learningRate, seed: values.seed }),
    [values.bits, values.steps, values.learningRate, values.seed],
  )
  const stages = useMemo(
    () => [
      contentStage<undefined, ParityResult>({
        name: 'training the direct and the scratchpad model',
        module: 'architecture-families/_shared/parity',
        fn: 'study',
        input: () => input,
      }),
    ],
    [input],
  )
  const job = useJob<ParityResult>({ stages, inputs: [input] })
  const result = useLastResult(job.phase === 'done' ? job.result : undefined)
  const stale = job.phase === 'running'

  const build = useCallback(
    (fig: Figure) => {
      const direct = result?.direct ?? { steps: [], accuracy: [] }
      const scratch = result?.scratchpad ?? { steps: [], accuracy: [] }
      const last = result?.input.steps ?? values.steps
      const finals = [direct, scratch].filter((c) => c.steps.length > 0)
      return cartesian(
        [
          lines([
            { name: 'chance', x: [0, last], y: [0.5, 0.5], colour: t.muted, dash: 'dashed' },
            {
              name: 'answer at once',
              x: direct.steps,
              y: direct.accuracy,
              colour: t.tab0,
              width: 2.5,
              opacity: stale ? 0.4 : 1,
            },
            {
              name: 'scratchpad: running parity after every bit',
              x: scratch.steps,
              y: scratch.accuracy,
              colour: t.tab1,
              width: 2.5,
              opacity: stale ? 0.4 : 1,
            },
          ]),
          ...(finals.length > 0
            ? [
                points([
                  {
                    name: 'after training',
                    x: finals.map((c) => c.steps[c.steps.length - 1] ?? 0),
                    y: finals.map((c) => c.accuracy[c.accuracy.length - 1] ?? Number.NaN),
                    colour: t.fg,
                    symbol: 'diamond',
                    size: 9,
                  },
                ]),
              ]
            : []),
        ],
        {
          figure: fig,
          x: { label: 'training step', limits: [0, last] },
          y: { label: 'final answers correct on fresh strings', limits: [0.3, 1.05], format: 'percent' },
        },
      )
    },
    [result, stale, values.steps, t],
  )

  const ex = result?.example
  const truth = ex === undefined ? undefined : ex.bits.reduce((a, b) => a ^ b, 0)
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Parity with and without a scratchpad"
      purpose="Set the number of bits and the training length, and compare a transformer that must answer at once with one that writes the running parity first."
      caption={`Two causal transformers of the same size (one block, width 16, two heads, a feed-forward layer of width 32) learn the parity of $n$ random bits, trained in the worker with AdamW and a warmup-cosine schedule on 4,096 strings, in batches of 32. The direct model reads the $n$ bits and a query token and is trained to give the parity at the query. The scratchpad model reads bit 1, writes the parity so far, reads bit 2, writes the parity so far, and so on; its last written token is the answer. Each written token is the exclusive or of the bit just read and the token before it, a step one attention layer can learn. The curves show the share of 128 fresh strings whose final answer is right, the scratchpad model decoding its own tokens greedily. With a scratchpad the task is learned within tens of steps for any $n$. Answering at once is learned for 2 bits, gets only some strings right for 3 and 4, and stays at chance from about 6 bits on, although a transformer with the right weights can compute parity. Larger $n$ costs the scratchpad model more decoding, not more learning.${stale ? ` (Training: ${Math.round(100 * job.progress)}%.)` : ''}${job.phase === 'error' ? ` (The training failed: ${String(job.error)}.)` : ''}`}
      controls={
        <>
          <NumberField
            label="bits $n$"
            value={values.bits}
            onChange={(v) => set({ bits: Math.min(24, Math.max(2, Math.round(v))) })}
            min={2}
            max={24}
            step={1}
            integer
            ladder={[2, 3, 4, 6, 8, 12, 16]}
          />
          <NumberField
            label="training steps"
            value={values.steps}
            onChange={(v) => set({ steps: Math.max(20, Math.round(v)) })}
            min={20}
            max={1000}
            step={10}
            integer
            ladder={[100, 200, 400]}
          />
          <NumberField
            label="peak learning rate"
            value={values.learningRate}
            onChange={(v) => set({ learningRate: v })}
            min={0.001}
            max={0.1}
            step={0.005}
            ladder={[0.01, 0.02, 0.05]}
          />
          <NumberField
            label="seed"
            value={values.seed}
            onChange={(v) => set({ seed: Math.max(0, Math.round(v)) })}
            min={0}
            max={999}
            step={1}
            integer
          />
        </>
      }
      readouts={[
        { label: 'answer at once, final', value: percent(lastOf(result?.direct.accuracy)) },
        { label: 'scratchpad, final', value: percent(lastOf(result?.scratchpad.accuracy)) },
        { label: 'a fresh string', value: ex === undefined ? '…' : ex.bits.join(' ') },
        { label: 'its parity', value: truth === undefined ? '…' : String(truth) },
        { label: 'direct answer', value: ex === undefined ? '…' : String(ex.direct) },
        { label: 'scratchpad written', value: ex === undefined ? '…' : ex.written.join(' ') },
      ]}
    >
      <ResponsiveChart aspect={720 / 280} narrowAspect={1.3} build={build} />
    </FigureFrame>
  )
}
