import { useCallback, useMemo, useState } from 'react'
import { band, cartesian, histogram, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  Toggle,
  useJob,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { receptiveFieldSize } from 'omai-engine/nn'
import { contentStage } from '@/workers/stage'
import { SEQUENCE_LENGTH, trueConditionalBits } from '../_shared/lag-copy'
import type { CausalFitInput, CausalFitResult } from './causal-fit.stage'

const D = SEQUENCE_LENGTH
const POSITIONS = Array.from({ length: D }, (_, i) => i + 1)
const Y_MAX = 1.25

/** Keeps the last finished result drawn while a new run trains. */
function useLastResult<R>(result: R | undefined): R | undefined {
  const [held, setHeld] = useState<R | undefined>(result)
  if (result !== undefined && result !== held) setHeld(result)
  return result ?? held
}

const sum = (xs: readonly number[]): number => xs.reduce((s, v) => s + v, 0)

/**
 * A causal convolutional autoregressive model trained in the worker on lag-copy binary sequences: the held-out cost
 * of each conditional p(x_i | x_<i) in bits beside the exact conditional entropy. The lag is a draggable boundary
 * between the free coin flips and the copies; the shaded window is the past the last conditional reads.
 */
export function CausalLikelihood() {
  const t = useTokens()
  const { values: p, set } = useParams({
    lag: 4,
    flip: 0.1,
    layers: 2,
    doubling: true as boolean,
    channels: 8,
    steps: 150,
    learningRate: 0.03,
    seed: 1,
  })
  const { lag, flip, layers, doubling, channels, steps, learningRate, seed } = p

  const stages = useMemo(
    () => [
      contentStage<undefined, CausalFitResult>({
        name: 'training',
        module: 'autoregressive-generative-models/causal-fit',
        fn: 'trainCausalModel',
        input: (): CausalFitInput => ({ lag, flip, layers, doubling, channels, steps, learningRate, seed }),
      }),
    ],
    [lag, flip, layers, doubling, channels, steps, learningRate, seed],
  )
  const job = useJob<CausalFitResult>({
    stages,
    inputs: [lag, flip, layers, doubling, channels, steps, learningRate, seed],
  })
  const result = useLastResult(job.phase === 'done' ? job.result : undefined)
  const stale = job.phase !== 'done'

  // The truth and the reach follow the controls at once; the bars wait for the run.
  const truth = useMemo(() => trueConditionalBits(D, lag, flip), [lag, flip])
  const reach = receptiveFieldSize(
    Array.from({ length: layers }, (_, l) => ({ kernel: 2, dilation: doubling ? 2 ** l : 1 })),
  )
  const reaches = reach >= lag

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          band([
            {
              name: 'past read by the last conditional',
              x: [Math.max(0.5, D - reach - 0.5), D - 0.5],
              lower: [0, 0],
              upper: [Y_MAX, Y_MAX],
              colour: t.tab2,
              opacity: 0.15,
            },
          ]),
          ...(result
            ? [
                histogram(POSITIONS, {
                  bins: POSITIONS.flatMap((k) => [k - 0.35, k + 0.35]),
                  weights: result.modelBits,
                  name: 'model, held out',
                  colour: t.tab0,
                  opacity: stale ? 0.4 : 0.85,
                }),
              ]
            : []),
          points([
            {
              name: 'exact conditional entropy',
              x: POSITIONS,
              y: truth,
              colour: t.fg,
              symbol: 'diamond',
              size: 10,
            },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'position $i$', limits: [0.4, D + 0.6], ticks: { interval: 1 } },
          y: { label: 'bits for $x_i$ given $x_{<i}$', limits: [0, Y_MAX] },
        },
      ),
    [result, stale, truth, reach, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="The chain rule, one conditional at a time"
      caption={`Binary sequences of length 12: the first $g$ elements are fair coin flips, and each later element copies the element $g$ places back, flipped with probability $\\varepsilon$. A causal convolutional network (kernel 2, tanh) reads the sequence shifted right by one, so its output at position $i$ sees only earlier elements; trained by full-batch Adam on 512 sequences in your browser's worker, it gives all 12 conditionals in one pass. Blue bars are the held-out cost $-\\log_2 p(x_i \\mid x_{<i})$ of each conditional on 1,024 fresh sequences; their sum is the exact negative log-likelihood of a sequence. Ink diamonds are the exact conditional entropies: 1 bit for a coin flip and $H(\\varepsilon)$ after it. Drag the vertical line to move the lag $g$. The green window is the past that the last conditional reads. With the defaults ($g = 4$, two layers with dilations 1 and 2, seed 1) the conditionals read 4 elements back and the model costs 7.72 bits per sequence against the exact 7.75. Without dilation the same two layers read 3 elements back, every conditional costs 1 bit, and the total is 12.05 bits. Sampling runs the network 12 times, fixing one element per pass.${job.phase === 'error' ? ' (Training failed.)' : ''}`}
      controls={
        <>
          <NumberField
            label="causal layers $L$"
            value={layers}
            onChange={(v) => set({ layers: v })}
            min={1}
            max={4}
            step={1}
            integer
            ladder={[1, 2, 3]}
          />
          <Toggle label="double the dilation per layer" value={doubling} onChange={(v) => set({ doubling: v })} />
          <NumberField
            label="flip probability $\varepsilon$"
            value={flip}
            onChange={(v) => set({ flip: v })}
            min={0}
            max={0.5}
            step={0.01}
            ladder={[0.05, 0.1, 0.25]}
          />
          <NumberField
            label="channels"
            value={channels}
            onChange={(v) => set({ channels: v })}
            min={2}
            max={16}
            step={1}
            integer
            ladder={[4, 8]}
          />
          <NumberField
            label="training steps (Adam)"
            value={steps}
            onChange={(v) => set({ steps: v })}
            min={10}
            max={1000}
            step={10}
            integer
            ladder={[50, 150, 400]}
          />
          <NumberField
            label="learning rate"
            value={learningRate}
            onChange={(v) => set({ learningRate: v })}
            min={1e-3}
            max={0.3}
            log
            ladder={[0.01, 0.03, 0.1]}
          />
          <NumberField
            label="seed"
            value={seed}
            onChange={(v) => set({ seed: v })}
            min={1}
            max={999}
            step={1}
            integer
          />
        </>
      }
      readouts={[
        { label: 'lag g', value: String(lag) },
        { label: 'elements back each conditional reads', value: String(result?.reach ?? reach) },
        { label: 'reaches the copied element', value: reaches ? 'yes' : 'no' },
        { label: 'exact entropy (bits per sequence)', value: formatNumber(sum(truth)) },
        {
          label: 'model, held out (bits per sequence)',
          value: result ? formatNumber(sum(result.modelBits)) : 'training…',
        },
        {
          label: 'sampled copies that match (exact $1 - \\varepsilon$)',
          value: result ? formatNumber(result.sampleAgreement) : 'training…',
        },
      ]}
    >
      <ResponsiveChart
        aspect={720 / 280}
        narrowAspect={1.4}
        build={build}
        overlay={
          <DraggableLine
            colour={t.tab1}
            axis="x"
            value={lag + 0.5}
            onChange={(v) => set({ lag: Math.min(D - 1, Math.max(1, Math.round(v - 0.5))) })}
            min={1.5}
            max={D - 0.5}
            step={1}
            label="lag $g$: last coin flip and first copy"
          />
        }
      />
    </FigureFrame>
  )
}
