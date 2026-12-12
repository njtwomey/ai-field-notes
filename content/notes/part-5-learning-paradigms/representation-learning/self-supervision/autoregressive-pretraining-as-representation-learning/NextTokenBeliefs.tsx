import { useCallback, useMemo, useState } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useJob, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { contentStage } from '@/workers/stage'
import { type NextTokenInput, type NextTokenResult, STATES, WIDTH } from '../_shared/next-token-probes'

/** The last finished result, kept while a new one runs. */
function useLastResult<R>(result: R | undefined): R | undefined {
  const [held, setHeld] = useState<R | undefined>(result)
  if (result !== undefined && result !== held) setHeld(result)
  return result ?? held
}

const percent = (v: number) => `${(100 * v).toFixed(1)}%`

/**
 * A small causal transformer trained only to predict the next token of a hidden Markov model's output: linear probes
 * on its layers read off the hidden state about as well as the exact forward filter, and much better than the same
 * network before training.
 */
export function NextTokenBeliefs() {
  const t = useTokens()
  const { values, set } = useParams({ advance: 0.85, noise: 0.05, layers: 2, steps: 60, learningRate: 0.01, seed: 1 })
  const { advance, noise, layers, steps, learningRate, seed } = values
  const stages = useMemo(
    () => [
      contentStage<undefined, NextTokenResult>({
        name: 'training on next-token prediction',
        module: 'self-supervision/_shared/next-token-probes',
        fn: 'nextTokenProbes',
        input: (): NextTokenInput => ({ advance, noise, layers, steps, learningRate, seed }),
      }),
    ],
    [advance, noise, layers, steps, learningRate, seed],
  )
  const job = useJob<NextTokenResult>({ stages, inputs: [advance, noise, layers, steps, learningRate, seed] })
  const run = useLastResult(job.phase === 'done' ? job.result : undefined)
  const made = run?.input
  const stale =
    made === undefined ||
    made.advance !== advance ||
    made.noise !== noise ||
    made.layers !== layers ||
    made.steps !== steps ||
    made.learningRate !== learningRate ||
    made.seed !== seed
  const opacity = stale ? 0.4 : 1
  const pending = job.phase === 'error' ? 'failed' : 'training…'
  const depth = run?.trained.length ?? layers + 1
  const layerAxis = Array.from({ length: depth }, (_, l) => l)

  const buildProbes = useCallback(
    (fig: Figure) => {
      const span: [number, number] = [-0.2, Math.max(depth - 1, 1) + 0.2]
      const level = (name: string, y: number, dash: 'dashed' | 'dotted') => ({
        name,
        x: span,
        y: [y, y],
        colour: t.muted,
        dash,
        width: 1,
      })
      return cartesian(
        [
          lines([
            ...(run
              ? [
                  level('forward filter (best possible)', run.filterAccuracy, 'dashed'),
                  level('current token only', run.tokenAccuracy, 'dotted'),
                ]
              : []),
            level('chance', 1 / STATES, 'dotted'),
            ...(run
              ? [
                  { name: 'trained network', x: layerAxis, y: run.trained, colour: t.tab0, opacity, markers: true },
                  {
                    name: 'same network untrained',
                    x: layerAxis,
                    y: run.untrained,
                    colour: t.tab1,
                    opacity,
                    markers: true,
                  },
                ]
              : []),
          ]),
        ],
        {
          figure: fig,
          title: 'linear probe for the hidden state',
          x: { label: 'layer (0 = token embedding)', limits: span, ticks: { interval: 1 } },
          y: { label: 'held-out accuracy', limits: [0, 1] },
        },
      )
    },
    [run, depth, layerAxis, opacity, t],
  )

  const buildLoss = useCallback(
    (fig: Figure) => {
      const end = Math.max(steps, 1)
      const losses = run?.losses ?? []
      return cartesian(
        [
          lines([
            ...(run
              ? [
                  {
                    name: 'entropy rate (best possible)',
                    x: [0, end],
                    y: [run.entropyRate, run.entropyRate],
                    colour: t.muted,
                    dash: 'dashed' as const,
                    width: 1,
                  },
                  {
                    name: 'token frequencies only',
                    x: [0, end],
                    y: [run.unigramLoss, run.unigramLoss],
                    colour: t.muted,
                    dash: 'dotted' as const,
                    width: 1,
                  },
                ]
              : []),
            {
              name: 'held-out next-token loss',
              x: losses.map((c) => c.step),
              y: losses.map((c) => c.loss),
              colour: t.tab0,
              opacity,
            },
          ]),
        ],
        {
          figure: fig,
          title: 'next-token training',
          x: { label: 'training step', limits: [0, end] },
          y: { label: 'cross-entropy (nats per token)', limits: [0, 1.1] },
        },
      )
    },
    [run, steps, opacity, t],
  )

  const bestTrained = run ? Math.max(...run.trained) : NaN
  const bestUntrained = run ? Math.max(...run.untrained) : NaN
  const last = run?.losses[run.losses.length - 1]

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Predicting the next token makes the hidden state readable"
      caption={`A hidden Markov model with ${STATES} states in a cycle s0 → s1 → s2 → s3 emits sequences of two tokens: s0 and s1 emit x, s2 and s3 emit y, each flipped with the noise probability. Each step moves one state round the cycle with the advance probability and otherwise jumps to one of the other three states. A causal transformer of width ${WIDTH} is trained with Adam, on batches of 16 sequences of 16 tokens, only to predict the next token; it never sees the states. Right: its next-token loss on held-out sequences, against the best any predictor can do (the entropy rate, from the forward filter) and the loss of ignoring the history. Left: a linear probe (softmax regression with a small ridge penalty) fitted on each layer's outputs on 134 held-out sequences and scored on 58 others. The token embedding cannot tell s0 from s1. After training, the blocks carry the state about as well as the exact forward filter, which is the best possible from the tokens seen so far; the same network at initialisation, which already mixes earlier tokens, falls well short. More noise lowers every ceiling; a higher advance probability makes the cycle easier to track.`}
      controls={
        <>
          <NumberField
            label="advance probability"
            value={advance}
            onChange={(v) => set({ advance: v })}
            min={0.25}
            max={1}
            step={0.05}
          />
          <NumberField
            label="noise probability"
            value={noise}
            onChange={(v) => set({ noise: v })}
            min={0}
            max={0.5}
            step={0.01}
          />
          <NumberField
            label="blocks"
            value={layers}
            onChange={(v) => set({ layers: v })}
            min={1}
            max={4}
            integer
            ladder={[1, 2, 3]}
            slider={false}
          />
          <NumberField
            label="training steps"
            value={steps}
            onChange={(v) => set({ steps: v })}
            min={10}
            max={1000}
            integer
            ladder={[30, 60, 120, 240]}
            slider={false}
          />
          <NumberField
            label="Adam step size"
            value={learningRate}
            onChange={(v) => set({ learningRate: v })}
            min={1e-4}
            max={0.1}
            ladder={[0.003, 0.01, 0.03]}
            slider={false}
          />
          <NumberField label="seed" value={seed} onChange={(v) => set({ seed: v })} min={1} max={999} integer />
        </>
      }
      readouts={[
        { label: 'held-out loss', value: last ? formatNumber(last.loss) : pending },
        { label: 'entropy rate', value: run ? formatNumber(run.entropyRate) : pending },
        { label: 'best probe, trained', value: run ? percent(bestTrained) : pending },
        { label: 'best probe, untrained', value: run ? percent(bestUntrained) : pending },
        { label: 'forward filter', value: run ? percent(run.filterAccuracy) : pending },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" aspect={480 / 320} narrowAspect={360 / 300} build={buildProbes} />
        <ResponsiveChart className="min-w-0" aspect={480 / 320} narrowAspect={360 / 300} build={buildLoss} />
      </div>
    </FigureFrame>
  )
}
