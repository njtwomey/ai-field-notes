import { useCallback, useMemo } from 'react'
import { cartesian, lines, matrix, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useJob, useParams, useTokens, Choice } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import palette from '@design/palette.json'
import { contentStage } from '@/workers/stage'
import { useLastResult } from '../_shared/figure'
import { LAYERS, type LensInput, type LensStudy, PROMPTS } from '../_shared/lens'

type Lens = 'logit' | 'tuned'
const LENSES: { value: Lens; label: string }[] = [
  { value: 'logit', label: 'logit lens' },
  { value: 'tuned', label: 'tuned lens' },
]
const DEPTHS = Array.from({ length: LAYERS + 1 }, (_, l) => l)
const DEPTH_LABELS = DEPTHS.map((l) => (l === 0 ? 'embedding' : l === LAYERS ? `block ${l} (output)` : `block ${l}`))

/**
 * A three-block transformer trained in the worker on Fibonacci sequences modulo 5, read with the logit lens and the
 * tuned lens: the probability each depth gives the true next token on a held-out sequence, and the mean KL divergence
 * from the model's output at each depth.
 */
export function LensMap() {
  const t = useTokens()
  const { values, set } = useParams({ steps: 200, learningRate: 0.02, seed: 1, prompt: 0, lens: 'logit' as Lens })
  const { steps, learningRate, seed, prompt, lens } = values

  const input: LensInput = useMemo(() => ({ steps, learningRate, seed }), [steps, learningRate, seed])
  const stages = useMemo(
    () => [
      contentStage<undefined, LensStudy>({
        name: 'training the model and its tuned lens',
        module: 'interpreting-transformers/_shared/lens',
        fn: 'lens',
        input: () => input,
      }),
    ],
    [input],
  )
  const job = useJob<LensStudy>({ stages, inputs: [input] })
  const result = useLastResult(job.phase === 'done' ? job.result : undefined)
  const stale = job.phase === 'running'

  const shown = result?.prompts[Math.min(prompt, (result?.prompts.length ?? 1) - 1)]
  const reading = shown?.[lens]
  // Columns: positions 0 .. LENGTH - 2, whose next token is in the prompt. Rows: the output at the top.
  const columns = useMemo(
    () => (shown?.tokens ?? []).slice(0, -1).map((tok, i) => `${i}: ${tok}→${shown?.tokens[i + 1] ?? '?'}`),
    [shown],
  )
  const grid = useMemo(() => (reading?.probability ?? []).map((row) => row.slice(0, -1)).reverse(), [reading])
  const marks = useMemo(() => (reading?.prediction ?? []).map((row) => row.slice(0, -1)).reverse(), [reading])

  const buildMap = useCallback(
    (fig: Figure) =>
      cartesian(
        grid.length > 0 && columns.length > 0
          ? [
              matrix(grid, {
                rowLabels: DEPTH_LABELS.slice().reverse(),
                colLabels: columns,
                ramp: palette.sequential,
                range: [0, 1],
                marks: (_v, r, c) => String(marks[r]?.[c] ?? ''),
                label: 'probability of the true next token',
              }),
            ]
          : [],
        {
          figure: fig,
          title: `${lens === 'logit' ? 'logit' : 'tuned'} lens: top token in each cell, colour the probability of the true one`,
          x: { label: 'position: token → true next token' },
        },
      ),
    [grid, columns, marks, lens],
  )

  const buildDivergence = useCallback(
    (fig: Figure) => {
      const d = result?.divergence
      const series = (name: string, y: number[] | undefined, colour: string, selected: boolean) =>
        y === undefined
          ? []
          : [
              lines([{ name, x: DEPTHS, y, colour, width: selected ? 2.5 : 1.5, opacity: stale ? 0.4 : 1 }]),
              points([{ name, x: DEPTHS, y, colour, size: selected ? 8 : 5 }]),
            ]
      return cartesian(
        [
          ...series('logit lens', d?.logit, t.tab0, lens === 'logit'),
          ...series('tuned lens', d?.tuned, t.tab1, lens === 'tuned'),
        ],
        {
          figure: fig,
          title: 'mean KL divergence from the output, held-out sequences',
          x: { label: 'depth (0 = embedding)', limits: [0, LAYERS], ticks: { interval: 1 } },
          y: { label: 'KL (nats)', limits: [0, 3.5] },
        },
      )
    },
    [result, lens, stale, t],
  )

  const fmt = (v: number | undefined) => (v === undefined ? '…' : formatNumber(v, { digits: 2 }))

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Logit lens and tuned lens on a trained transformer"
      caption={`A transformer with ${LAYERS} blocks (width 16, two heads, rotary positions, untied output layer) is trained in the worker with Adam on sequences of 12 residues modulo 5 in which every token from the third on is the sum of the two before it, so the next token depends on two tokens and never on the current one alone. Top: one held-out sequence read at every depth, from the embeddings (bottom row) to the output (top row). Each cell shows the lens's top token at that position and is coloured by the probability the lens gives the true next token. The logit lens applies the model's final normalisation and output layer to the stream as it stands; the tuned lens first passes it through an affine map per depth, trained for 100 steps to match the output distribution. At the embedding each position holds only its own token, which says nothing about the next one; the logit lens there is confidently wrong and diverges from the output by more than a uniform guess would, while the tuned lens learns to fall back to a near-uniform guess. The first block can fetch the previous token, after which the answer appears at some positions; the second block completes it at most of them. The tuned lens is closer to the output at every depth on average. Position 0 has no previous token, so even the output guesses there. Bottom: the mean KL divergence from the output distribution to each depth's reading, over 64 held-out sequences.${stale ? ` (Training: ${Math.round(100 * job.progress)}%.)` : ''}${job.phase === 'error' ? ` (The training failed: ${String(job.error)}.)` : ''}`}
      controls={
        <>
          <Choice label="lens" value={lens} options={LENSES} onChange={(v) => set({ lens: v })} width="auto" />
          <NumberField
            label="held-out sequence"
            value={prompt}
            onChange={(v) => set({ prompt: Math.max(0, Math.min(PROMPTS - 1, Math.round(v))) })}
            min={0}
            max={PROMPTS - 1}
            step={1}
            integer
          />
          <NumberField
            label="training steps"
            value={steps}
            onChange={(v) => set({ steps: Math.max(10, Math.round(v)) })}
            min={10}
            max={1000}
            step={10}
            integer
            ladder={[50, 100, 200, 400]}
          />
          <NumberField
            label="learning rate"
            value={learningRate}
            onChange={(v) => set({ learningRate: v })}
            min={0.001}
            max={0.1}
            step={0.005}
            ladder={[0.01, 0.02, 0.05]}
          />
          <NumberField
            label="seed"
            value={seed}
            onChange={(v) => set({ seed: Math.max(0, Math.round(v)) })}
            min={0}
            max={999}
            step={1}
            integer
          />
        </>
      }
      readouts={[
        { label: 'held-out loss (nats)', value: fmt(result?.loss) },
        { label: 'floor: $\\ln 5$ over 11 positions', value: fmt(result?.floor) },
        ...DEPTHS.slice(0, -1).map((l) => ({
          label: `KL at ${DEPTH_LABELS[l]}, logit / tuned`,
          value: result ? `${fmt(result.divergence.logit[l])} / ${fmt(result.divergence.tuned[l])}` : '…',
        })),
      ]}
    >
      <ResponsiveChart className="min-w-0" aspect={720 / 260} build={buildMap} />
      <ResponsiveChart className="mt-4 min-w-0" aspect={720 / 220} build={buildDivergence} />
    </FigureFrame>
  )
}
