import { useCallback, useMemo } from 'react'
import { cartesian, lines, matrix } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useJob, useParams, useTokens, Choice } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import palette from '@design/palette.json'
import { contentStage } from '@/workers/stage'
import { useLastResult } from '../_shared/figure'
import type { HeadTrainingInput, HeadTrainingResult } from '../_shared/head-training'

type View = 'weights' | 'norms'
const VIEWS: { value: View; label: string }[] = [
  { value: 'weights', label: 'weights $\\alpha_{ij}$' },
  { value: 'norms', label: '$\\alpha_{ij} |v_j W_O|$, row-normalised' },
]
const SYMBOL_NAMES = ['a', 'b', 'c', 'd', 'e', 'f']

/** Each row of attention weights times the value norms, rescaled to sum to one. */
function normWeighted(weights: number[][], norms: number[]): number[][] {
  return weights.map((row) => {
    const scaled = row.map((a, j) => a * (norms[j] ?? 0))
    const total = scaled.reduce((s, v) => s + v, 0)
    return total > 0 ? scaled.map((v) => v / total) : scaled
  })
}

/**
 * The two heads of a one-layer transformer trained in the worker to output the previous two tokens: their attention
 * patterns on a held-out sequence, the training loss, and the loss with each head knocked out.
 */
export function HeadPatterns() {
  const t = useTokens()
  const { values, set } = useParams({ steps: 150, learningRate: 0.03, seed: 1, prompt: 0, view: 'weights' as View })
  const { steps, learningRate, seed, prompt, view } = values

  const input: HeadTrainingInput = useMemo(
    () => ({ steps, learningRate, seed, prompt }),
    [steps, learningRate, seed, prompt],
  )
  const stages = useMemo(
    () => [
      contentStage<undefined, HeadTrainingResult>({
        name: 'training the two-head model',
        module: 'interpreting-transformers/_shared/head-training',
        fn: 'heads',
        input: () => input,
      }),
    ],
    [input],
  )
  const job = useJob<HeadTrainingResult>({ stages, inputs: [input] })
  const result = useLastResult(job.phase === 'done' ? job.result : undefined)
  const stale = job.phase === 'running'

  const labels = useMemo(() => (result?.tokens ?? []).map((tok, i) => `${i} ${SYMBOL_NAMES[tok] ?? '?'}`), [result])

  const head = useCallback(
    (h: number) => (fig: Figure) => {
      const w = result?.weights[h] ?? []
      const z = view === 'weights' ? w : normWeighted(w, result?.valueNorms[h] ?? [])
      return cartesian(
        z.length > 0
          ? [
              matrix(z, {
                rowLabels: labels,
                colLabels: labels,
                ramp: palette.sequential,
                range: [0, 1],
                format: (v) => (v < 0.05 ? '' : formatNumber(v, { digits: 2 })),
                // No colour bar: every cell prints its value, and a bar beside each half-width panel left the
                // matrix a narrow strip whose cell values ran together.
                colourBar: false,
              }),
            ]
          : [],
        { figure: fig, title: `head ${h}`, x: { label: 'key position' }, y: { label: 'query position' } },
      )
    },
    [result, labels, view],
  )
  const buildHead0 = useMemo(() => head(0), [head])
  const buildHead1 = useMemo(() => head(1), [head])

  const buildCurve = useCallback(
    (fig: Figure) => {
      const c = result?.curve ?? []
      return cartesian(
        [
          lines([
            {
              name: 'training loss',
              x: c.map((p) => p.step),
              y: c.map((p) => p.loss),
              colour: t.tab0,
              width: 2,
              opacity: stale ? 0.4 : 1,
            },
          ]),
        ],
        {
          figure: fig,
          legend: false,
          title: 'training loss',
          x: { label: 'step', limits: [0, steps] },
          y: { label: 'cross-entropy (nats)', limits: [0, 4] },
        },
      )
    },
    [result, steps, stale, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="What the two heads of a trained model attend to"
      caption={`A one-layer transformer with two heads (width 16, rotary positions, untied output layer) is trained in the worker with Adam on random sequences of ten symbols from six; the target at each position from the third on is the pair (previous symbol, symbol before it), one of 36 classes. Top: each head's attention on a held-out sequence, rows the query position and columns the key position. One head learns to attend one position back and the other two positions back, with no label telling either what to do; which head takes which offset depends on the seed. At the first two positions there is nothing to copy and both heads rest on the first token. The second view weights each attention weight by the length of what the head writes from that key, $|v_j W_O|$, and rescales each row to sum to one. Below: the training loss. The readouts give the held-out loss with each head replaced by zeros: either knock-out raises it from near 0 to about 3 nats, more than the $\\ln 6$ = 1.79 nats of guessing the missing symbol, because the output layer was trained to expect both heads.${stale ? ` (Training: ${Math.round(100 * job.progress)}%.)` : ''}${job.phase === 'error' ? ` (The training failed: ${String(job.error)}.)` : ''}`}
      controls={
        <>
          <Choice label="show" value={view} options={VIEWS} onChange={(v) => set({ view: v })} width="auto" />
          <NumberField
            label="training steps"
            value={steps}
            onChange={(v) => set({ steps: Math.max(10, Math.round(v)) })}
            min={10}
            max={1000}
            step={10}
            integer
            ladder={[30, 60, 150, 400]}
          />
          <NumberField
            label="learning rate"
            value={learningRate}
            onChange={(v) => set({ learningRate: v })}
            min={0.001}
            max={0.1}
            step={0.005}
            ladder={[0.01, 0.03, 0.05]}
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
          <NumberField
            label="held-out sequence"
            value={prompt}
            onChange={(v) => set({ prompt: Math.max(0, Math.round(v)) })}
            min={0}
            max={63}
            step={1}
            integer
          />
        </>
      }
      readouts={[
        { label: 'held-out loss (nats)', value: result ? formatNumber(result.loss, { digits: 3 }) : '…' },
        {
          label: 'head 0 knocked out',
          value: result ? formatNumber(result.ablated[0] ?? Number.NaN, { digits: 2 }) : '…',
        },
        {
          label: 'head 1 knocked out',
          value: result ? formatNumber(result.ablated[1] ?? Number.NaN, { digits: 2 }) : '…',
        },
        { label: 'guessing one symbol, $\\ln 6$', value: formatNumber(Math.log(6), { digits: 2 }) },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" aspect={1} build={buildHead0} />
        <ResponsiveChart className="min-w-0" aspect={1} build={buildHead1} />
      </div>
      <ResponsiveChart className="mt-4 min-w-0" aspect={720 / 220} build={buildCurve} />
    </FigureFrame>
  )
}
