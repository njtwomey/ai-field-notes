import { useCallback, useMemo } from 'react'
import { cartesian, lines, matrix, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  FigureFrame,
  NumberField,
  ResponsiveChart,
  useColourMode,
  useJob,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import palette from '@design/palette.json'
import { contentStage } from '@/workers/stage'
import { useLastResult } from '../_shared/figure'
import type { SuperpositionInput, SuperpositionResult } from '../_shared/superposition'

const FEATURES = 5
const HIDDEN = 2
const RESTARTS = 3
const NAMES = Array.from({ length: FEATURES }, (_, i) => `x${i + 1}`)

/**
 * The toy model of superposition: five sparse features squeezed into two hidden dimensions by W and read back by
 * ReLU(Wᵀh + b), trained in the worker. Left: the five columns of W as arrows in the hidden plane. Right: WᵀW, whose
 * off-diagonal entries are the interference between features.
 */
export function SuperpositionToy() {
  const t = useTokens()
  const mode = useColourMode()
  const { values, set } = useParams({ sparsity: 0.95, decay: 0.8, steps: 1000, learningRate: 0.05, seed: 1 })
  const { sparsity, decay, steps, learningRate, seed } = values

  const input: SuperpositionInput = useMemo(
    () => ({ features: FEATURES, hidden: HIDDEN, sparsity, decay, steps, learningRate, restarts: RESTARTS, seed }),
    [sparsity, decay, steps, learningRate, seed],
  )
  const stages = useMemo(
    () => [
      contentStage<undefined, SuperpositionResult>({
        name: 'training the toy model',
        module: 'interpreting-transformers/_shared/superposition',
        fn: 'superposition',
        input: () => input,
      }),
    ],
    [input],
  )
  const job = useJob<SuperpositionResult>({ stages, inputs: [input] })
  const result = useLastResult(job.phase === 'done' ? job.result : undefined)
  const stale = job.phase === 'running'

  const reach = useMemo(() => {
    const longest = Math.max(1, ...(result?.norms ?? [1]))
    return Math.ceil(longest * 1.25 * 4) / 4
  }, [result])

  const buildColumns = useCallback(
    (fig: Figure) => {
      const w = result?.weights ?? []
      const xs = Array.from({ length: FEATURES }, (_, i) => w[0]?.[i] ?? 0)
      const ys = Array.from({ length: FEATURES }, (_, i) => w[1]?.[i] ?? 0)
      const shown = result !== undefined
      return cartesian(
        [
          lines([
            {
              name: 'axes',
              x: [-reach, reach, Number.NaN, 0, 0],
              y: [0, 0, Number.NaN, -reach, reach],
              colour: t.muted,
              width: 1,
            },
            ...(shown
              ? [
                  {
                    name: 'feature directions (columns of $W$)',
                    x: xs.flatMap((x) => [0, x, Number.NaN]),
                    y: ys.flatMap((y) => [0, y, Number.NaN]),
                    colour: t.tab0,
                    width: 2.5,
                    opacity: stale ? 0.4 : 1,
                  },
                ]
              : []),
          ]),
          ...(shown
            ? [
                points([
                  {
                    name: 'feature labels',
                    x: xs.map((x) => x * 1.12),
                    y: ys.map((y) => y * 1.12),
                    labels: NAMES,
                    colour: t.fg,
                    symbol: 'none',
                  },
                ]),
              ]
            : []),
        ],
        {
          figure: fig,
          aspect: 'equal',
          legend: false,
          title: 'columns of $W$ in the hidden plane',
          x: { label: 'hidden dimension 1', limits: [-reach, reach] },
          y: { label: 'hidden dimension 2', limits: [-reach, reach] },
        },
      )
    },
    [result, reach, stale, t],
  )

  const buildGram = useCallback(
    (fig: Figure) => {
      const g = result?.gram ?? Array.from({ length: FEATURES }, () => Array.from({ length: FEATURES }, () => 0))
      const bound = Math.max(1, ...g.flat().map(Math.abs))
      return cartesian(
        [
          matrix(g, {
            rowLabels: NAMES,
            colLabels: NAMES,
            ramp: [...palette.diverging.negative, palette.diverging.midpoint[mode], ...palette.diverging.positive],
            centre: 0,
            range: [-bound, bound],
            format: (v) => formatNumber(v, { digits: 2 }),
            colourBar: false,
          }),
        ],
        { figure: fig, title: '$W^\\top W$: squared lengths and interference' },
      )
    },
    [result, mode],
  )

  const stored = result?.norms.filter((n) => n > 0.5).length
  const perFeature =
    result === undefined
      ? undefined
      : HIDDEN /
        Math.max(
          1e-9,
          result.norms.reduce((s, n) => s + n * n, 0),
        )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Five features in two dimensions"
      caption={`Five features, each zero with probability $S$ (the sparsity) and otherwise uniform on $[0, 1]$, feature $i$ weighted by importance $${formatNumber(decay)}^{i - 1}$ in the loss. The model compresses a vector to $h = Wx$ with $W$ of size $2 \\times 5$ and reconstructs it as $\\mathrm{ReLU}(W^\\top h + b)$; it is trained with Adam for the given steps from ${RESTARTS} seeded starts, and the start with the lowest loss is shown. Left: each feature's column of $W$, an arrow in the hidden plane; a feature the model drops has a short arrow. Right: $W^\\top W$, with the squared length of each arrow on the diagonal and the overlap of two arrows off it. With dense features ($S = 0$) the two most important features take one dimension each and the rest are dropped. As $S$ grows the model stores more features than dimensions: first as opposite pairs, which never fire together, then near $S = 0.95$ as a pentagon, at 72° and 144° from each other. A run can stop in a worse arrangement; another seed then shows the usual one.${stale ? ` (Training: ${Math.round(100 * job.progress)}%.)` : ''}${job.phase === 'error' ? ` (The training failed: ${String(job.error)}.)` : ''}`}
      controls={
        <>
          <NumberField
            label="sparsity $S$"
            value={sparsity}
            onChange={(v) => set({ sparsity: Math.min(0.99, Math.max(0, v)) })}
            min={0}
            max={0.99}
            step={0.01}
            ladder={[0, 0.5, 0.8, 0.9, 0.95, 0.98]}
          />
          <NumberField
            label="importance decay"
            value={decay}
            onChange={(v) => set({ decay: v })}
            min={0.3}
            max={1}
            step={0.05}
            ladder={[0.5, 0.7, 0.8, 0.9, 1]}
          />
          <NumberField
            label="training steps"
            value={steps}
            onChange={(v) => set({ steps: Math.max(50, Math.round(v)) })}
            min={50}
            max={5000}
            step={50}
            integer
            ladder={[300, 1000, 3000]}
          />
          <NumberField
            label="learning rate"
            value={learningRate}
            onChange={(v) => set({ learningRate: v })}
            min={0.001}
            max={0.3}
            step={0.005}
            ladder={[0.01, 0.05, 0.1]}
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
        {
          label: 'loss (zero output)',
          value: result
            ? `${formatNumber(result.loss, { digits: 3 })} (${formatNumber(result.zeroLoss, { digits: 3 })})`
            : '…',
        },
        { label: 'features stored ($|W_i| > 0.5$)', value: stored === undefined ? '…' : `${stored} of ${FEATURES}` },
        {
          label: 'dimensions per feature',
          value: perFeature === undefined ? '…' : formatNumber(perFeature, { digits: 2 }),
        },
        { label: 'bias $b$', value: result ? result.bias.map((b) => formatNumber(b, { digits: 2 })).join(', ') : '…' },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" square build={buildColumns} />
        <ResponsiveChart className="min-w-0" aspect={1} build={buildGram} />
      </div>
    </FigureFrame>
  )
}
