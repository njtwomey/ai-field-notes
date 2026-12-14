import { useCallback, useMemo } from 'react'
import { bars, cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  useJob,
  useParams,
  useTokens,
  Choice,
  Select,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { contentStage } from '@/workers/stage'
import { useLastResult } from '../_shared/figure'
import { TOKEN_NAMES, TOKENS } from '../_shared/circuits'
import { GRID, type SteeringInput, type SteeringResult, type SteeringSite } from '../_shared/steering'

type Direction = 'mean-difference' | 'random'
type Where = 'last' | 'all'
const SITES: { value: SteeringSite; label: string }[] = [
  { value: 'layer1.out', label: 'after layer 1' },
  { value: 'layer0.out', label: 'after layer 0' },
]
const DIRECTIONS: { value: Direction; label: string }[] = [
  { value: 'mean-difference', label: 'difference of means' },
  { value: 'random', label: 'random, same length' },
]
const WHERE: { value: Where; label: string }[] = [
  { value: 'last', label: 'last position' },
  { value: 'all', label: 'every position' },
]
const TARGETS = Array.from({ length: TOKENS }, (_, i) => ({ value: i, label: TOKEN_NAMES[i] ?? String(i) }))
const ORDINARY = TOKEN_NAMES.slice(0, TOKENS)

/**
 * Steering the planted induction model: a vector added to the residual stream with a draggable scale. Left: the
 * probability of the target and of the model's own answer at the last position, and how often the earlier repeated
 * positions still predict the right token, against the scale. Right: the next-token distribution at the chosen scale.
 */
export function SteeringSweep() {
  const t = useTokens()
  const { values, set } = useParams({
    site: 'layer1.out' as SteeringSite,
    target: 3,
    direction: 'mean-difference' as Direction,
    where: 'all' as Where,
    promptSeed: 3,
    maxScale: 3,
    scale: 0.8,
  })
  const { site, target, direction, where, promptSeed, maxScale, scale } = values

  const input: SteeringInput = useMemo(
    () => ({ site, target, direction, where, promptSeed, maxScale }),
    [site, target, direction, where, promptSeed, maxScale],
  )
  const stages = useMemo(
    () => [
      contentStage<undefined, SteeringResult>({
        name: 'sweeping the steering scale',
        module: 'interpreting-transformers/_shared/steering',
        fn: 'steering',
        input: () => input,
      }),
    ],
    [input],
  )
  const job = useJob<SteeringResult>({ stages, inputs: [input] })
  const result = useLastResult(job.phase === 'done' ? job.result : undefined)
  const stale = job.phase === 'running'

  const index = useMemo(() => {
    if (!result) return 0
    const n = result.scales.length - 1
    return Math.max(0, Math.min(n, Math.round((scale / Math.max(1e-9, result.input.maxScale)) * n)))
  }, [result, scale])

  const buildSweep = useCallback(
    (fig: Figure) => {
      const xs = result?.scales ?? []
      const answerName = result ? (TOKEN_NAMES[result.answer] ?? '?') : '?'
      return cartesian(
        [
          lines([
            {
              name: `$P$(${TOKEN_NAMES[target]}) at the last position`,
              x: xs,
              y: result?.targetProbability ?? [],
              colour: t.tab0,
              width: 2,
              opacity: stale ? 0.4 : 1,
            },
            {
              name: `$P$(${answerName}), the unsteered answer`,
              x: xs,
              y: result?.answerProbability ?? [],
              colour: t.tab1,
              width: 2,
              opacity: stale ? 0.4 : 1,
            },
            {
              name: 'copying accuracy at earlier positions',
              x: xs,
              y: result?.copying ?? [],
              colour: t.tab2,
              width: 2,
              dash: 'dashed',
              opacity: stale ? 0.4 : 1,
            },
          ]),
        ],
        {
          figure: fig,
          title: 'effect against the scale $\\alpha$',
          x: { label: 'steering scale $\\alpha$', limits: [0, maxScale] },
          y: { label: 'probability or accuracy', limits: [0, 1.02] },
        },
      )
    },
    [result, target, maxScale, stale, t],
  )

  const buildDistribution = useCallback(
    (fig: Figure) => {
      const dist = result?.distributions[index] ?? []
      return cartesian(
        dist.length > 0
          ? [
              bars(ORDINARY, [
                { name: 'next-token probability', values: ORDINARY.map((_, i) => dist[i] ?? 0), colour: t.tab0 },
              ]),
            ]
          : [],
        {
          figure: fig,
          legend: false,
          title: `next token at the last position, $\\alpha$ = ${formatNumber(result?.scales[index] ?? scale, { digits: 2 })}`,
          x: { label: 'token' },
          y: { label: 'probability', limits: [0, 1] },
        },
      )
    },
    [result, index, scale, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Steering a planted induction model"
      caption={`The planted two-layer model of the induction-head note reads a prompt of six distinct tokens followed by the first five again, and predicts the sixth by copying. The steering vector for the target token is read from 120 other prompts: the mean of the stream at the last position over prompts whose answer is the target, minus the mean over the rest (or a random vector of the same length). It is added, times $\\alpha$, to the stream after the chosen block, at the last position or at every position. Drag the vertical line (or type $\\alpha$) to read the distribution at one scale. After layer 1 the difference of means lies along the target's direction in the output subspace, and once $\\alpha$ times its length matches the copied signal the target overtakes the copied answer; added at every position it overrides the copying everywhere at the same scale. After layer 0 the answer is not yet in the stream, the difference of means is short and points nowhere useful, and a large $\\alpha$ only degrades the copy. A random vector of the same length leaves the target improbable at every scale.${stale ? ` (Computing: ${Math.round(100 * job.progress)}%.)` : ''}${job.phase === 'error' ? ` (The sweep failed: ${String(job.error)}.)` : ''}`}
      controls={
        <>
          <Select label="steer towards" value={target} options={TARGETS} onChange={(v) => set({ target: v })} />
          <Choice label="add after" value={site} options={SITES} onChange={(v) => set({ site: v })} width="auto" />
          <Choice
            label="direction"
            value={direction}
            options={DIRECTIONS}
            onChange={(v) => set({ direction: v })}
            width="auto"
          />
          <Choice label="positions" value={where} options={WHERE} onChange={(v) => set({ where: v })} width="auto" />
          <NumberField
            label="scale $\alpha$"
            value={scale}
            onChange={(v) => set({ scale: Math.min(maxScale, Math.max(0, v)) })}
            min={0}
            max={maxScale}
            step={maxScale / (GRID - 1)}
          />
          <NumberField
            label="largest $\alpha$"
            value={maxScale}
            onChange={(v) => set({ maxScale: Math.max(0.5, v) })}
            min={0.5}
            max={20}
            step={0.5}
            ladder={[1, 3, 10]}
          />
          <NumberField
            label="prompt seed"
            value={promptSeed}
            onChange={(v) => set({ promptSeed: Math.max(0, Math.round(v)) })}
            min={0}
            max={999}
            step={1}
            integer
          />
        </>
      }
      readouts={[
        { label: 'prompt', value: result ? result.prompt.map((tok) => TOKEN_NAMES[tok]).join(' ') : '…' },
        { label: 'unsteered answer', value: result ? (TOKEN_NAMES[result.answer] ?? '?') : '…' },
        {
          label: '|v| (stream length)',
          value: result
            ? `${formatNumber(result.norm, { digits: 2 })} (${formatNumber(result.streamNorm, { digits: 2 })})`
            : '…',
        },
        {
          label: 'prompts with the target as answer',
          value: result ? `${result.positives} of ${result.positives + result.negatives}` : '…',
        },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart
          className="min-w-0"
          aspect={1.2}
          build={buildSweep}
          overlay={
            <DraggableLine
              colour={t.tab3}
              axis="x"
              value={scale}
              onChange={(v) => set({ scale: v })}
              min={0}
              max={maxScale}
              step={maxScale / (GRID - 1)}
              label="$\alpha$"
            />
          }
        />
        <ResponsiveChart className="min-w-0" aspect={1.2} build={buildDistribution} />
      </div>
    </FigureFrame>
  )
}
