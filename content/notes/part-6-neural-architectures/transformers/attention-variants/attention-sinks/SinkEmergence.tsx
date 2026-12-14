import { useCallback, useMemo } from 'react'
import palette from '@design/palette.json'
import { bars, cartesian, heatmap, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  FigureFrame,
  NumberField,
  ResponsiveChart,
  Toggle,
  useJob,
  useParams,
  useTokens,
  Select,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { contentStage } from '@/workers/stage'
import { useLastResult } from '../../_shared/figure'
import { LENGTH, type SinkInput, type SinkResult } from '../_shared/attention-sinks'

const POSITIONS = Array.from({ length: LENGTH - 1 }, (_, i) => i + 1)
const UNIFORM = POSITIONS.map((i) => 1 / (i + 1))

/** Where a trained toy model's heads put their weight when they have nothing to retrieve. */
export function SinkEmergence() {
  const t = useTokens()
  const { values, set } = useParams({
    bos: true as boolean,
    layers: 2,
    steps: 300,
    learningRate: 0.02,
    weightDecay: 0.3,
    seed: 1,
    head: 'auto' as string,
  })
  const input: SinkInput = useMemo(
    () => ({
      bos: values.bos,
      layers: values.layers,
      steps: values.steps,
      learningRate: values.learningRate,
      weightDecay: values.weightDecay,
      seed: values.seed,
    }),
    [values.bos, values.layers, values.steps, values.learningRate, values.weightDecay, values.seed],
  )
  const stages = useMemo(
    () => [
      contentStage<undefined, SinkResult>({
        name: 'training the toy model',
        module: 'attention-variants/_shared/attention-sinks',
        fn: 'sinks',
        input: () => input,
      }),
    ],
    [input],
  )
  const job = useJob<SinkResult>({ stages, inputs: [input] })
  const result = useLastResult(job.phase === 'done' ? job.result : undefined)
  const stale = job.phase === 'running'

  const heads = useMemo(
    () =>
      (result?.trained.idle ?? []).flatMap((layer, l) =>
        layer.map((mass, h) => ({ value: `${l}.${h}`, label: `layer ${l}, head ${h}`, mass })),
      ),
    [result],
  )
  // The head with the most weight on position 0 for idle queries, unless one is chosen.
  const auto = heads.reduce((best, x) => (x.mass > (best?.mass ?? -1) ? x : best), heads[0])
  const chosen = heads.find((x) => x.value === values.head) ?? auto
  const [layer, head] = (chosen?.value ?? '0.0').split('.').map(Number) as [number, number]

  const buildPositions = useCallback(
    (fig: Figure) => {
      const idle = result?.trained.idleAt[layer]?.[head]?.slice(1) ?? []
      const busy = result?.trained.busyAt[layer]?.[head]?.slice(1) ?? []
      const before = result?.initial.idleAt[layer]?.[head]?.slice(1) ?? []
      const opacity = stale ? 0.4 : 1
      return cartesian(
        [
          lines([
            { name: 'uniform, $1/(i + 1)$', x: POSITIONS, y: UNIFORM, colour: t.muted, dash: 'dashed' },
            ...(before.length === POSITIONS.length
              ? [
                  {
                    name: 'idle, before training',
                    x: POSITIONS,
                    y: before,
                    colour: t.tab0,
                    dash: 'dotted' as const,
                    opacity,
                  },
                ]
              : []),
            ...(idle.length === POSITIONS.length
              ? [
                  {
                    name: 'idle',
                    x: POSITIONS,
                    y: idle,
                    colour: t.tab0,
                    width: 2.5,
                    opacity,
                  },
                ]
              : []),
            ...(busy.length === POSITIONS.length
              ? [{ name: 'busy', x: POSITIONS, y: busy, colour: t.tab1, width: 2.5, opacity }]
              : []),
          ]),
        ],
        {
          figure: fig,
          title: 'selected head',
          x: { label: 'query position $i$', limits: [1, LENGTH - 1] },
          y: { label: 'mean weight on position 0', limits: [0, 1] },
        },
      )
    },
    [result, layer, head, stale, t],
  )

  const buildHeads = useCallback(
    (fig: Figure) =>
      heads.length === 0
        ? cartesian([], { figure: fig, title: 'all heads' })
        : cartesian(
            [
              bars(
                heads.map((x) => `L${x.value.replace('.', ' H')}`),
                [
                  { name: 'idle', values: heads.map((x) => x.mass), colour: t.tab0 },
                  {
                    name: 'busy',
                    values: heads.map((x) => {
                      const [l, h] = x.value.split('.').map(Number) as [number, number]
                      return result?.trained.busy[l]?.[h] ?? 0
                    }),
                    colour: t.tab1,
                  },
                ],
              ),
            ],
            {
              figure: fig,
              title: 'all heads',
              x: { label: 'layer and head' },
              y: { label: 'mean weight on position 0', limits: [0, 1] },
            },
          ),
    [heads, result, t],
  )

  const buildMap = useCallback(
    (fig: Figure) => {
      const map = result?.maps[layer]?.[head] ?? []
      const text = result?.text ?? []
      if (map.length === 0) return cartesian([], { figure: fig, title: 'one window' })
      return cartesian(
        [
          // Rows flipped (heatmap rows run bottom-up): query 0 at the top, the tokens above it.
          heatmap([...map].reverse(), {
            x: map.map((_, j) => j),
            y: map.map((_, i) => i),
            smooth: 'cells',
            ramp: palette.sequential,
            range: [0, 1],
            label: 'weight',
          }),
          points([
            {
              name: 'tokens',
              x: text.map((_, j) => j),
              y: text.map(() => LENGTH),
              symbol: 'none',
              labels: text,
              labelPosition: 'inside',
            },
          ]),
        ],
        {
          figure: fig,
          aspect: 'equal',
          legend: false,
          adjustable: 'box',
          title: 'one window',
          x: { label: 'key position', limits: [-0.5, LENGTH - 0.5] },
          y: {
            label: 'query position',
            limits: [-0.5, LENGTH + 0.5],
            format: (v: number) => (Number.isInteger(v) && v >= 0 && v < LENGTH ? String(LENGTH - 1 - v) : ''),
          },
        },
      )
    },
    [result, layer, head],
  )

  const pct = (v: number | undefined) => (v === undefined ? '…' : `${formatNumber(100 * v, { digits: 3 })}%`)
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="A head with nothing to retrieve parks its weight on the first token"
      purpose="Train a small transformer on a task where some queries have nothing to retrieve, and compare where its heads put their weight with and without a beginning-of-sequence token."
      caption={`A ${values.layers}-layer transformer (width 16, two heads per layer, rotary positions) trained in the worker with AdamW on 512 windows of 16 tokens: letters a to h, each replaced with probability 0.12 by a marker |. The target at each position is the letter that followed the most recent marker, or "none" before any marker has been followed by a letter. A head that retrieves that letter has nothing to retrieve at the "idle" positions before the first marker; every letter's value carries its identity, so attending to letters would add noise. Top left: the selected head's mean weight on position 0 at each query position, for idle and busy queries, against the $1/(i + 1)$ of uniform causal attention. Top right: every head's mean weight on position 0. Bottom: the selected head's weights on one window (row $i$ is query $i$, from the top; the tokens are written above). With a beginning-of-sequence token (⊢) at position 0, the retrieval head sends most of an idle query's weight there and almost none once it has something to retrieve. Without it, position 0 is an ordinary letter and idle queries spread their weight near uniformly.${stale ? ` (Training: ${Math.round(100 * job.progress)}%.)` : ''}${job.phase === 'error' ? ` (The training failed: ${String(job.error)}.)` : ''}`}
      controls={
        <>
          <Toggle
            label="beginning-of-sequence token"
            value={values.bos}
            onChange={(v) => set({ bos: v, head: 'auto' })}
          />
          <Select
            label="head"
            value={chosen?.value ?? 'auto'}
            options={
              heads.length > 0
                ? heads.map((x) => ({ value: x.value, label: x.label }))
                : [{ value: 'auto', label: 'training…' }]
            }
            onChange={(v) => set({ head: v })}
          />
          <NumberField
            label="layers"
            value={values.layers}
            onChange={(v) => set({ layers: v, head: 'auto' })}
            min={1}
            max={4}
            step={1}
            integer
          />
          <NumberField
            label="training steps"
            value={values.steps}
            onChange={(v) => set({ steps: v })}
            min={50}
            max={1200}
            step={50}
            integer
            ladder={[150, 300, 600]}
          />
          <NumberField
            label="learning rate"
            value={values.learningRate}
            onChange={(v) => set({ learningRate: v })}
            min={0.001}
            max={0.1}
            log
            ladder={[0.005, 0.01, 0.02, 0.05]}
          />
          <NumberField
            label="weight decay $\lambda$"
            value={values.weightDecay}
            onChange={(v) => set({ weightDecay: v })}
            min={0}
            max={1}
            step={0.05}
            ladder={[0, 0.1, 0.3]}
          />
          <NumberField
            label="seed"
            value={values.seed}
            onChange={(v) => set({ seed: Math.max(0, Math.round(v)), head: 'auto' })}
            min={0}
            max={999}
            step={1}
            integer
          />
        </>
      }
      readouts={[
        { label: 'idle queries, weight on position 0', value: pct(result?.trained.idle[layer]?.[head]) },
        { label: 'busy queries, weight on position 0', value: pct(result?.trained.busy[layer]?.[head]) },
        { label: 'uniform attention, idle queries', value: pct(result?.uniform.idle) },
        { label: 'accuracy, idle positions', value: pct(result?.accuracy.idle) },
        { label: 'accuracy, busy positions', value: pct(result?.accuracy.busy) },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" aspect={1.2} build={buildPositions} />
        <ResponsiveChart className="min-w-0" aspect={1.2} build={buildHeads} />
        <ResponsiveChart className="mx-auto w-full max-w-[440px] min-w-0 md:col-span-2" square build={buildMap} />
      </div>
    </FigureFrame>
  )
}
