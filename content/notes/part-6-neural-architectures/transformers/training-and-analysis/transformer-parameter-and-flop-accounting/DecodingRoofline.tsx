import { useCallback, useMemo } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  useParams,
  useTokens,
  Select,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { decodeFlops, decodeStep, H100, kvBytesPerToken, MODELS, parameterCounts } from '../_shared/transformer-cost'

// The x axis is log2 of the batch size, from 1 to 1024 sequences.
const LOG_B = Array.from({ length: 101 }, (_, i) => i * 0.1)
const OPTIONS = MODELS.map((m) => ({ value: m.id, label: m.label }))
const RIDGE = H100.peakFlops / H100.bandwidth

/** Decoding throughput of a model on an H100 against the batch size: memory traffic against arithmetic. */
export function DecodingRoofline() {
  const tk = useTokens()
  const { values, set } = useParams({ model: 'llama3-8b' as string, context: 4096, logBatch: 4 })
  const shape = MODELS.find((m) => m.id === values.model) ?? MODELS[0]
  const context = Math.max(1, Math.round(values.context))
  const batch = Math.round(2 ** values.logBatch)

  const curves = useMemo(() => {
    if (shape === undefined) return { achieved: [], compute: [], weightsOnly: [] }
    const p = parameterCounts(shape)
    const weightBytes = 2 * (p.nonEmbedding + shape.vocabulary * shape.width)
    const perToken = decodeFlops(shape, context).total
    return {
      achieved: LOG_B.map((lb) => decodeStep(shape, { context, batch: 2 ** lb }).tokensPerSecond),
      compute: LOG_B.map(() => H100.peakFlops / perToken),
      weightsOnly: LOG_B.map((lb) => (2 ** lb * H100.bandwidth) / weightBytes),
    }
  }, [shape, context])

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name: 'compute ceiling: peak FLOP/s ÷ FLOPs per token',
              x: LOG_B,
              y: curves.compute,
              colour: tk.muted,
              dash: 'dashed',
            },
            {
              name: 'if the cache were free: weights read once per step',
              x: LOG_B,
              y: curves.weightsOnly,
              colour: tk.tab1,
              dash: 'dotted',
            },
            {
              name: 'tokens per second, weights and cache read every step',
              x: LOG_B,
              y: curves.achieved,
              colour: tk.tab0,
              width: 2.5,
            },
          ]),
        ],
        {
          figure: fig,
          x: {
            label: 'batch size $B$ (sequences decoded together)',
            limits: [0, 10],
            ticks: { interval: 1 },
            format: (v) => formatNumber(2 ** v),
          },
          y: { label: 'tokens per second', scale: 'log', limits: [10, 1e6] },
        },
      ),
    [curves, tk],
  )

  const step = shape === undefined ? undefined : decodeStep(shape, { context, batch })
  const cacheShare =
    shape === undefined || step === undefined ? 0 : (batch * context * kvBytesPerToken(shape)) / step.bytes
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Decoding is bound by memory traffic"
      purpose="Change the batch size and the context to see when one decoding step is limited by reading weights and cache, and when by arithmetic."
      caption={`Tokens generated per second by one H100 (989 TFLOP/s dense bf16, 3.35 TB/s) decoding $B$ sequences together, each with ${formatNumber(context)} cached tokens, by the roofline model: a step takes the longer of its FLOPs at peak rate and its bytes at full bandwidth. Each step reads every weight once for the whole batch and every sequence's own KV cache. With the cache ignored (dotted), throughput would grow in proportion to $B$ until it met the compute ceiling (dashed). The cache grows with $B$, so the solid curve flattens once the cache, not the weights, fills most of the traffic, and stays well below the ceiling: decoding remains memory-bound. A smaller cache, from grouped-query attention or a shorter context, raises the plateau. The model ignores memory capacity: the last readout says when the weights and caches exceed the 80 GB of one H100. Drag the vertical line to change $B$.`}
      controls={
        <>
          <Select label="model" value={values.model} options={OPTIONS} onChange={(v) => set({ model: v })} />
          <NumberField
            label="cached tokens per sequence"
            value={values.context}
            onChange={(v) => set({ context: v })}
            min={1}
            max={131072}
            step={1}
            integer
            log
            ladder={[512, 2048, 8192, 32768, 131072]}
          />
        </>
      }
      readouts={[
        { label: 'batch B', value: formatNumber(batch) },
        { label: 'step time', value: step ? `${formatNumber(step.stepTime * 1e3, { digits: 3 })} ms` : '…' },
        { label: 'tokens per second', value: step ? formatNumber(step.tokensPerSecond, { digits: 3 }) : '…' },
        { label: 'FLOPs per byte read', value: step ? formatNumber(step.intensity, { digits: 3 }) : '…' },
        { label: 'H100 ridge point', value: `${formatNumber(RIDGE, { digits: 3 })} FLOPs per byte` },
        { label: 'cache share of bytes read', value: `${formatNumber(100 * cacheShare, { digits: 3 })}%` },
        { label: 'bound', value: step?.bound ?? '…' },
        {
          label: 'weights and cache in memory',
          value: step
            ? `${formatNumber(step.bytes / 1e9, { digits: 3 })} GB${step.bytes > 80e9 ? ', more than the 80 GB of one H100' : ''}`
            : '…',
        },
      ]}
    >
      <ResponsiveChart
        aspect={720 / 280}
        narrowAspect={1.3}
        build={build}
        overlay={
          <DraggableLine
            axis="x"
            value={values.logBatch}
            onChange={(v) => set({ logBatch: Math.min(10, Math.max(0, Math.round(v))) })}
            min={0}
            max={10}
            step={1}
            label="batch $B$"
            colour={tk.tab2}
          />
        }
      />
    </FigureFrame>
  )
}
