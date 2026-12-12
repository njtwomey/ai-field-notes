import { useCallback, useMemo } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  Choice,
  DraggableLine,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { fitRange, plotAspect, useHeldRange } from '../../../_shared/figure-helpers'

// NVIDIA A100 80 GB SXM: 2.039 TB/s memory bandwidth, 312 TFLOP/s dense bf16, 80 GB of memory.
const BANDWIDTH = 2.039e12
const PEAK = 312e12
const CAPACITY = 80e9
// Llama 2 7B shape: 6.7e9 parameters, 32 layers, 32 query heads of width 128.
const PARAMS = 6.7e9
const LAYERS = 32
const HEAD_DIM = 128
const MAX_BATCH = 256
const BATCHES = Array.from({ length: MAX_BATCH }, (_, i) => i + 1)

type Bits = '16' | '8' | '4'
const BITS: { value: Bits; label: string }[] = [
  { value: '16', label: '16-bit' },
  { value: '8', label: '8-bit' },
  { value: '4', label: '4-bit' },
]

type KvHeads = '32' | '8'
const KV_HEADS: { value: KvHeads; label: string }[] = [
  { value: '32', label: 'multi-head (32)' },
  { value: '8', label: 'grouped-query (8)' },
]

/** Time of one decode step for a batch: the larger of memory traffic time and arithmetic time. */
function step(batch: number, weightBytes: number, kvPerToken: number, context: number) {
  const memory = (weightBytes + batch * context * kvPerToken) / BANDWIDTH
  const compute = (2 * PARAMS * batch) / PEAK
  return { time: Math.max(memory, compute), memoryBound: memory >= compute }
}

/** One of the two panels: the batches that fit in colour, the rest in grey. */
function chart(
  fig: Figure,
  name: string,
  s: { fits: number[]; over: number[] },
  colour: string,
  muted: string,
  limits: readonly [number, number],
) {
  return cartesian(
    [
      lines([
        { name, x: BATCHES, y: s.fits, colour },
        { name: 'does not fit in 80 GB', x: BATCHES, y: s.over, colour: muted },
      ]),
    ],
    { figure: fig, x: { label: 'batch size', limits: [1, MAX_BATCH] }, y: { label: name, limits } },
  )
}

export function ServingRoofline() {
  const t = useTokens()
  const { values, set } = useParams({ batch: 16, context: 1024, bits: '16' as Bits, kvHeads: '32' as KvHeads })

  const weightBytes = (PARAMS * Number(values.bits)) / 8
  const kvPerToken = 2 * LAYERS * Number(values.kvHeads) * HEAD_DIM * 2
  const maxBatch = Math.floor((CAPACITY - weightBytes) / (values.context * kvPerToken))

  const { throughput, latency } = useMemo(() => {
    const times = BATCHES.map((b) => step(b, weightBytes, kvPerToken, values.context).time)
    // Batches that fit draw in colour; the rest in grey. The grey part starts at the last fitting batch so the two join.
    const split = (y: number[]) => ({
      fits: BATCHES.map((b, i) => (b <= maxBatch ? y[i] : NaN)),
      over: BATCHES.map((b, i) => (b >= maxBatch ? y[i] : NaN)),
      all: y,
    })
    return {
      throughput: split(times.map((s, i) => BATCHES[i] / s)),
      latency: split(times.map((s) => 1000 * s)),
    }
  }, [weightBytes, kvPerToken, values.context, maxBatch])

  const now = step(values.batch, weightBytes, kvPerToken, values.context)
  const throughputRange = useHeldRange(fitRange(throughput.all, { zero: true }))
  const latencyRange = useHeldRange(fitRange(latency.all, { zero: true }))

  const buildThroughput = useCallback(
    (fig: Figure) => chart(fig, 'tokens per second', throughput, t.tab0, t.muted, throughputRange),
    [throughput, throughputRange, t],
  )
  const buildLatency = useCallback(
    (fig: Figure) => chart(fig, 'ms per token', latency, t.tab1, t.muted, latencyRange),
    [latency, latencyRange, t],
  )

  const batchLine = (
    <DraggableLine
      axis="x"
      value={values.batch}
      onChange={(v) => set({ batch: Math.round(v) })}
      min={1}
      max={MAX_BATCH}
      step={1}
      label="batch"
    />
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Decode throughput and latency of a 7B model on one A100"
      purpose="Change the batch size, context, weight precision and KV heads to see decode throughput and latency and what limits them."
      controls={
        <>
          <NumberField
            label="batch size"
            value={values.batch}
            onChange={(v) => set({ batch: v })}
            min={1}
            max={MAX_BATCH}
            step={1}
            integer
          />
          <NumberField
            label="tokens of context per sequence"
            value={values.context}
            onChange={(v) => set({ context: v })}
            min={128}
            max={8192}
            step={128}
            integer
          />
          <Choice label="weight precision" value={values.bits} options={BITS} onChange={(v) => set({ bits: v })} />
          <Choice label="KV heads" value={values.kvHeads} options={KV_HEADS} onChange={(v) => set({ kvHeads: v })} />
        </>
      }
      readouts={[
        { label: 'step time', value: `${formatNumber(1000 * now.time)} ms` },
        { label: 'throughput', value: `${formatNumber(values.batch / now.time)} tokens/s` },
        { label: 'limited by', value: now.memoryBound ? 'memory bandwidth' : 'arithmetic' },
        { label: 'largest batch that fits', value: formatNumber(Math.max(maxBatch, 0)) },
      ]}
      caption="Each decode step reads every weight and every cached key and value once, and does two operations per weight per sequence. At small batch sizes the weights dominate the traffic, so throughput grows almost linearly with batch size at little cost in latency. At larger batches the KV cache dominates, and throughput levels off. Grey marks batch sizes whose cache does not fit in memory. Drag either vertical line to change the batch size."
    >
      <div className="space-y-4">
        <ResponsiveChart aspect={plotAspect(220)} narrowAspect={1.8} build={buildThroughput} overlay={batchLine} />
        <ResponsiveChart aspect={plotAspect(220)} narrowAspect={1.8} build={buildLatency} overlay={batchLine} />
      </div>
    </FigureFrame>
  )
}
