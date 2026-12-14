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
  useHeldRange,
  Choice,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { slotColour } from '../../../_shared/figure-helpers'

const GB = 1e9
const MAX_S = 16384
const LENGTHS = Array.from({ length: 64 }, (_, i) => ((i + 1) * MAX_S) / 64)

type Preset = '1.3' | '7' | '175'
const PRESETS: { value: Preset; label: string }[] = [
  { value: '1.3', label: '1.3B' },
  { value: '7', label: '7B' },
  { value: '175', label: '175B' },
]
/** Width h, heads a and layers L; parameters are about 12 L h². */
const SHAPES: Record<Preset, { h: number; a: number; layers: number }> = {
  '1.3': { h: 2048, a: 16, layers: 24 },
  '7': { h: 4096, a: 32, layers: 32 },
  '175': { h: 12288, a: 96, layers: 96 },
}

type Tp = '1' | '2' | '4' | '8'
const TPS: { value: Tp; label: string }[] = [
  { value: '1', label: '1' },
  { value: '2', label: '2' },
  { value: '4', label: '4' },
  { value: '8', label: '8' },
]

/** Activation bytes for all layers, 16-bit, with tensor and sequence parallelism of degree t (Korthikanti et al.). */
function activations(s: number, b: number, h: number, a: number, layers: number, t: number) {
  const full = (s * b * h * (34 + (5 * a * s) / h) * layers) / t
  const selective = (s * b * h * 34 * layers) / t
  const recompute = (2 * s * b * h * layers) / t
  return { full, selective, recompute }
}

/** Whole decades around the positive values, for a log axis. */
const decades = (values: number[]): [number, number] => {
  const pos = values.filter((v) => v > 0)
  return [10 ** Math.floor(Math.log10(Math.min(...pos))), 10 ** Math.ceil(Math.log10(Math.max(...pos)))]
}

export function TrainingMemory() {
  const tk = useTokens()
  const { values, set } = useParams({ preset: '7' as Preset, tp: '1' as Tp, batch: 1, len: 4096 })
  const { h, a, layers } = SHAPES[values.preset]
  const t = Number(values.tp)
  const modelState = (16 * 12 * layers * h * h) / t

  const series = useMemo(() => {
    const act = LENGTHS.map((s) => activations(s, values.batch, h, a, layers, t))
    return [
      { name: 'weights, gradients, Adam (16 bytes each)', y: LENGTHS.map(() => modelState / GB) },
      { name: 'activations, stored', y: act.map((v) => v.full / GB) },
      { name: 'activations, selective recompute', y: act.map((v) => v.selective / GB) },
      { name: 'activations, full recompute', y: act.map((v) => v.recompute / GB) },
    ]
  }, [values.batch, h, a, layers, t, modelState])
  const yRange = useHeldRange(decades([...series.flatMap((s) => s.y), 80]))

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            ...series.map((s, i) => ({ name: s.name, x: LENGTHS, y: s.y, colour: slotColour(tk, i) })),
            { name: '80 GB device', x: [LENGTHS[0], MAX_S], y: [80, 80], colour: tk.muted, dash: 'dashed' as const },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'sequence length $s$ (tokens)', limits: [LENGTHS[0], MAX_S] },
          y: { label: 'GB per device', scale: 'log', limits: yRange },
        },
      ),
    [series, yRange, tk],
  )

  const now = activations(values.len, values.batch, h, a, layers, t)

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Training memory per device against sequence length"
      purpose="Change the model, the batch size and the tensor-parallel degree to compare model-state and activation memory against sequence length."
      controls={
        <>
          <Choice label="model" value={values.preset} options={PRESETS} onChange={(v) => set({ preset: v })} />
          <Choice label="tensor-parallel degree $t$" value={values.tp} options={TPS} onChange={(v) => set({ tp: v })} />
          <NumberField
            label="micro-batch size $b$"
            value={values.batch}
            onChange={(v) => set({ batch: v })}
            min={1}
            max={16}
            step={1}
            integer
          />
          <NumberField
            label="sequence length $s$"
            value={values.len}
            onChange={(v) => set({ len: v })}
            min={256}
            max={MAX_S}
            step={256}
            integer
          />
        </>
      }
      readouts={[
        { label: 'model state', value: `${formatNumber(modelState / GB)} GB` },
        { label: 'activations stored', value: `${formatNumber(now.full / GB)} GB` },
        { label: 'selective', value: `${formatNumber(now.selective / GB)} GB` },
        { label: 'full recompute', value: `${formatNumber(now.recompute / GB)} GB` },
        { label: '5as/h against 34', value: formatNumber((5 * a * values.len) / h) },
      ]}
      caption="Model state is fixed by the parameter count. Stored activations grow linearly in sequence length $s$ from the $34sbh$ term and quadratically from the $5as^2b$ attention term. Selective recomputation drops the quadratic term; full recomputation keeps only each layer's input. Tensor parallelism with sequence parallelism divides everything by $t$. Drag the pink vertical line to read the values at a length."
    >
      <ResponsiveChart
        aspect={720 / 320}
        narrowAspect={1.5}
        build={build}
        overlay={
          <DraggableLine
            colour={tk.tab4}
            axis="x"
            value={values.len}
            onChange={(v) => set({ len: Math.min(MAX_S, Math.max(256, Math.round(v / 256) * 256)) })}
            min={256}
            max={MAX_S}
            step={256}
            label="s"
          />
        }
      />
    </FigureFrame>
  )
}
