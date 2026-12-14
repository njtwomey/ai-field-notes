import { useCallback, useMemo } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import { type Figure, niceRange } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  useParams,
  useTokens,
  useHeldRange,
  Choice,
  Select,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { Button } from '@/components/ui/button'
import { slotColour } from '../../../_shared/axis-helpers'

const MAX_LEN = 32768
const LENGTHS = Array.from({ length: 65 }, (_, i) => (i * MAX_LEN) / 64)
const GIB = 2 ** 30

type Precision = '4' | '2' | '1' | '0.5'
const PRECISIONS: { value: Precision; label: string }[] = [
  { value: '4', label: 'fp32' },
  { value: '2', label: 'fp16' },
  { value: '1', label: 'fp8' },
  { value: '0.5', label: '4-bit' },
]

type HeadDim = '64' | '128' | '256'
const HEAD_DIMS: { value: HeadDim; label: string }[] = [
  { value: '64', label: '64' },
  { value: '128', label: '128' },
  { value: '256', label: '256' },
]

/** Cache bytes = 2 (K and V) · layers · KV heads · head width · tokens · batch · bytes per value. */
const cacheGiB = (layers: number, kvHeads: number, dHead: number, bytes: number, batch: number, tokens: number) =>
  (2 * layers * kvHeads * dHead * tokens * batch * bytes) / GIB

const snapLength = (v: number) => Math.max(0, Math.min(MAX_LEN, Math.round(v / 256) * 256))

export function CacheMemory() {
  const { values, set } = useParams({
    layers: 80,
    heads: 64,
    groups: 8,
    dHead: '128' as HeadDim,
    precision: '2' as Precision,
    batch: 1,
    length: 4096,
  })
  const t = useTokens()

  const kvGroups = Math.min(values.groups, values.heads)
  const bytes = Number(values.precision)
  const dh = Number(values.dHead)

  const series = useMemo(() => {
    const line = (name: string, kvHeads: number, slot: number) => ({
      name,
      x: LENGTHS,
      y: LENGTHS.map((n) => cacheGiB(values.layers, kvHeads, dh, bytes, values.batch, n)),
      slot,
    })
    return [
      line(`multi-head (${values.heads} KV heads)`, values.heads, 0),
      line(`grouped-query (${kvGroups} KV heads)`, kvGroups, 1),
      line('multi-query (1 KV head)', 1, 2),
    ]
  }, [values.layers, values.heads, kvGroups, dh, bytes, values.batch])
  const top = useHeldRange(niceRange([0, Math.max(1e-9, ...series.flatMap((s) => s.y))]))

  const at = (kvHeads: number) => formatNumber(cacheGiB(values.layers, kvHeads, dh, bytes, values.batch, values.length))
  const perToken = (2 * values.layers * kvGroups * dh * bytes) / 1024

  const preset = (layers: number, heads: number, groups: number) =>
    set({ layers, heads, groups, dHead: '128', precision: '2' })

  const build = useCallback(
    (fig: Figure) =>
      cartesian([lines(series.map((s) => ({ name: s.name, x: s.x, y: s.y, colour: slotColour(t, s.slot) })))], {
        figure: fig,
        x: { label: 'tokens cached per sequence', limits: [0, MAX_LEN] },
        y: { label: 'cache size (GiB)', limits: [0, top[1]] },
      }),
    [series, top, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="KV cache memory against sequence length"
      purpose="Change the model's shape, the precision and the batch size to compare KV cache sizes for multi-head, grouped-query and multi-query attention."
      caption="Cache size grows linearly with the number of cached tokens, with a slope set by layers × KV heads × head width × bytes. Grouped-query attention divides the slope by the number of query heads per KV head, and multi-query attention by the number of query heads. Drag the amber vertical line to read the three sizes at a given length."
      controls={
        <>
          <NumberField
            label="layers"
            value={values.layers}
            onChange={(v) => set({ layers: v })}
            min={1}
            max={128}
            step={1}
            integer
          />
          <NumberField
            label="query heads"
            value={values.heads}
            onChange={(v) => set({ heads: v })}
            min={1}
            max={128}
            step={1}
            integer
          />
          <NumberField
            label="KV heads for grouped-query"
            value={values.groups}
            onChange={(v) => set({ groups: v })}
            min={1}
            max={64}
            step={1}
            integer
          />
          <Choice label="head width" value={values.dHead} options={HEAD_DIMS} onChange={(v) => set({ dHead: v })} />
          <Select
            label="cache precision"
            value={values.precision}
            options={PRECISIONS}
            onChange={(v) => set({ precision: v })}
          />
          <NumberField
            label="batch size"
            value={values.batch}
            onChange={(v) => set({ batch: v })}
            min={1}
            max={64}
            step={1}
            integer
          />
          <NumberField
            label="tokens cached"
            value={values.length}
            onChange={(v) => set({ length: v })}
            min={0}
            max={MAX_LEN}
            step={256}
            integer
          />
          <div className="flex flex-wrap gap-2">
            <Button variant="outline" size="sm" onClick={() => preset(32, 32, 32)}>
              Llama 2 7B
            </Button>
            <Button variant="outline" size="sm" onClick={() => preset(80, 64, 8)}>
              Llama 2 70B
            </Button>
          </div>
        </>
      }
      readouts={[
        { label: 'multi-head', value: `${at(values.heads)} GiB` },
        { label: 'grouped-query', value: `${at(kvGroups)} GiB` },
        { label: 'multi-query', value: `${at(1)} GiB` },
        { label: 'grouped-query per token', value: `${formatNumber(perToken)} KiB` },
      ]}
    >
      <ResponsiveChart
        aspect={720 / 320}
        narrowAspect={350 / 320}
        build={build}
        overlay={
          <DraggableLine
            colour={t.tab3}
            axis="x"
            value={values.length}
            onChange={(v) => set({ length: snapLength(v) })}
            min={0}
            max={MAX_LEN}
            step={256}
            label="tokens"
          />
        }
      />
    </FigureFrame>
  )
}
