import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  useParams,
  useTokens,
  Choice,
  Select,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { Button } from '@/components/ui/button'
import { cacheBytes, divisors, GIB, gqaIntensity, gqaNumbers, groupOf, H100_RIDGE } from '../_shared/cache-arithmetic'

type Precision = '4' | '2' | '1'
const PRECISIONS: { value: Precision; label: string }[] = [
  { value: '4', label: 'fp32' },
  { value: '2', label: 'fp16 / bf16' },
  { value: '1', label: 'fp8' },
]
type HeadWidth = '64' | '128' | '256'
const HEAD_WIDTHS: { value: HeadWidth; label: string }[] = [
  { value: '64', label: '64' },
  { value: '128', label: '128' },
  { value: '256', label: '256' },
]

/** The x axis: log2 of the number of key-value heads, up to log2 of the number of query heads. */
const gAxis = (top: number) => ({
  label: 'key-value heads $g$ (log scale)',
  limits: [-0.2, Math.max(0.2, top + 0.2)] as [number, number],
  ticks: { interval: 1 },
  format: (v: number) => formatNumber(2 ** v),
})

/** KV-cache size and decode arithmetic intensity against the number of key-value heads, with the head grouping drawn. */
export function KvHeadSweep() {
  const t = useTokens()
  const { values, set } = useParams({
    layers: 32,
    heads: 32,
    kvHeads: 8,
    headWidth: '128' as HeadWidth,
    precision: '2' as Precision,
    context: 8192,
    batch: 1,
  })
  const heads = Math.max(1, Math.round(values.heads))
  const options = useMemo(() => divisors(heads), [heads])
  // The nearest divisor of h to the requested number of key-value heads.
  const g = options.reduce(
    (best, d) => (Math.abs(Math.log2(d / values.kvHeads)) < Math.abs(Math.log2(best / values.kvHeads)) ? d : best),
    1,
  )
  const dh = Number(values.headWidth)
  const b = Number(values.precision)
  const gib = (kv: number) => cacheBytes(gqaNumbers(kv, dh), values.layers, values.context, values.batch, b) / GIB
  const top = Math.log2(heads)
  const chosenSize = gib(g)

  const curves = useMemo(() => {
    const xs = options.map((d) => Math.log2(d))
    return {
      xs,
      size: options.map((d) => cacheBytes(gqaNumbers(d, dh), values.layers, values.context, values.batch, b) / GIB),
      intensity: options.map((d) => gqaIntensity(heads, d, b)),
    }
  }, [options, dh, values.layers, values.context, values.batch, b, heads])

  const snap = (v: number) => {
    const want = 2 ** v
    set({ kvHeads: options.reduce((best, d) => (Math.abs(d - want) < Math.abs(best - want) ? d : best), 1) })
  }
  const handle = (
    <DraggableLine
      colour={t.tab2}
      axis="x"
      value={Math.log2(g)}
      onChange={snap}
      min={0}
      max={Math.max(0, top)}
      step={0.01}
      label="key-value heads"
    />
  )

  const buildSize = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([{ name: 'cache per batch', x: curves.xs, y: curves.size, colour: t.tab0, width: 2 }]),
          points([{ name: 'divisors of $h$', x: curves.xs, y: curves.size, colour: t.tab0, size: 6 }]),
          points([
            { name: 'chosen $g$', x: [Math.log2(g)], y: [chosenSize], colour: t.fg, symbol: 'diamond', size: 11 },
          ]),
        ],
        {
          figure: fig,
          title: 'KV cache',
          legend: false,
          x: gAxis(top),
          y: { label: 'cache size (GiB)', scale: 'log' },
        },
      ),
    [curves, g, chosenSize, t, top],
  )

  const buildIntensity = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name: 'H100 ridge: FLOP/s ÷ bytes/s',
              x: [-0.2, top + 0.2],
              y: [H100_RIDGE, H100_RIDGE],
              colour: t.muted,
              dash: 'dashed',
            },
            { name: 'attention over the cache', x: curves.xs, y: curves.intensity, colour: t.tab1, width: 2 },
          ]),
          points([{ name: 'divisors of $h$', x: curves.xs, y: curves.intensity, colour: t.tab1, size: 6 }]),
          points([
            {
              name: 'chosen $g$',
              x: [Math.log2(g)],
              y: [gqaIntensity(heads, g, b)],
              colour: t.fg,
              symbol: 'diamond',
              size: 11,
            },
          ]),
        ],
        {
          figure: fig,
          title: 'arithmetic intensity of decoding',
          legend: false,
          x: gAxis(top),
          y: { label: 'FLOPs per byte of cache read', scale: 'log', limits: [0.1, 1000] },
        },
      ),
    [curves, g, heads, b, t, top],
  )

  // The grouping: query heads on top, key-value heads below, a line from each query head to the head it reads.
  const shownHeads = Math.min(heads, 64)
  const buildGroups = useCallback(
    (fig: Figure) => {
      const qx = Array.from({ length: shownHeads }, (_, i) => (i + 0.5) / shownHeads)
      const kvShown = Math.max(1, Math.round((g * shownHeads) / heads))
      const kx = Array.from({ length: kvShown }, (_, j) => (j + 0.5) / kvShown)
      const wires = qx.flatMap((x, i) => {
        const to = kx[Math.min(kvShown - 1, groupOf(i, shownHeads, kvShown))] ?? 0.5
        return [{ name: 'reads', x: [x, to], y: [1, 0], colour: t.muted, width: 1 }]
      })
      return cartesian(
        [
          lines(wires),
          points([{ name: 'query heads', x: qx, y: qx.map(() => 1), colour: t.tab0, size: 7 }]),
          points([{ name: 'key-value heads', x: kx, y: kx.map(() => 0), colour: t.tab1, symbol: 'rect', size: 11 }]),
          points([
            {
              name: 'labels',
              x: [0, 0],
              y: [1, 0],
              symbol: 'none',
              labels: [`${heads} query heads`, `${g} key-value heads`],
              labelPosition: 'left',
            },
          ]),
        ],
        {
          figure: fig,
          legend: false,
          x: { limits: [-0.25, 1.02], show: false, splitLine: false },
          y: { limits: [-0.35, 1.35], show: false, splitLine: false },
        },
      )
    },
    [shownHeads, g, heads, t],
  )

  const preset = (layers: number, h: number, kv: number) =>
    set({ layers, heads: h, kvHeads: kv, headWidth: '128', precision: '2' })

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Fewer key-value heads: a smaller cache, read by more queries"
      purpose="Drag the number of key-value heads to see the KV cache shrink by h/g and the arithmetic done per byte of cache grow by the same factor."
      caption={`Left: the KV cache of ${formatNumber(values.batch)} sequence${values.batch === 1 ? '' : 's'} of ${formatNumber(values.context)} tokens, $2 L g d_h \\times$ tokens $\\times$ batch $\\times$ bytes, against the number $g$ of key-value heads, at every divisor of the $h$ query heads ($g = h$ is multi-head attention, $g = 1$ multi-query attention). Right: FLOPs of the attention over the cache per byte of cache read while decoding one token, $2h/g$ divided by the bytes per number. Every cached key is used by $h/g$ query heads, so halving $g$ halves the bytes and doubles the reuse. The dashed line is the H100's ratio of peak 16-bit arithmetic to memory bandwidth, about 295 FLOP per byte; below it, the step waits on memory. Bottom: the grouping, with each query head wired to the key-value head it reads (at most 64 heads drawn). Drag the vertical line in either chart to change $g$; it snaps to divisors of $h$.`}
      controls={
        <>
          <NumberField
            label="layers $L$"
            value={values.layers}
            onChange={(v) => set({ layers: v })}
            min={1}
            max={128}
            step={1}
            integer
          />
          <NumberField
            label="query heads $h$"
            value={values.heads}
            onChange={(v) => set({ heads: v })}
            min={1}
            max={128}
            step={1}
            integer
          />
          <NumberField
            label="key-value heads $g$"
            value={g}
            onChange={(v) => set({ kvHeads: v })}
            min={1}
            max={heads}
            step={1}
            integer
          />
          <Choice
            label="head width $d_h$"
            value={values.headWidth}
            options={HEAD_WIDTHS}
            onChange={(v) => set({ headWidth: v })}
          />
          <Select
            label="cache precision"
            value={values.precision}
            options={PRECISIONS}
            onChange={(v) => set({ precision: v })}
          />
          <NumberField
            label="tokens per sequence"
            value={values.context}
            onChange={(v) => set({ context: v })}
            min={1}
            max={1048576}
            step={1024}
            integer
            ladder={[4096, 8192, 32768, 131072]}
          />
          <NumberField
            label="batch size"
            value={values.batch}
            onChange={(v) => set({ batch: v })}
            min={1}
            max={256}
            step={1}
            integer
          />
          <div className="flex flex-wrap gap-2">
            <Button variant="outline" size="sm" onClick={() => preset(32, 32, 8)}>
              Mistral 7B
            </Button>
            <Button variant="outline" size="sm" onClick={() => preset(80, 64, 8)}>
              Llama 2 70B
            </Button>
            <Button variant="outline" size="sm" onClick={() => preset(32, 32, 32)}>
              Llama 2 7B
            </Button>
          </div>
        </>
      }
      readouts={[
        { label: 'cache, multi-head ($g = h$)', value: `${formatNumber(gib(heads))} GiB` },
        { label: `cache, $g$ = ${g}`, value: `${formatNumber(gib(g))} GiB` },
        { label: 'cache, multi-query ($g = 1$)', value: `${formatNumber(gib(1))} GiB` },
        {
          label: 'per token, all layers',
          value: `${formatNumber(cacheBytes(gqaNumbers(g, dh), values.layers, 1, 1, b) / 1024)} KiB`,
        },
        { label: 'query heads per key-value head', value: formatNumber(heads / g) },
        { label: 'FLOPs per byte of cache', value: formatNumber(gqaIntensity(heads, g, b)) },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" aspect={1.25} build={buildSize} overlay={handle} />
        <ResponsiveChart className="min-w-0" aspect={1.25} build={buildIntensity} overlay={handle} />
      </div>
      <ResponsiveChart aspect={720 / 130} build={buildGroups} />
    </FigureFrame>
  )
}
