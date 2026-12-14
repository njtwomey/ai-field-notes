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
  Select,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { Button } from '@/components/ui/button'
import { cacheBytes, gqaIntensity, gqaNumbers, H100_RIDGE, mlaIntensity, mlaNumbers } from '../_shared/cache-arithmetic'

type Precision = '4' | '2' | '1'
const PRECISIONS: { value: Precision; label: string }[] = [
  { value: '4', label: 'fp32' },
  { value: '2', label: 'fp16 / bf16' },
  { value: '1', label: 'fp8' },
]
// The x axis is log2 of the latent width, from 32 to 16384.
const LOG_DC = Array.from({ length: 91 }, (_, i) => 5 + i * 0.1)
const GB = 1e9
const flat = (v: number) => LOG_DC.map(() => v)
const X_AXIS = {
  label: 'latent width $d_c$ (log scale)',
  limits: [5, 14] as [number, number],
  ticks: { interval: 1 },
  format: (v: number) => formatNumber(2 ** v),
}

/** KV-cache numbers per token and layer, and decode arithmetic intensity, against MLA's latent width. */
export function LatentWidthSweep() {
  const t = useTokens()
  const { values, set } = useParams({
    heads: 128,
    headWidth: 128,
    ropeWidth: 64,
    latent: 512,
    kvHeads: 8,
    layers: 60,
    context: 131072,
    precision: '2' as Precision,
  })
  const h = Math.max(1, Math.round(values.heads))
  const dh = Math.max(1, Math.round(values.headWidth))
  const dr = Math.max(0, Math.round(values.ropeWidth))
  const dc = Math.max(1, Math.round(values.latent))
  const g = Math.max(1, Math.min(h, Math.round(values.kvHeads)))
  const b = Number(values.precision)
  const mha = gqaNumbers(h, dh)
  const gqa = gqaNumbers(g, dh)
  const mqa = gqaNumbers(1, dh)
  const mla = mlaNumbers(dc, dr)

  const curves = useMemo(
    () => ({
      mla: LOG_DC.map((l) => mlaNumbers(2 ** l, dr)),
      mlaIntensity: LOG_DC.map((l) => mlaIntensity(h, 2 ** l, dr, b)),
    }),
    [dr, h, b],
  )
  const handle = (
    <DraggableLine
      colour={t.tab3}
      axis="x"
      value={Math.log2(dc)}
      onChange={(v) => set({ latent: Math.max(32, Math.round(2 ** v / 16) * 16) })}
      min={5}
      max={14}
      step={0.01}
      label="latent width"
    />
  )

  const buildSize = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: `multi-head (${h} heads)`, x: LOG_DC, y: flat(mha), colour: t.tab0, dash: 'dashed' },
            { name: `grouped-query ($g$ = ${g})`, x: LOG_DC, y: flat(gqa), colour: t.tab2, dash: 'dashed' },
            { name: 'multi-query ($g = 1$)', x: LOG_DC, y: flat(mqa), colour: t.muted, dash: 'dotted' },
            { name: 'latent: $d_c + d_R$', x: LOG_DC, y: curves.mla, colour: t.tab1, width: 2.5 },
          ]),
          points([{ name: 'chosen $d_c$', x: [Math.log2(dc)], y: [mla], colour: t.fg, symbol: 'diamond', size: 11 }]),
        ],
        {
          figure: fig,
          title: 'numbers cached per token and layer',
          legend: true,
          x: X_AXIS,
          y: { label: 'numbers', scale: 'log', limits: [10, 1e6] },
        },
      ),
    [curves, h, g, mha, gqa, mqa, mla, dc, t],
  )

  const buildIntensity = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'H100 ridge', x: LOG_DC, y: flat(H100_RIDGE), colour: t.muted, dash: 'dashed' },
            { name: 'multi-head', x: LOG_DC, y: flat(gqaIntensity(h, h, b)), colour: t.tab0, dash: 'dashed' },
            {
              name: `grouped-query ($g$ = ${g})`,
              x: LOG_DC,
              y: flat(gqaIntensity(h, g, b)),
              colour: t.tab2,
              dash: 'dashed',
            },
            { name: 'latent, absorbed', x: LOG_DC, y: curves.mlaIntensity, colour: t.tab1, width: 2.5 },
          ]),
          points([
            {
              name: 'chosen $d_c$',
              x: [Math.log2(dc)],
              y: [mlaIntensity(h, dc, dr, b)],
              colour: t.fg,
              symbol: 'diamond',
              size: 11,
            },
          ]),
        ],
        {
          figure: fig,
          title: 'FLOPs per byte of cache read while decoding',
          legend: false,
          x: X_AXIS,
          y: { label: 'FLOP per byte', scale: 'log', limits: [0.1, 1000] },
        },
      ),
    [curves, h, g, b, dc, dr, t],
  )

  const total = (perTokenLayer: number) => cacheBytes(perTokenLayer, values.layers, values.context, 1, b) / GB
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Multi-head latent attention: cache against latent width"
      purpose="Drag the latent width $d_c$ to compare the cache of multi-head latent attention with multi-head, grouped-query and multi-query attention, and to see how much arithmetic each does per byte it reads."
      caption={`Left: numbers cached per token and layer. Multi-head attention caches $2 h d_h$, grouped-query attention $2 g d_h$, multi-query attention $2 d_h$ (dashed and dotted, independent of $d_c$). Multi-head latent attention caches the latent vector and the shared rotary key, $d_c + d_R$, whatever the number of heads. Right: FLOPs of attention over the cache per byte read, while decoding one token. With the up-projections absorbed, every one of the $h$ heads scores the cached latent (width $d_c + d_R$) and adds it to its output (width $d_c$), so the intensity is about $4h$ / bytes per number, nearly independent of $d_c$, against $2h / g$ / bytes for grouped-query attention. The dashed grey line is the H100's ratio of peak 16-bit arithmetic to memory bandwidth, about 295 FLOP per byte. Drag the vertical line in either chart to change $d_c$; DeepSeek-V2 and V3 use $d_c = 512$ and $d_R = 64$.`}
      controls={
        <>
          <NumberField
            label="heads $h$"
            value={values.heads}
            onChange={(v) => set({ heads: v })}
            min={1}
            max={256}
            step={1}
            integer
          />
          <NumberField
            label="head width $d_h$"
            value={values.headWidth}
            onChange={(v) => set({ headWidth: v })}
            min={16}
            max={512}
            step={16}
            integer
          />
          <NumberField
            label="latent width $d_c$"
            value={values.latent}
            onChange={(v) => set({ latent: v })}
            min={32}
            max={16384}
            step={16}
            integer
            ladder={[256, 512, 1024, 2048]}
          />
          <NumberField
            label="rotary key width $d_R$"
            value={values.ropeWidth}
            onChange={(v) => set({ ropeWidth: v })}
            min={0}
            max={256}
            step={16}
            integer
          />
          <NumberField
            label="grouped-query $g$ (for comparison)"
            value={values.kvHeads}
            onChange={(v) => set({ kvHeads: v })}
            min={1}
            max={h}
            step={1}
            integer
          />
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
            label="tokens"
            value={values.context}
            onChange={(v) => set({ context: v })}
            min={1}
            max={1048576}
            step={1024}
            integer
            ladder={[4096, 32768, 131072]}
          />
          <Select
            label="cache precision"
            value={values.precision}
            options={PRECISIONS}
            onChange={(v) => set({ precision: v })}
          />
          <Button
            variant="outline"
            size="sm"
            onClick={() =>
              set({
                heads: 128,
                headWidth: 128,
                ropeWidth: 64,
                latent: 512,
                layers: 60,
                context: 131072,
                precision: '2',
              })
            }
          >
            DeepSeek-V2
          </Button>
        </>
      }
      readouts={[
        { label: 'latent, per token and layer', value: `${formatNumber(mla)} numbers` },
        { label: 'share of the multi-head cache', value: `${formatNumber((100 * mla) / mha, { digits: 3 })}%` },
        { label: 'grouped-query groups with the same cache', value: formatNumber(mla / (2 * dh), { digits: 3 }) },
        { label: 'latent cache, whole model', value: `${formatNumber(total(mla), { digits: 3 })} GB` },
        { label: 'multi-head cache, whole model', value: `${formatNumber(total(mha), { digits: 3 })} GB` },
        { label: 'latent FLOPs per byte', value: formatNumber(mlaIntensity(h, dc, dr, b), { digits: 3 }) },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" aspect={1.2} build={buildSize} overlay={handle} />
        <ResponsiveChart className="min-w-0" aspect={1.2} build={buildIntensity} overlay={handle} />
      </div>
    </FigureFrame>
  )
}
