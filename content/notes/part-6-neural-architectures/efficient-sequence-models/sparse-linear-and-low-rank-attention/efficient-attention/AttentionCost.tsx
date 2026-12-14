import { useCallback, useMemo } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { DraggableLine, FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber, type Tokens } from 'omai-render/theme'
import { type AttentionMethod, attentionCost, layerLinearCost } from '../../_shared/attention-costs'

const METHODS: { method: AttentionMethod; name: string; slot: number }[] = [
  { method: 'full', name: 'full attention', slot: 0 },
  { method: 'flash', name: 'FlashAttention', slot: 1 },
  { method: 'window', name: 'sliding window', slot: 2 },
  { method: 'block', name: 'block selection', slot: 3 },
  { method: 'linear', name: 'linear attention', slot: 4 },
  { method: 'linformer', name: 'Linformer', slot: 5 },
]

const LENGTHS = Array.from({ length: 49 }, (_, i) => Math.round(2 ** (9 + i / 4)))
const N_RANGE: [number, number] = [LENGTHS[0], LENGTHS[LENGTHS.length - 1]]
const slotColour = (t: Tokens, k: number) => [t.tab0, t.tab1, t.tab2, t.tab3, t.tab4, t.tab5][k] ?? t.fg

/** Bytes as KiB, MiB or GiB. */
function bytes(b: number): string {
  const units = ['B', 'KiB', 'MiB', 'GiB', 'TiB']
  let u = 0
  while (b >= 1024 && u < units.length - 1) {
    b /= 1024
    u++
  }
  return `${formatNumber(Math.round(b * 10) / 10)} ${units[u]}`
}

/** Multiply–adds of one layer, and score memory of one head, against sequence length for each kind of attention. */
export function AttentionCost() {
  const t = useTokens()
  const { values, set } = useParams({ n: 8192, dModel: 2048, d: 128, w: 4096, topK: 16, rank: 256 })
  const { n, dModel, d, w, topK, rank } = values
  const heads = Math.max(1, Math.round(dModel / d))
  const options = useMemo(
    () => ({ headWidth: d, window: w, blockSize: 64, topK, rank, features: d }),
    [d, w, topK, rank],
  )

  const curves = useMemo(
    () =>
      METHODS.map((m) => ({
        ...m,
        flops: LENGTHS.map((L) => heads * attentionCost(m.method, L, options).multiplyAdds),
        memory: LENGTHS.map((L) => 2 * attentionCost(m.method, L, options).scoreMemory),
      })),
    [heads, options],
  )
  const linear = useMemo(() => LENGTHS.map((L) => layerLinearCost(L, dModel)), [dModel])

  const at = (m: AttentionMethod) => attentionCost(m, n, options)
  const fullFlops = heads * at('full').multiplyAdds
  const share = fullFlops / (fullFlops + layerLinearCost(n, dModel))

  const buildFlops = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'projections + feed-forward', x: LENGTHS, y: linear, colour: t.fg, dash: 'dashed' },
            ...curves
              .filter((c) => c.method !== 'flash')
              .map((c) => ({ name: c.name, x: LENGTHS, y: c.flops, colour: slotColour(t, c.slot) })),
          ]),
        ],
        {
          figure: fig,
          title: 'arithmetic',
          x: { label: 'sequence length $n$', scale: 'log', limits: N_RANGE },
          y: { label: 'multiply-adds per layer', scale: 'log' },
        },
      ),
    [curves, linear, t],
  )
  const buildMemory = useCallback(
    (fig: Figure) =>
      cartesian(
        [lines(curves.map((c) => ({ name: c.name, x: LENGTHS, y: c.memory, colour: slotColour(t, c.slot) })))],
        {
          figure: fig,
          title: 'score memory',
          x: { label: 'sequence length $n$', scale: 'log', limits: N_RANGE },
          y: { label: 'score memory per head (bytes, 16-bit)', scale: 'log' },
        },
      ),
    [curves, t],
  )
  const handle = (
    <DraggableLine
      colour={t.tab6}
      axis="x"
      value={n}
      min={512}
      max={1048576}
      label="n"
      onChange={(x) => set({ n: Math.round(Math.min(1048576, Math.max(512, x))) })}
    />
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="What attention costs as the sequence grows"
      controls={
        <>
          <NumberField
            label="sequence length $n$"
            value={n}
            onChange={(v) => set({ n: v })}
            min={512}
            max={1048576}
            integer
            ladder={[2048, 8192, 32768, 131072]}
          />
          <NumberField
            label="layer width $d_{\text{model}}$"
            value={dModel}
            onChange={(v) => set({ dModel: v })}
            min={256}
            max={16384}
            integer
            ladder={[1024, 2048, 4096, 8192]}
          />
          <NumberField
            label="head width $d$"
            value={d}
            onChange={(v) => set({ d: v })}
            min={16}
            max={256}
            integer
            ladder={[64, 128]}
          />
          <NumberField
            label="window $w$"
            value={w}
            onChange={(v) => set({ w: v })}
            min={64}
            max={65536}
            integer
            ladder={[512, 1024, 4096]}
          />
          <NumberField
            label="blocks of 64 kept $k$"
            value={topK}
            onChange={(v) => set({ topK: v })}
            min={1}
            max={64}
            integer
            ladder={[4, 8, 16]}
          />
          <NumberField
            label="Linformer rank $k$"
            value={rank}
            onChange={(v) => set({ rank: v })}
            min={16}
            max={4096}
            integer
            ladder={[128, 256, 512]}
          />
        </>
      }
      caption="Left: multiply-adds of one transformer layer's attention (all heads, one sequence, forward pass) against the sequence length $n$, on log-log axes, with the projections and feed-forward network of the same layer as the dashed line. Full attention's arithmetic, which FlashAttention shares, grows as $n^2$ and overtakes the rest of the layer at $n = 6 d_{\text{model}}$. Windows, block selection, linear attention and Linformer grow as $n$. Right: the attention scores or running statistics one head holds at once. Full attention stores the $n \times n$ matrix; FlashAttention keeps two numbers per query; linear attention keeps a $d \times d$ state whatever $n$ is. Drag the purple vertical line to set $n$; set the layer and head widths, the window, the number of 64-token blocks kept per query and Linformer's rank."
      readouts={[
        { label: 'attention share of the layer (full)', value: `${formatNumber(Math.round(1000 * share) / 10)}%` },
        { label: 'crossover $n = 6 d_{\\text{model}}$', value: formatNumber(6 * dModel) },
        { label: 'full score matrix per head', value: bytes(2 * at('full').scoreMemory) },
        {
          label: 'full ÷ window, block, linear',
          value: (['window', 'block', 'linear'] as const)
            .map((m) => `${formatNumber(Math.round(at('full').multiplyAdds / at(m).multiplyAdds))}×`)
            .join(', '),
        },
        { label: 'heads', value: String(heads) },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart
          className="min-w-0"
          aspect={360 / 280}
          narrowAspect={720 / 280}
          build={buildFlops}
          overlay={handle}
        />
        <ResponsiveChart
          className="min-w-0"
          aspect={360 / 280}
          narrowAspect={720 / 280}
          build={buildMemory}
          overlay={handle}
        />
      </div>
    </FigureFrame>
  )
}
