import { useCallback, useMemo } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  Readouts,
  ResponsiveChart,
  useParams,
  useTokens,
  Choice,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { layerCost } from 'omai-engine/nn'

const SIDES = Array.from({ length: 63 }, (_, i) => i + 2)
const LAYERS = Array.from({ length: 12 }, (_, i) => i + 1)

/** Multiply-adds of one spatial-mixing layer on an n × n grid of d-dimensional tokens. */
function costs(n: number, d: number, k: number, w: number) {
  const N = n * n
  const conv = layerCost({ kind: 'conv', outChannels: d, kernel: k, padding: 'same', bias: false }, [
    d,
    n,
    n,
  ]).multiplyAdds
  // Query, key, value and output projections are 1×1 convolutions: 4d² per token.
  const projections = 4 * layerCost({ kind: 'conv', outChannels: d, kernel: 1, bias: false }, [d, n, n]).multiplyAdds
  const window = Math.min(w, n) ** 2
  return {
    conv,
    global: projections + 2 * N * N * d,
    windowed: projections + 2 * N * window * d,
  }
}

/** Cost and reach of a k × k convolution against global and windowed self-attention on a grid of tokens. */
export function MixingCost() {
  const t = useTokens()
  const { values, set } = useParams({ dim: 384, kernel: 3, window: 7, side: 14 })
  const { dim: d, kernel: k, window: w } = values
  const n = Math.min(64, Math.max(2, Math.round(values.side)))

  const curves = useMemo(() => {
    const rows = SIDES.map((s) => costs(s, d, k, w))
    return {
      conv: rows.map((r) => r.conv / 1e6),
      global: rows.map((r) => r.global / 1e6),
      windowed: rows.map((r) => r.windowed / 1e6),
    }
  }, [d, k, w])
  const here = costs(n, d, k, w)
  const reach = useMemo(
    () => ({
      conv: LAYERS.map((l) => Math.min(n, 1 + (k - 1) * l)),
      global: LAYERS.map(() => n),
    }),
    [n, k],
  )
  const crossover = Math.sqrt(((k * k - 4) * d) / 2)

  const buildCost = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: `${k}×${k} convolution`, x: SIDES, y: curves.conv, colour: t.tab0 },
            { name: 'global attention', x: SIDES, y: curves.global, colour: t.tab1 },
            { name: `${w}×${w} window attention`, x: SIDES, y: curves.windowed, colour: t.tab2, dash: 'dashed' },
          ]),
        ],
        {
          figure: fig,
          title: 'cost of one layer',
          x: { label: 'grid side $n$ (tokens per side)', limits: [2, 64] },
          y: { label: 'multiply-adds per layer (millions)', scale: 'log' },
        },
      ),
    [curves, k, w, t],
  )
  const buildReach = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: `${k}×${k} convolution`, x: LAYERS, y: reach.conv, colour: t.tab0, markers: true },
            { name: 'global attention', x: LAYERS, y: reach.global, colour: t.tab1 },
          ]),
        ],
        {
          figure: fig,
          title: 'reach after each layer',
          x: { label: 'layer', limits: [1, 12], ticks: { interval: 1 } },
          y: { label: 'receptive field (tokens per side)', limits: [0, 1.05 * n] },
        },
      ),
    [reach, k, n, t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Convolution and attention as spatial mixing"
      caption={`Left: multiply-adds of one mixing layer on an $n \\times n$ grid of $d$-channel tokens, for one image, on a log scale: a $k \\times k$ convolution ($k^2 d^2 n^2$), global self-attention ($4 d^2 n^2$ for the query, key, value and output projections plus $2 n^4 d$ for the scores and the weighted sum) and attention restricted to $w \\times w$ windows. Drag the vertical line to set $n$. Global attention is cheaper than a ${k} × ${k} convolution below $n \\approx ${formatNumber(crossover)}$, where its $n^4$ term takes over; windowed attention stays linear in $n^2$. Right: how many tokens per side can influence one output after each layer at this $n$. A ${k} × ${k} stack grows by ${k - 1} per layer; global attention covers the grid from the first layer.`}
      controls={
        <>
          <NumberField
            label="channels $d$"
            value={d}
            onChange={(v) => set({ dim: v })}
            min={32}
            max={2048}
            step={32}
            integer
            ladder={[96, 384, 768, 1024]}
          />
          <Choice label="convolution kernel $k$" value={k} options={[3, 5, 7]} onChange={(v) => set({ kernel: v })} />
          <Choice label="attention window $w$" value={w} options={[7, 12, 14]} onChange={(v) => set({ window: v })} />
        </>
      }
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart
          className="min-w-0"
          aspect={350 / 300}
          narrowAspect={350 / 300}
          build={buildCost}
          overlay={
            <DraggableLine
              colour={t.tab3}
              axis="x"
              value={n}
              onChange={(v) => set({ side: Math.min(64, Math.max(2, Math.round(v))) })}
              min={2}
              max={64}
              step={1}
              label={`$n = ${n}$`}
            />
          }
        />
        <ResponsiveChart className="min-w-0" aspect={350 / 300} narrowAspect={350 / 300} build={buildReach} />
      </div>
      <div className="mt-3 grid gap-4 md:grid-cols-2">
        <div>
          <div className="mb-1 text-xs font-medium text-muted-foreground">{`at n = ${n} (N = ${n * n} tokens)`}</div>
          <Readouts
            items={[
              { label: `${k}×${k} convolution`, value: `${formatNumber(here.conv / 1e6)} M` },
              { label: 'global attention', value: `${formatNumber(here.global / 1e6)} M` },
              { label: `${w}×${w} windows`, value: `${formatNumber(here.windowed / 1e6)} M` },
            ]}
          />
        </div>
        <div>
          <div className="mb-1 text-xs font-medium text-muted-foreground">parameters</div>
          <Readouts
            items={[
              { label: `${k}×${k} convolution, $k^2 d^2$`, value: formatNumber(k * k * d * d) },
              { label: 'attention projections, $4 d^2$', value: formatNumber(4 * d * d) },
            ]}
          />
        </div>
      </div>
    </FigureFrame>
  )
}
