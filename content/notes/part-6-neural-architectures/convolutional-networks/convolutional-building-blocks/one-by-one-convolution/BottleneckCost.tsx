import { useCallback, useMemo } from 'react'
import { cartesian, points, polygons } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { layerCost, networkCost } from 'omai-engine/nn'

const ROWS = [
  '3 × 3, C → C′ (plain)',
  'bottleneck total',
  '1 × 1 reduce, C → B',
  '3 × 3, B → B',
  '1 × 1 expand, B → C′',
]

const millions = (v: number) => `${formatNumber(v / 1e6)} M`

/** A horizontal bar from 0 to v at row k (rows counted from the top). */
const bar = (v: number, k: number): [number, number][] => [
  [0, k - 0.3],
  [v, k - 0.3],
  [v, k + 0.3],
  [0, k + 0.3],
]

/**
 * Parameters and multiply-accumulates of one 3 × 3 layer against a 1 × 1, 3 × 3, 1 × 1 bottleneck with the same input
 * and output channels, counted layer by layer.
 */
export function BottleneckCost() {
  const t = useTokens()
  const { values, set } = useParams({ cin: 256, width: 64, cout: 256, size: 56 })
  const { cin, width, cout, size } = values

  const r = useMemo(() => {
    const input = [cin, size, size]
    const plain = layerCost({ kind: 'conv', outChannels: cout, kernel: 3, padding: 1, bias: false }, input)
    const neck = networkCost(
      [
        { kind: 'conv', outChannels: width, kernel: 1, bias: false },
        { kind: 'conv', outChannels: width, kernel: 3, padding: 1, bias: false },
        { kind: 'conv', outChannels: cout, kernel: 1, bias: false },
      ],
      input,
    )
    const macs = [plain.multiplyAdds, neck.multiplyAdds, ...neck.layers.map((l) => l.multiplyAdds)]
    const params = [plain.params, neck.params, ...neck.layers.map((l) => l.params)]
    return { plain, neck, macs, params }
  }, [cin, width, cout, size])

  const build = useCallback(
    (fig: Figure) => {
      const scaled = r.macs.map((v) => v / 1e6)
      const top = Math.max(...scaled)
      return cartesian(
        [
          polygons([{ name: 'plain', colour: t.tab0, opacity: 1, edges: false, points: bar(scaled[0] ?? 0, 0) }]),
          polygons(
            scaled.slice(1).map((v, i) => ({
              name: 'bottleneck',
              colour: t.tab1,
              opacity: 1,
              edges: false,
              points: bar(v, i + 1),
            })),
          ),
          points([
            {
              x: scaled,
              y: scaled.map((_, k) => k),
              symbol: 'none',
              labels: r.params.map((p) => `${p.toLocaleString('en-GB')} weights`),
            },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'multiply-accumulates per image (millions)', limits: [0, 1.5 * top] },
          y: {
            limits: [-0.5, ROWS.length - 0.5],
            inverse: true,
            ticks: { interval: 1 },
            format: (v) => (Number.isInteger(v) ? (ROWS[v] ?? '') : ''),
          },
        },
      )
    },
    [r, t],
  )
  const ratio = r.plain.params / r.neck.params
  const channels = (key: 'cin' | 'width' | 'cout', label: string, ladder: number[]) => (
    <NumberField
      label={label}
      value={values[key]}
      onChange={(v) => set({ [key]: v })}
      min={1}
      max={4096}
      integer
      ladder={ladder}
    />
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="The bottleneck: 1 × 1, 3 × 3, 1 × 1"
      caption="One plain 3 × 3 layer from $C$ to $C'$ channels against a bottleneck that reduces to $B$ channels with a 1 × 1 convolution, applies the 3 × 3 there, and expands to $C'$ with a second 1 × 1. Bars are multiply-accumulates for one image at the chosen feature-map size, with parameter counts written beside them (no biases). Type a channel count or pick a suggestion. At ResNet-50's first stage ($C = C' = 256$, $B = 64$, 56 × 56) the bottleneck needs 8.5 times fewer weights and multiply-accumulates. Raise $B$ towards $C$ and the saving disappears."
      controls={
        <>
          {channels('cin', 'input channels $C$', [64, 128, 256, 512, 1024, 2048])}
          {channels('width', 'bottleneck width $B$', [16, 32, 64, 128, 256, 512])}
          {channels('cout', "output channels $C'$", [64, 128, 256, 512, 1024, 2048])}
          <NumberField
            label="feature map side $H = W$"
            value={size}
            onChange={(v) => set({ size: v })}
            min={1}
            max={512}
            integer
            ladder={[7, 14, 28, 56, 112]}
          />
        </>
      }
      readouts={[
        { label: 'plain 3 × 3 weights', value: r.plain.params.toLocaleString('en-GB') },
        { label: 'bottleneck weights', value: r.neck.params.toLocaleString('en-GB') },
        { label: 'saving', value: `${formatNumber(ratio)} ×` },
        { label: 'plain 3 × 3 multiply-accumulates', value: millions(r.plain.multiplyAdds) },
      ]}
    >
      <ResponsiveChart aspect={720 / 280} narrowAspect={350 / 280} build={build} />
    </FigureFrame>
  )
}
