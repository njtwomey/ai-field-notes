import { useCallback, useMemo } from 'react'
import { cartesian, histogram } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, Toggle, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { Diagram } from '@/components/diagram/Diagram'
import type { DiagramSpec } from '@/components/diagram/types'
import { denseLayer } from '../_shared/architectures.ts'
import { networkCost, type LayerSpec } from '../_shared/network-cost.ts'

/** A dense layer without the 1×1 bottleneck: BN, ReLU, 3×3 convolution to k channels, concatenated to its input. */
const plainLayer = (k: number): LayerSpec => ({
  kind: 'concat',
  branches: [
    [],
    [{ kind: 'norm' }, { kind: 'activation' }, { kind: 'conv', out: k, kernel: 3, padding: 1, bias: false }],
  ],
})

function blockDiagram(layers: number, k0: number, k: number): DiagramSpec {
  const gap = 1.9
  // Each node carries a channel count, drawn as a small text node below it.
  const blocks: { node: DiagramSpec['nodes'][number]; note: string }[] = [
    { node: { id: 'n0', x: 0, y: 2, w: 1.2, h: 0.8, label: '$\\xvec_0$', tone: 'neutral' }, note: `${k0}` },
    ...Array.from({ length: layers }, (_, i) => ({
      node: { id: `n${i + 1}`, x: (i + 1) * gap, y: 2, w: 1.1, h: 0.8, label: `$H_{${i + 1}}$`, tone: 0 },
      note: `${k0 + i * k} in`,
    })),
    {
      node: {
        id: 'out',
        x: (layers + 1) * gap + 0.2,
        y: 2,
        w: 1.3,
        h: 0.8,
        shape: 'pill' as const,
        label: 'concat',
        tone: 'neutral',
      },
      note: `${k0 + layers * k}`,
    },
  ]
  const nodes: DiagramSpec['nodes'] = [
    ...blocks.map((b) => b.node),
    ...blocks.map(({ node, note }) => ({
      id: `${node.id}-note`,
      x: node.x,
      y: node.y + 0.85,
      shape: 'text' as const,
      label: note,
      small: true,
    })),
  ]
  const ids = blocks.map((b) => b.node.id)
  const edges: DiagramSpec['edges'] = []
  for (let a = 0; a < ids.length; a++)
    for (let b = a + 1; b < ids.length; b++)
      edges.push(
        b === a + 1
          ? { from: ids[a] ?? '', to: ids[b] ?? '' }
          : { from: `${ids[a]}:n`, to: `${ids[b]}:n`, route: 'curve', bend: 0.32 * (b - a), arrow: 'end' },
      )
  return { nodes, edges, unit: 34 }
}

/** A dense block: every layer reads the concatenation of the block input and all earlier layers' outputs. */
export function DenseBlockGrowth() {
  const t = useTokens()
  const { values, set } = useParams({ layers: 4, growth: 32, k0: 64, size: 56, bottleneck: true as boolean })
  const { layers, growth: k, k0, size, bottleneck } = values

  const cost = useMemo(() => {
    const specs = Array.from({ length: layers }, () => (bottleneck ? denseLayer(k) : plainLayer(k)))
    return networkCost(specs, [k0, size, size])
  }, [layers, k, k0, size, bottleneck])
  const spec = useMemo(() => blockDiagram(layers, k0, k), [layers, k0, k])

  const build = useCallback(
    (fig: Figure) => {
      const at = Array.from({ length: layers }, (_, i) => i + 1)
      return cartesian(
        [
          histogram(at, {
            bins: at.flatMap((l) => [l - 0.3, l + 0.3]),
            weights: cost.layers.map((l) => l.multiplies / 1e6),
            colour: t.tab0,
            opacity: 1,
            name: 'multiply-adds',
          }),
        ],
        {
          figure: fig,
          x: { label: 'layer $\\ell$', limits: [0.4, layers + 0.6], ticks: { interval: 1 } },
          y: { label: 'multiply-adds of layer $\\ell$ (millions)' },
          legend: false,
        },
      )
    },
    [cost, layers, t],
  )
  const outChannels = cost.outputShape[0] ?? 0
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Channels and cost inside a dense block"
      caption="Top: a dense block. Each layer $H_\ell$ reads the concatenation of the block input $\mathbf{x}_0$ and the outputs of all earlier layers (every arc), so layer $\ell$ receives $k_0 + (\ell - 1)k$ channels (written under it) and adds $k$ more; the block outputs $k_0 + Lk$. Bottom: the multiply-adds of each layer for one image, which grow linearly along the block because each layer reads more channels. Switch the bottleneck off to see where it pays: with $k_0 = 64$ and $k = 32$ a bare 3×3 layer is cheaper in the first layers, and the 1×1 bottleneck wins once a layer reads more than about 230 channels."
      controls={
        <>
          <NumberField
            label="layers in the block $L$"
            value={layers}
            onChange={(v) => set({ layers: v })}
            min={1}
            max={8}
            integer
          />
          <NumberField
            label="growth rate $k$"
            value={k}
            onChange={(v) => set({ growth: v })}
            min={4}
            max={64}
            step={4}
          />
          <NumberField
            label="block input channels $k_0$"
            value={k0}
            onChange={(v) => set({ k0: v })}
            min={16}
            max={256}
            step={16}
          />
          <NumberField
            label="feature map side"
            value={size}
            onChange={(v) => set({ size: v })}
            min={7}
            max={112}
            integer
            ladder={[7, 14, 28, 56]}
          />
          <Toggle
            label="1×1 bottleneck to $4k$ channels (DenseNet-B)"
            value={bottleneck}
            onChange={(v) => set({ bottleneck: v })}
          />
        </>
      }
      readouts={[
        { label: 'block output channels', value: outChannels },
        { label: 'after a transition ($\\theta = 0.5$)', value: Math.floor(outChannels / 2) },
        { label: 'connections into the layers, $L(L + 1)/2$', value: (layers * (layers + 1)) / 2 },
        { label: 'parameters', value: formatNumber(cost.params) },
        { label: 'multiply-adds', value: `${formatNumber(cost.multiplies / 1e6)} M` },
      ]}
    >
      <Diagram spec={spec} ariaLabel={`Dense block with ${layers} layers; every layer connects to every later layer`} />
      <ResponsiveChart aspect={720 / 220} narrowAspect={350 / 220} build={build} />
    </FigureFrame>
  )
}
