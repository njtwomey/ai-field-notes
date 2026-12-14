import { useCallback, useMemo } from 'react'
import { bars, cartesian } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens, Choice } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { invertedResidual, resnetBlock } from '../_shared/architectures.ts'
import { layerCost, type LayerSpec } from '../_shared/network-cost.ts'

const bn: LayerSpec = { kind: 'norm' }
const act: LayerSpec = { kind: 'activation' }

/** The blocks compared, each mapping C channels to C channels at stride 1. */
function blocks(C: number, t: number, g: number): { label: string; short: string; spec: LayerSpec }[] {
  const narrow = Math.max(g, Math.round(C / 4 / g) * g)
  return [
    {
      label: '3×3 convolution',
      short: '3×3',
      spec: { kind: 'sequence', layers: [{ kind: 'conv', out: C, kernel: 3, padding: 1, bias: false }, bn, act] },
    },
    {
      label: 'ResNet bottleneck (C/4 inside)',
      short: 'bottleneck',
      spec: resnetBlock(C, Math.max(1, Math.round(C / 4)), 1, true),
    },
    {
      label: 'depthwise separable (MobileNet)',
      short: 'separable',
      spec: {
        kind: 'sequence',
        layers: [
          { kind: 'depthwise', kernel: 3, padding: 1, bias: false },
          bn,
          act,
          { kind: 'conv', out: C, kernel: 1, bias: false },
          bn,
          act,
        ],
      },
    },
    {
      label: `inverted residual, t = ${t} (MobileNetV2)`,
      short: 'inverted residual',
      spec: invertedResidual(C, C, { expand: t }),
    },
    {
      label: `ShuffleNet unit, g = ${g}`,
      short: 'ShuffleNet',
      spec: {
        kind: 'add',
        branches: [
          [
            { kind: 'conv', out: narrow, kernel: 1, groups: g, bias: false },
            bn,
            act,
            { kind: 'depthwise', kernel: 3, padding: 1, bias: false },
            bn,
            { kind: 'conv', out: C, kernel: 1, groups: g, bias: false },
            bn,
          ],
          [],
        ],
      },
    },
  ]
}

/** Weights and multiply-adds of five blocks that map C channels to C channels on one feature map. */
export function BlockCost() {
  const t = useTokens()
  const { values, set } = useParams({
    channels: 256,
    size: 14,
    expand: 6,
    groups: 8,
    metric: 'multiplies' as 'multiplies' | 'params',
  })
  const { channels: C, size, expand, groups, metric } = values
  const rows = useMemo(
    () =>
      blocks(C, expand, groups).map(({ label, short, spec }) => ({
        label,
        short,
        ...layerCost(spec, [C, size, size]),
      })),
    [C, size, expand, groups],
  )
  const byParams = metric === 'params'
  const full = rows[0]

  const build = useCallback(
    (fig: Figure) => {
      const scale = byParams ? 1e3 : 1e6
      return cartesian(
        [
          bars(
            rows.map((r) => r.label),
            [
              {
                name: byParams ? 'parameters' : 'multiply-adds',
                values: rows.map((r) => (byParams ? r.params : r.multiplies) / scale),
                colour: t.tab0,
              },
            ],
            { horizontal: true },
          ),
        ],
        {
          figure: fig,
          x: { label: byParams ? 'parameters (thousands)' : 'multiply-adds (millions)' },
          y: { label: 'block', inverse: true },
          legend: false,
        },
      )
    },
    [rows, byParams, t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="What a block costs at the same width"
      caption="Five blocks that each map a $C$-channel feature map to $C$ channels at stride 1, counted with batch-norm parameters and without biases. The plain 3×3 convolution costs $9C^2$ per pixel. The depthwise separable block costs $9C + C^2$, the inverted residual $2tC^2 + 9tC$, the ResNet bottleneck about $C^2/2 + 9C^2/16$ and the ShuffleNet unit about $C^2/(2g) + 9C/4$. At $C = 256$ the separable block costs 8.7 times less than the plain convolution. Lower $C$ to 32: the depthwise term $9C$ and the 1×1 term $C^2$ become comparable, and the expanded inverted residual becomes more expensive than the plain 3×3 layer it replaces."
      controls={
        <>
          <NumberField
            label="channels $C$"
            value={C}
            onChange={(v) => set({ channels: v })}
            min={16}
            max={1024}
            step={8}
            integer
            ladder={[32, 64, 256, 512]}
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
          <NumberField
            label="expansion $t$ of the inverted residual"
            value={expand}
            onChange={(v) => set({ expand: v })}
            min={1}
            max={8}
            integer
          />
          <Choice
            label="ShuffleNet groups $g$"
            value={groups}
            options={[2, 4, 8]}
            onChange={(v) => set({ groups: v })}
          />
          <Choice
            label="show"
            value={metric}
            options={[
              { value: 'multiplies' as const, label: 'multiply-adds' },
              { value: 'params' as const, label: 'parameters' },
            ]}
            onChange={(v) => set({ metric: v })}
          />
        </>
      }
      readouts={rows.slice(1).map((r) => ({
        label: `3×3 ÷ ${r.short}, multiply-adds`,
        value: `${formatNumber((full?.multiplies ?? 0) / r.multiplies)}×`,
      }))}
    >
      <ResponsiveChart aspect={720 / 280} narrowAspect={350 / 280} build={build} />
    </FigureFrame>
  )
}
