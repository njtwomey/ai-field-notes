import { useCallback, useMemo } from 'react'
import { bars, cartesian, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { Choice, FigureFrame, ResponsiveChart, Select, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { modelZoo } from '../_shared/architectures.ts'
import { networkCost } from '../_shared/network-cost.ts'

const ZOO = modelZoo().map((model) => ({ model, cost: networkCost(model.stages, model.input) }))

const millions = (v: number) => `${formatNumber(v / 1e6)} M`
const billions = (v: number) => `${formatNumber(v / 1e9)} G`
const side = (n: number) => (Number.isFinite(n) ? `${n} px` : 'whole image')

/**
 * Eleven image classifiers from LeNet-5 to ConvNeXt-T, each counted layer by layer from its specification: parameters
 * against multiply-adds per image, and the share of either in each stage of the chosen network.
 */
export function ArchitectureExplorer() {
  const t = useTokens()
  const { values, set } = useParams({ model: 'vgg-16' as string, metric: 'params' as 'params' | 'multiplies' })
  const chosen = ZOO.find((z) => z.model.id === values.model) ?? ZOO[0]
  const byParams = values.metric === 'params'

  const scatter = useMemo(
    () => ({
      x: ZOO.map((z) => z.cost.multiplies / 1e9),
      y: ZOO.map((z) => z.cost.params / 1e6),
      labels: ZOO.map((z) => z.model.name),
    }),
    [],
  )
  const rows = useMemo(() => chosen?.cost.layers ?? [], [chosen])
  const features = rows.length > 1 ? rows[rows.length - 2] : rows[0]

  const buildScatter = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          points([{ name: 'networks', ...scatter, colour: t.muted }]),
          points([
            {
              name: chosen?.model.name ?? '',
              x: [(chosen?.cost.multiplies ?? 1) / 1e9],
              y: [(chosen?.cost.params ?? 1) / 1e6],
              labels: [chosen?.model.name ?? ''],
              colour: t.fg,
              size: 10,
            },
          ]),
        ],
        {
          figure: fig,
          title: 'parameters against multiply-adds',
          x: { label: 'multiply-adds per image (billions)', scale: 'log' },
          y: { label: 'parameters (millions)', scale: 'log' },
          legend: false,
        },
      ),
    [scatter, chosen, t],
  )
  const buildStages = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          bars(
            rows.map((r) => r.label),
            [
              {
                name: byParams ? 'parameters' : 'multiply-adds',
                values: rows.map((r) => (byParams ? r.params / 1e6 : r.multiplies / 1e9)),
                colour: t.tab0,
              },
            ],
            { horizontal: true },
          ),
        ],
        {
          figure: fig,
          title: byParams ? 'parameters by stage' : 'multiply-adds by stage',
          x: { label: byParams ? 'parameters (millions)' : 'multiply-adds (billions)' },
          y: { label: chosen?.model.name ?? '', inverse: true },
          legend: false,
        },
      ),
    [rows, byParams, chosen, t],
  )
  if (chosen === undefined) return null
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Size and cost of eleven image classifiers"
      caption="Left: every network's parameter count against its multiply-adds for one image, both on log scales, computed from the layer specifications (224 × 224 RGB input; 227 for AlexNet, whose paper sizes need it; 32 × 32 grey for LeNet-5). The chosen network is drawn in ink. Right: how its parameters or multiply-adds split across its stages. Pick VGG-16 and parameters: the three dense layers hold 124 of its 138 million weights, while the convolutions do almost all of the arithmetic. Pick ResNet-50: global average pooling leaves its classifier with 2 million weights, and the convolutions hold the rest. No accuracies are shown; the counts are exact for the specifications, which match torchvision's published parameter counts."
      controls={
        <>
          <Select
            label="network"
            value={values.model}
            options={ZOO.map(({ model }) => ({ value: model.id, label: `${model.name} (${model.year})` }))}
            onChange={(v) => set({ model: v })}
          />
          <Choice
            label="stage breakdown"
            value={values.metric}
            options={[
              { value: 'params' as const, label: 'parameters' },
              { value: 'multiplies' as const, label: 'multiply-adds per image' },
            ]}
            onChange={(v) => set({ metric: v })}
          />
        </>
      }
      readouts={[
        { label: 'parameters', value: millions(chosen.cost.params) },
        { label: 'multiply-adds', value: billions(chosen.cost.multiplies) },
        { label: 'weight layers on the longest path', value: chosen.cost.depth },
        { label: 'last feature map', value: features?.outputShape.join(' × ') ?? '' },
        { label: 'receptive field there', value: side(features?.receptiveField.size[0] ?? Infinity) },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" aspect={350 / 320} narrowAspect={350 / 320} build={buildScatter} />
        <ResponsiveChart className="min-w-0" aspect={350 / 320} narrowAspect={350 / 320} build={buildStages} />
      </div>
    </FigureFrame>
  )
}
