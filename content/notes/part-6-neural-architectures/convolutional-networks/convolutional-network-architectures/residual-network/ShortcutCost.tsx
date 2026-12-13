import { useCallback, useMemo } from 'react'
import { bars, cartesian } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, ResponsiveChart, useParams, useTokens, Select } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { resnet } from '../_shared/architectures.ts'
import { layerCost, networkCost, type LayerSpec } from '../_shared/network-cost.ts'

type Depth = 18 | 34 | 50 | 101 | 152
type Option = 'A' | 'B' | 'C'

const STAGES = ['stage 1', 'stage 2', 'stage 3', 'stage 4']
const AT = [0, 1, 2, 3]

/** A projection shortcut: 1×1 convolution with the block's stride, then batch normalisation. */
const projection = (out: number, stride: number): LayerSpec => ({
  kind: 'sequence',
  layers: [{ kind: 'conv', out, kernel: 1, stride, padding: 0, bias: false }, { kind: 'norm' }],
})

type Cost = { params: number; multiplies: number }
const ZERO: Cost = { params: 0, multiplies: 0 }
const add = (a: Cost, b: Cost, times = 1): Cost => ({
  params: a.params + times * b.params,
  multiplies: a.multiplies + times * b.multiplies,
})

/**
 * Per-stage cost of a ResNet with shortcut option A (identity, zero-padded channels), B (projection only where the
 * shape changes, the networks of the paper) or C (projection on every block). `networkCost` counts the network as
 * built, with option B; the shortcuts are counted on their own with `layerCost` at each block's input shape, so the
 * network under A or C is the B count minus its projections plus the option's.
 */
function shortcutCost(depth: Depth, option: Option) {
  const model = resnet(depth)
  const cost = networkCost(model.stages, model.input)
  let builtShortcuts = ZERO
  let shortcuts = ZERO
  let projections = 0
  let blocks = 0
  const stages = AT.map((i) => {
    const row = cost.layers[i + 1]
    const [inC = 0, h = 1, w = 1] = row?.inputShape ?? []
    const [out = 0, h2 = 1, w2 = 1] = row?.outputShape ?? []
    const n = model.stages[i + 1]?.layers.length ?? 0
    const stride = h / h2
    const first = layerCost(projection(out, stride), [inC, h, w])
    const rest = layerCost(projection(out, 1), [out, h2, w2])
    const needed = stride !== 1 || inC !== out
    const built = needed ? first : ZERO
    const chosen = option === 'C' ? add(first, rest, n - 1) : option === 'B' ? built : ZERO
    builtShortcuts = add(builtShortcuts, built)
    shortcuts = add(shortcuts, chosen)
    projections += option === 'C' ? n : option === 'B' && needed ? 1 : 0
    blocks += n
    return { branchParams: (row?.params ?? 0) - built.params, shortcutParams: chosen.params }
  })
  return {
    stages,
    shortcuts,
    projections,
    blocks,
    params: cost.params - builtShortcuts.params + shortcuts.params,
    multiplies: cost.multiplies - builtShortcuts.multiplies + shortcuts.multiplies,
  }
}

/** Where the parameters of a ResNet sit, for identity, needed-only and all-projection shortcuts. */
export function ShortcutCost() {
  const t = useTokens()
  const { values, set } = useParams({ depth: 50 as Depth, option: 'B' as Option })
  const { depth, option } = values
  const c = useMemo(() => shortcutCost(depth, option), [depth, option])
  const identity = useMemo(() => shortcutCost(depth, 'A'), [depth])
  const extra = (100 * (c.multiplies - identity.multiplies)) / identity.multiplies

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          bars(STAGES, [
            { name: 'residual branches', values: c.stages.map((s) => s.branchParams / 1e6), colour: t.tab0 },
            { name: 'shortcuts', values: c.stages.map((s) => s.shortcutParams / 1e6), colour: t.tab1 },
          ]),
        ],
        { figure: fig, x: { label: 'stage' }, y: { label: 'parameters (millions)' } },
      ),
    [c, t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="What shortcuts cost"
      caption="Parameters of each stage of a ResNet, split into the residual branches and the shortcuts, counted from the network's layer specification with batch normalisation included. Option A keeps every shortcut an identity and pads the extra channels with zeros, so its shortcuts cost nothing. Option B, used for the ImageNet ResNets of He et al. (2016), puts a 1 × 1 projection on each block whose shape changes: three blocks in ResNet-18 and -34, four in the bottleneck networks, whose first block widens 64 channels to 256. Option C puts a projection on every block. In a bottleneck network a projection has almost as many weights as the branch beside it, so in ResNet-50 option C adds 75% to 88% to the parameters of each stage."
      controls={
        <>
          <Select
            label="ResNet depth"
            value={depth}
            options={[18, 34, 50, 101, 152] as const}
            onChange={(v) => set({ depth: v })}
          />
          <Select
            label="shortcuts"
            value={option}
            options={[
              { value: 'A' as const, label: 'A: identity, zero-padded channels' },
              { value: 'B' as const, label: 'B: projection where the shape changes' },
              { value: 'C' as const, label: 'C: projection on every block' },
            ]}
            onChange={(v) => set({ option: v })}
          />
        </>
      }
      readouts={[
        { label: 'projection shortcuts', value: `${c.projections} of ${c.blocks} blocks` },
        { label: 'shortcut parameters', value: formatNumber(c.shortcuts.params) },
        { label: 'share of the network', value: `${formatNumber((100 * c.shortcuts.params) / c.params)}%` },
        { label: 'network parameters', value: `${formatNumber(c.params / 1e6)} M` },
        { label: 'multiply-adds per 224 × 224 image', value: `${formatNumber(c.multiplies / 1e9)} G` },
        { label: 'multiply-adds above option A', value: `${formatNumber(extra)}%` },
      ]}
    >
      <ResponsiveChart aspect={720 / 300} narrowAspect={350 / 300} build={build} />
    </FigureFrame>
  )
}
