import { useCallback, useMemo } from 'react'
import { bars, cartesian } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, Readouts, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { inceptionModule, type InceptionWidths } from '../_shared/architectures.ts'
import { layerCost, type LayerSpec } from '../_shared/network-cost.ts'

const BRANCHES = ['1×1 branch', '3×3 branch', '5×5 branch', 'pool branch']

type Costs = { branches: { params: number; multiplies: number; channels: number }[]; total: number; out: number }

function costs(w: InceptionWidths, channels: number, size: number, reduce: boolean): Costs {
  const input = [channels, size, size]
  const module = inceptionModule(w, { reduce }) as { branches: readonly (readonly LayerSpec[])[] }
  const branches = module.branches.map((b) => {
    const r = layerCost({ kind: 'sequence', layers: b }, input)
    return { params: r.params, multiplies: r.multiplies, channels: r.outputShape[0] ?? 0 }
  })
  return {
    branches,
    total: branches.reduce((s, b) => s + b.multiplies, 0),
    out: branches.reduce((s, b) => s + b.channels, 0),
  }
}

const millions = (v: number) => `${formatNumber(v / 1e6)} M`

/** One Inception module with and without its 1×1 reductions: multiply-adds per branch and the output width. */
export function InceptionModuleCost() {
  const t = useTokens()
  const { values, set } = useParams({ channels: 192, size: 28, w1: 64, r3: 96, w3: 128, r5: 16, w5: 32, wp: 32 })
  const { channels, size, w1, r3, w3, r5, w5, wp } = values
  const reduced = useMemo(
    () => costs([w1, r3, w3, r5, w5, wp], channels, size, true),
    [channels, size, w1, r3, w3, r5, w5, wp],
  )
  const naive = useMemo(
    () => costs([w1, r3, w3, r5, w5, wp], channels, size, false),
    [channels, size, w1, r3, w3, r5, w5, wp],
  )

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          bars(
            BRANCHES,
            [
              { name: 'naive', values: naive.branches.map((b) => b.multiplies / 1e6), colour: t.tab1 },
              { name: 'with 1×1 reductions', values: reduced.branches.map((b) => b.multiplies / 1e6), colour: t.tab0 },
            ],
            { horizontal: true },
          ),
        ],
        {
          figure: fig,
          x: { label: 'multiply-adds per image (millions)' },
          y: { label: 'branch', inverse: true },
        },
      ),
    [naive, reduced, t],
  )
  const width = (
    key: 'w1' | 'r3' | 'w3' | 'r5' | 'w5' | 'wp',
    label: string,
    min: number,
    max: number,
    step: number,
  ) => (
    <NumberField
      label={label}
      value={values[key]}
      onChange={(v) => set({ [key]: v })}
      min={min}
      max={max}
      step={step}
    />
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="What the 1×1 reductions save in an Inception module"
      caption="Multiply-adds of each branch of one Inception module for one image, with the 1×1 reductions (GoogLeNet's design) and without them (the naive module, where the 3×3 and 5×5 filters read all $C$ input channels and the pool branch passes all $C$ channels on). The defaults are GoogLeNet's module 3a on a 28 × 28 × 192 input. Lower the 3×3 or 5×5 reduce widths to cut the cost of those branches; raise $C$ to see the naive cost grow in proportion while the reduced branches grow only through their 1×1 layers."
      controls={
        <>
          <NumberField
            label="input channels $C$"
            value={channels}
            onChange={(v) => set({ channels: v })}
            min={16}
            max={1024}
            step={16}
            integer
            ladder={[192, 256, 480, 832]}
          />
          <NumberField
            label="input height and width"
            value={size}
            onChange={(v) => set({ size: v })}
            min={7}
            max={56}
            integer
            ladder={[7, 14, 28]}
          />
          {width('w1', '1×1 filters', 8, 256, 8)}
          {width('r3', '3×3 reduce', 8, 256, 8)}
          {width('w3', '3×3 filters', 8, 384, 8)}
          {width('r5', '5×5 reduce', 4, 64, 4)}
          {width('w5', '5×5 filters', 4, 128, 4)}
          {width('wp', 'pool projection', 8, 128, 8)}
        </>
      }
    >
      <ResponsiveChart aspect={720 / 280} narrowAspect={350 / 280} build={build} />
      <div className="mt-3 grid gap-4 md:grid-cols-2">
        <div>
          <div className="mb-1 text-xs font-medium text-muted-foreground">with reductions</div>
          <Readouts
            items={[
              { label: 'multiply-adds', value: millions(reduced.total) },
              { label: 'output channels', value: reduced.out },
            ]}
          />
        </div>
        <div>
          <div className="mb-1 text-xs font-medium text-muted-foreground">naive</div>
          <Readouts
            items={[
              { label: 'multiply-adds', value: millions(naive.total) },
              { label: 'output channels', value: naive.out },
              { label: 'cost ratio', value: `${formatNumber(naive.total / reduced.total)}×` },
            ]}
          />
        </div>
      </div>
    </FigureFrame>
  )
}
