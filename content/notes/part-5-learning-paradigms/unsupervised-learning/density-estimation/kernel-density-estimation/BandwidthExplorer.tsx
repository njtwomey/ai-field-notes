import { useCallback, useMemo } from 'react'
import { cartesian, lines, points as pointLayer } from 'omai-render/charts'
import { niceRange, type Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  useParams,
  useTokens,
  useHeldRange,
  Select,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { Button } from '@/components/ui/button'
import { bandwidthSilverman } from 'omai-engine/stats'
import { linspace, toFlat } from 'omai-engine/tensor'
import { DOMAIN, ise, sample, trueDensityAt } from '../_shared/bimodal'
import { kde, KERNEL_OPTIONS, type Kernel } from './kde'

const GRID = Array.from(toFlat(linspace(DOMAIN[0], DOMAIN[1], 160)))
const TRUTH = trueDensityAt(GRID)
const H_GRID = Array.from(toFlat(linspace(0.03, 1.2, 40)))

export function BandwidthExplorer() {
  const t = useTokens()
  const { values, set } = useParams({ h: 0.3, n: 200, kind: 'gaussian' as Kernel })
  const { h, n, kind } = values
  const data = useMemo(() => sample(n, 17), [n])
  const rule = useMemo(() => bandwidthSilverman(data), [data])
  // Integrated squared error over a grid of bandwidths: the curve on the right, recomputed only when the data change.
  const curve = useMemo(() => H_GRID.map((b) => ise(GRID, kde(data, GRID, b, kind), TRUTH)), [data, kind])
  const best = H_GRID[curve.indexOf(Math.min(...curve))]
  const estimate = useMemo(() => kde(data, GRID, h, kind), [data, h, kind])
  const error = ise(GRID, estimate, TRUTH)

  const densityRange = useHeldRange(niceRange([-0.02, Math.max(...estimate, ...TRUTH)]))
  const errorRange = useHeldRange(niceRange([0, Math.max(...curve)]))

  const buildDensity = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'true density', x: GRID, y: TRUTH, colour: t.tab1, width: 2, dash: 'dashed' },
            { name: 'estimate', x: GRID, y: estimate, colour: t.tab0, width: 2 },
          ]),
          pointLayer([{ name: 'sample', x: data, y: data.map(() => -0.01), colour: t.muted, size: 5, opacity: 0.7 }]),
        ],
        {
          figure: fig,
          x: { label: 'x', limits: DOMAIN },
          y: { label: 'density', limits: [-0.02, densityRange[1]] },
        },
      ),
    [estimate, data, densityRange, t],
  )

  const buildError = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([{ name: 'ISE', x: H_GRID, y: curve, colour: t.tab2, width: 2 }]),
          pointLayer([{ name: 'current $h$', x: [h], y: [error], colour: t.fg, symbol: 'diamond', size: 16 }]),
        ],
        {
          figure: fig,
          x: { label: 'bandwidth $h$', limits: [0, 1.2] },
          y: { label: 'integrated squared error', limits: errorRange },
        },
      ),
    [curve, h, error, errorRange, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Bandwidth controls the bias–variance trade-off"
      caption="Left: a kernel density estimate (blue) of a sample from a two-component Gaussian mixture (orange, dashed), with the sample as a rug along the bottom. Right: the integrated squared error of the estimate for every bandwidth (green), with the current bandwidth as an ink diamond. Drag the line labelled $h$ on the right, or use the slider. Small $h$ gives a spiky, high-variance estimate; large $h$ blurs the narrow mode. Silverman's rule assumes a single Gaussian and chooses too wide a bandwidth for the narrow mode."
      controls={
        <>
          <NumberField
            label="bandwidth $h$"
            value={h}
            onChange={(v) => set({ h: v })}
            min={0.03}
            max={1.2}
            step={0.01}
          />
          <NumberField
            label="sample size n"
            value={n}
            onChange={(v) => set({ n: v })}
            min={20}
            max={500}
            step={10}
            integer
          />
          <Select label="kernel" value={kind} options={KERNEL_OPTIONS} onChange={(v) => set({ kind: v })} />
          <Button variant="outline" size="sm" onClick={() => set({ h: rule })}>
            Use Silverman&apos;s rule
          </Button>
        </>
      }
      readouts={[
        { label: 'integrated squared error', value: formatNumber(error) },
        { label: "Silverman's h", value: formatNumber(rule) },
        { label: 'best h on this sample', value: formatNumber(best) },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" aspect={720 / 320} narrowAspect={350 / 320} build={buildDensity} />
        <ResponsiveChart
          className="min-w-0"
          aspect={720 / 320}
          narrowAspect={350 / 320}
          build={buildError}
          overlay={
            <DraggableLine
              colour={t.tab3}
              axis="x"
              value={h}
              min={0.03}
              max={1.2}
              step={0.01}
              label="h"
              onChange={(v) => set({ h: v })}
            />
          }
        />
      </div>
    </FigureFrame>
  )
}
