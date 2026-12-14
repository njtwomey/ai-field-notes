import { useCallback, useMemo } from 'react'
import { bars, cartesian, heatmap, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  useParams,
  useTokens,
  Choice,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { conv2d, layerCost } from 'omai-engine/nn'
import { Generator, keyFromPath } from 'omai-engine/random'
import { abs, fromStorage, item, max, sub, toFlat } from 'omai-engine/tensor'
import { columnAxis, gridEdges, rowAxis, rowY, SEQUENTIAL, topRowFirst, yRow } from '../_shared/grid-chart'

/** Channels drawn in the connectivity panel. */
const SHOWN = 16
const KERNEL = 3
const CELLS = Array.from({ length: SHOWN }, (_, i) => i)

const BARS = ['standard k × k', 'grouped k × k, g groups', 'depthwise k × k', 'depthwise + 1 × 1 (separable)']
type Groups = 1 | 2 | 4 | 8 | 16

/**
 * Grouped convolution as a block-diagonal connection pattern between input and output channels, checked against a full
 * convolution whose kernel is zero outside the blocks, and its cost against a standard and a depthwise separable layer.
 */
export function GroupedConvolution() {
  const t = useTokens()
  const { values, set } = useParams({ groups: 4 as Groups, channels: 256, kernel: 3, size: 56, output: 5 })
  const g = values.groups
  const per = SHOWN / g
  const o = values.output
  const first = Math.floor(o / per) * per

  // Connectivity: output channel o reads input channel c when both are in the same group.
  const connections = useMemo(
    () =>
      heatmap(topRowFirst(CELLS.map((r) => CELLS.map((c) => (Math.floor(r / per) === Math.floor(c / per) ? 1 : 0)))), {
        x: CELLS,
        y: CELLS,
        smooth: 'cells',
        ramp: SEQUENTIAL,
        range: [0, 1],
        label: 'connected',
        colourBar: false,
      }),
    [per],
  )
  const edges = useMemo(() => {
    const at = Array.from({ length: g + 1 }, (_, b) => b * per - 0.5)
    return gridEdges(at, at, [-0.5, SHOWN - 0.5], [-0.5, SHOWN - 0.5])
  }, [g, per])

  // Equivalence check on a seeded random 16-channel 6 × 6 input: grouped kernels against the block-diagonal full kernel.
  const check = useMemo(() => {
    const s = new Generator(keyFromPath(0, 'grouped-convolution/check'))
    const x = s.normal([1, SHOWN, 6, 6])
    const w = toFlat(s.normal([SHOWN, per, KERNEL, KERNEL]))
    const dense = new Array<number>(SHOWN * SHOWN * KERNEL * KERNEL).fill(0)
    for (let r = 0; r < SHOWN; r++) {
      const block = Math.floor(r / per)
      for (let ci = 0; ci < per; ci++) {
        const c = block * per + ci
        for (let tap = 0; tap < KERNEL * KERNEL; tap++) {
          dense[(r * SHOWN + c) * KERNEL * KERNEL + tap] = w[(r * per + ci) * KERNEL * KERNEL + tap] ?? 0
        }
      }
    }
    const grouped = conv2d(x, fromStorage(Float64Array.from(w), [SHOWN, per, KERNEL, KERNEL], 'float64'), { groups: g })
    const full = conv2d(x, fromStorage(Float64Array.from(dense), [SHOWN, SHOWN, KERNEL, KERNEL], 'float64'))
    return item(max(abs(sub(grouped, full))))
  }, [g, per])

  const C = values.channels
  const k = values.kernel
  const side = values.size
  const pad = Math.floor((k - 1) / 2)
  const divisible = C % g === 0
  const cost = useMemo(() => {
    const input = [C, side, side]
    const conv = (kernel: number, padding: number, groups: number) =>
      layerCost({ kind: 'conv', outChannels: C, kernel, padding, groups, bias: false }, input)
    return {
      standard: conv(k, pad, 1),
      grouped: divisible ? conv(k, pad, g) : undefined,
      depthwise: conv(k, pad, C),
      pointwise: conv(1, 0, 1),
    }
  }, [C, k, pad, g, divisible, side])
  const macs = useMemo(
    () =>
      [
        cost.standard.multiplyAdds,
        cost.grouped?.multiplyAdds ?? 0,
        cost.depthwise.multiplyAdds,
        cost.depthwise.multiplyAdds + cost.pointwise.multiplyAdds,
      ].map((v) => v / 1e6),
    [cost],
  )
  // No biases, so the parameters are the weights.
  const separable = cost.depthwise.params + cost.pointwise.params

  const buildConnections = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          connections,
          lines([{ ...edges, colour: t.muted, width: 1 }]),
          lines([{ x: [first - 0.5, first + per - 0.5], y: [rowY(o, SHOWN), rowY(o, SHOWN)], colour: t.fg, width: 3 }]),
        ],
        {
          figure: fig,
          x: columnAxis('input channel c', SHOWN),
          y: rowAxis('output channel', SHOWN),
          legend: false,
        },
      ),
    [connections, edges, t, first, per, o],
  )
  const buildCosts = useCallback(
    (fig: Figure) =>
      cartesian([bars(BARS, [{ name: 'multiply-accumulates', values: macs, colour: t.tab0 }], { horizontal: true })], {
        figure: fig,
        x: { label: 'multiply-accumulates per image (millions)' },
        y: { inverse: true },
        legend: false,
      }),
    [t, macs],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Grouped and depthwise convolution"
      caption="Left: which input channels each output channel reads, for 16 channels split into $g$ groups. A filled cell means the output channel has a $k \times k$ kernel on that input channel. Drag the horizontal guide to pick an output channel. $g = 1$ is a standard convolution, $g = 16$ is depthwise. The readout checks the grouped layer against a full convolution whose kernel is zero outside the diagonal blocks, on a seeded random input: the two agree to rounding. Right: multiply-accumulates of four layers at the typed channel count, kernel and map size."
      controls={
        <>
          <Choice
            label="groups $g$ (of 16 channels drawn)"
            value={g}
            options={[1, 2, 4, 8, 16] as const}
            onChange={(v) => set({ groups: v })}
          />
          <NumberField
            label="channels $C = C'$ for the cost"
            value={C}
            onChange={(v) => set({ channels: v })}
            min={16}
            max={4096}
            integer
            ladder={[64, 128, 256, 512, 1024]}
          />
          <NumberField
            label="kernel $k$ for the cost"
            value={k}
            onChange={(v) => set({ kernel: v })}
            min={1}
            max={11}
            integer
            ladder={[3, 5, 7]}
          />
          <NumberField
            label="feature map side"
            value={side}
            onChange={(v) => set({ size: v })}
            min={1}
            max={512}
            integer
            ladder={[7, 14, 28, 56, 112]}
          />
        </>
      }
      readouts={[
        {
          label: `output channel ${o} reads`,
          value: `input channels ${first} to ${first + per - 1} (${per} of ${SHOWN})`,
        },
        { label: 'max |grouped − block-diagonal full|', value: check === 0 ? '0' : check.toExponential(1) },
        { label: 'standard weights', value: cost.standard.params.toLocaleString('en-GB') },
        {
          label: `grouped weights ($g = ${g}$)`,
          value: cost.grouped ? cost.grouped.params.toLocaleString('en-GB') : `C = ${C} is not divisible by ${g}`,
        },
        {
          label: 'separable weights',
          value: `${separable.toLocaleString('en-GB')} (${formatNumber(cost.standard.params / separable)} × fewer)`,
        },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart
          className="min-w-0"
          aspect={350 / 280}
          narrowAspect={350 / 280}
          build={buildConnections}
          overlay={
            <DraggableLine
              colour={t.tab1}
              axis="y"
              value={rowY(o, SHOWN)}
              onChange={(v) => set({ output: Math.min(SHOWN - 1, Math.max(0, Math.round(yRow(v, SHOWN)))) })}
              min={0}
              max={SHOWN - 1}
              step={1}
              label="output channel"
            />
          }
        />
        <ResponsiveChart className="min-w-0" aspect={350 / 280} narrowAspect={350 / 280} build={buildCosts} />
      </div>
    </FigureFrame>
  )
}
