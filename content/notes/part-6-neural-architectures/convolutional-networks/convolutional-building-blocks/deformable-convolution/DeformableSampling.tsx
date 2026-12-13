import { useCallback, useMemo, useState } from 'react'
import { cartesian, heatmap, lines, points, vectorField } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggablePoints,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  useParams,
  useTokens,
  Select,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { deformableConvolutionAt, type Vec2 } from '../_shared/deformable-sampling'
import { columnAxis, rowAxis, rowY, SEQUENTIAL, topRowFirst, yRow } from '../_shared/grid-chart'

const K = 3
type KernelName = 'mean' | 'line'
/** The mean of the nine samples, and a line detector: twice the middle row minus the outer rows, over 3. */
const KERNELS: Record<KernelName, number[]> = {
  mean: new Array(K * K).fill(1 / (K * K)),
  line: [-1, -1, -1, 2, 2, 2, -1, -1, -1].map((v) => v / 3),
}
const KERNEL_OPTIONS = [
  { value: 'mean' as const, label: 'mean of the nine samples' },
  { value: 'line' as const, label: 'line detector (middle row minus outer rows)' },
]
/** Regular offsets p_n = (u − 1, v − 1), row-major over the kernel. */
const GRID: Vec2[] = Array.from({ length: K * K }, (_, n): Vec2 => [Math.floor(n / K) - 1, (n % K) - 1])
const ZEROS: Vec2[] = GRID.map(() => [0, 0])

/** The worked example: a 5 × 5 image with a bright anti-diagonal ridge. */
const RIDGE = { size: 5, pixels: [0, 0, 1, 4, 8, 0, 1, 4, 8, 4, 1, 4, 8, 4, 1, 4, 8, 4, 1, 0, 8, 4, 1, 0, 0] }
const RIDGE_OFFSETS: Vec2[] = [
  [0.4, 0.8],
  [0, 0.5],
  [0, 0],
  [0.5, 0],
  [0, 0],
  [-0.5, 0],
  [0, 0],
  [0, -0.5],
  [-0.8, -0.4],
]

/** A 15 × 15 image of a bright ring of radius 4√2 about (7, 7), so it passes through (11, 11). */
const RING_SIZE = 15
const RING_CENTRE: Vec2 = [7, 7]
const RING_RADIUS = 4 * Math.SQRT2
const RING = {
  size: RING_SIZE,
  pixels: Array.from({ length: RING_SIZE * RING_SIZE }, (_, q) => {
    const rho = Math.hypot(Math.floor(q / RING_SIZE) - RING_CENTRE[0], (q % RING_SIZE) - RING_CENTRE[1])
    return Math.exp(-((rho - RING_RADIUS) ** 2) / (2 * 0.6 ** 2))
  }),
}

type Preset = 'regular' | 'worked' | 'dilated' | 'scaled' | 'rotated' | 'bent'

/** The offsets Δp_n of a preset at output position p0. */
function presetOffsets(preset: Preset, p0: Vec2): Vec2[] {
  const rotate = (q: Vec2, a: number): Vec2 => [
    q[0] * Math.cos(a) + q[1] * Math.sin(a),
    -q[0] * Math.sin(a) + q[1] * Math.cos(a),
  ]
  // p0 relative to the ring's centre, in (row, column), and its distance ρ0 from it.
  const rel: Vec2 = [p0[0] - RING_CENTRE[0], p0[1] - RING_CENTRE[1]]
  const rho = Math.hypot(rel[0], rel[1]) || 1
  if (preset === 'bent') {
    // Kernel column b runs along the ring (angle φ0 ± b/ρ0) and kernel row a across it (radius ρ0 ± a), so the
    // middle row follows the ring. Of the four sign choices, take the one closest to the regular grid.
    const options: Vec2[][] = []
    for (const sa of [1, -1]) {
      for (const sb of [1, -1]) {
        options.push(
          GRID.map(([a, b]): Vec2 => {
            const angle = Math.atan2(rel[0], rel[1]) + (sb * b) / rho
            const radius = rho + sa * a
            return [
              RING_CENTRE[0] + radius * Math.sin(angle) - p0[0] - a,
              RING_CENTRE[1] + radius * Math.cos(angle) - p0[1] - b,
            ]
          }),
        )
      }
    }
    const length = (o: Vec2[]) => o.reduce((acc, d) => acc + Math.hypot(d[0], d[1]), 0)
    return options.reduce((best, o) => (length(o) < length(best) ? o : best))
  }
  return GRID.map((q, n): Vec2 => {
    let target: Vec2 = q
    if (preset === 'worked') return RIDGE_OFFSETS[n] ?? [0, 0]
    if (preset === 'dilated') target = [2 * q[0], 2 * q[1]]
    if (preset === 'scaled') target = [1.5 * q[0], 1.5 * q[1]]
    if (preset === 'rotated') target = rotate(q, -Math.PI / 4)
    return [target[0] - q[0], target[1] - q[1]]
  })
}

const range = (n: number) => Array.from({ length: n }, (_, i) => i)

const KERNEL_LABELS = KERNEL_OPTIONS
const RIDGE_PRESETS: { value: Preset; label: string }[] = [
  { value: 'regular', label: 'regular grid' },
  { value: 'worked', label: 'worked-example offsets' },
  { value: 'dilated', label: 'dilation 2' },
  { value: 'scaled', label: 'scaled by 1.5' },
  { value: 'rotated', label: 'rotated by 45°' },
]
const RING_PRESETS: { value: Preset; label: string }[] = [
  { value: 'regular', label: 'regular grid' },
  { value: 'dilated', label: 'dilation 2' },
  { value: 'scaled', label: 'scaled by 1.5' },
  { value: 'rotated', label: 'rotated by 45°' },
  { value: 'bent', label: 'bent along the ring' },
]

/**
 * A 3 × 3 kernel at one output position, its regular sampling grid and its deformed one, with every tap
 * draggable; the tap last dragged shows its four bilinear neighbours and weights.
 */
export function DeformableSampling() {
  const tk = useTokens()
  const { values, set } = useParams({
    image: 'ridge' as 'ridge' | 'ring',
    ridgePreset: 'worked' as Preset,
    ringPreset: 'bent' as Preset,
    ridgeKernel: 'mean' as KernelName,
    ringKernel: 'line' as KernelName,
    row: 11,
    col: 11,
  })
  const ridge = values.image === 'ridge'
  const image = ridge ? RIDGE : RING
  const preset = ridge ? values.ridgePreset : values.ringPreset
  const kernel = KERNELS[ridge ? values.ridgeKernel : values.ringKernel]
  const r0 = ridge ? 2 : values.row
  const c0 = ridge ? 2 : values.col
  const key = `${values.image}:${preset}:${r0}:${c0}`

  // Dragged offsets belong to one image, preset and position; any change of those opens at the preset again.
  const [dragged, setDragged] = useState<{ key: string; offsets: Vec2[] } | null>(null)
  const [selected, setSelected] = useState(0)
  const offsets = useMemo(
    () => (dragged !== null && dragged.key === key ? dragged.offsets : presetOffsets(preset, [r0, c0])),
    [dragged, key, preset, r0, c0],
  )

  const n = image.size
  const surface = useMemo(
    () =>
      heatmap(topRowFirst(range(n).map((r) => range(n).map((c) => image.pixels[r * n + c] ?? 0))), {
        x: range(n),
        y: range(n),
        smooth: 'cells',
        ramp: SEQUENTIAL,
        label: 'pixel',
      }),
    [image, n],
  )
  const regular = useMemo(
    () => deformableConvolutionAt(image.pixels, n, n, kernel, K, [r0, c0], ZEROS),
    [image, n, kernel, r0, c0],
  )
  const deformed = useMemo(
    () => deformableConvolutionAt(image.pixels, n, n, kernel, K, [r0, c0], offsets),
    [image, n, kernel, r0, c0, offsets],
  )

  const tap = deformed.taps[selected] ?? deformed.taps[0]
  // Effective dilation (Dai et al., table 2): the mean distance between horizontally or vertically adjacent taps.
  const pairs: [number, number][] = []
  for (let u = 0; u < K; u++) {
    for (let v = 0; v < K; v++) {
      if (v + 1 < K) pairs.push([u * K + v, u * K + v + 1])
      if (u + 1 < K) pairs.push([u * K + v, (u + 1) * K + v])
    }
  }
  const dilation =
    pairs.reduce((acc, [a, b]) => {
      const pa = deformed.taps[a]?.position ?? [0, 0]
      const pb = deformed.taps[b]?.position ?? [0, 0]
      return acc + Math.hypot(pa[0] - pb[0], pa[1] - pb[1])
    }, 0) / pairs.length

  // Chart coordinates are (column, n − 1 − row): row 0 at the top.
  const xy = (p: readonly [number, number]): [number, number] => [p[1], rowY(p[0], n)]
  const neighbours = useMemo(
    () => (tap?.neighbours ?? []).filter((q) => q.row >= 0 && q.row < n && q.col >= 0 && q.col < n),
    [tap, n],
  )
  const build = useCallback(
    (fig: Figure) => {
      const at = (p: readonly [number, number]): [number, number] => [p[1], rowY(p[0], n)]
      const moved = deformed.taps.filter(
        (q) => Math.hypot(q.position[0] - q.regular[0], q.position[1] - q.regular[1]) > 0.05,
      )
      return cartesian(
        [
          surface,
          points([
            {
              name: 'regular grid $p_0 + p_n$',
              x: deformed.taps.map((q) => q.regular[1]),
              y: deformed.taps.map((q) => rowY(q.regular[0], n)),
              size: 7,
              colour: tk.muted,
            },
          ]),
          ...(moved.length > 0
            ? [
                vectorField(
                  moved.map((q) => ({ from: at(q.regular), to: at(q.position), magnitude: 1 })),
                  { colour: tk.muted, head: 6, width: 1.5 },
                ),
              ]
            : []),
          ...(neighbours.length > 0 && tap !== undefined
            ? [
                lines([
                  {
                    x: neighbours.flatMap((q) => [tap.position[1], q.col, Number.NaN]),
                    y: neighbours.flatMap((q) => [rowY(tap.position[0], n), rowY(q.row, n), Number.NaN]),
                    colour: tk.fg,
                    dash: 'dashed',
                    width: 1,
                  },
                ]),
                points([
                  {
                    name: 'bilinear neighbours of the selected tap',
                    x: neighbours.map((q) => q.col),
                    y: neighbours.map((q) => rowY(q.row, n)),
                    labels: neighbours.map((q) => formatNumber(q.weight)),
                    size: 6,
                    colour: tk.fg,
                  },
                ]),
              ]
            : []),
          points([
            {
              name: 'sampled positions $p_0 + p_n + \\Delta p_n$',
              x: deformed.taps.map((q) => q.position[1]),
              y: deformed.taps.map((q) => rowY(q.position[0], n)),
              size: 9,
              colour: tk.tab1,
            },
          ]),
        ],
        { figure: fig, aspect: 'equal', x: columnAxis('column', n), y: rowAxis('row', n) },
      )
    },
    [surface, deformed, neighbours, tap, n, tk],
  )

  const drag = (pts: readonly (readonly [number, number])[]) => {
    const clamp = (v: number) => Math.min(Math.max(v, -0.5), n - 0.5)
    // The tap that moved: the point that is no longer where its tap was drawn.
    const index = pts.findIndex((p, m) => {
      const was = deformed.taps[m]?.position
      return was !== undefined && Math.hypot(p[0] - was[1], yRow(p[1], n) - was[0]) > 1e-9
    })
    const p = pts[index]
    const reg = deformed.taps[index]?.regular
    if (index < 0 || p === undefined || reg === undefined) return
    const next = offsets.map((o, m): Vec2 => (m === index ? [clamp(yRow(p[1], n)) - reg[0], clamp(p[0]) - reg[1]] : o))
    setDragged({ key, offsets: next })
    setSelected(index)
  }
  if (tap === undefined) return null
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Sampling positions of a deformable 3 × 3 kernel"
      caption="The image with the regular 3 × 3 grid around one output position (grey) and the deformed sampling positions (coloured), each joined to its regular position by its offset. Drag any coloured point to change its offset; the tap you dragged last shows its four integer neighbours with their bilinear weights. With the mean kernel the output is the average brightness the taps see: on the diagonal ridge the worked-example offsets pull six taps towards the ridge and raise the output from 4.67 to 6.43. The line detector responds when its middle row lies on a bright line and its outer rows do not: on the ridge, rotating the grid by 45° raises it from 2.0 to 8.2. On the ring, type other output positions on the ring, such as (3, 11) or (11, 3): the fixed rotation fits only at (3, 3) and (11, 11), where the ring runs along the rotated rows, while the grid bent along the ring keeps its middle row on the ring everywhere. A deformable layer predicts a different set of offsets at every position, which is what the bent grid needs."
      controls={
        <>
          <Select
            label="image"
            value={values.image}
            options={[
              { value: 'ridge' as const, label: 'diagonal ridge, 5 × 5 (worked example)' },
              { value: 'ring' as const, label: 'ring, 15 × 15' },
            ]}
            onChange={(v) => set({ image: v })}
          />
          {ridge ? (
            <>
              <Select
                label="offsets"
                value={values.ridgePreset}
                options={RIDGE_PRESETS}
                onChange={(v) => set({ ridgePreset: v })}
              />
              <Select
                label="kernel"
                value={values.ridgeKernel}
                options={KERNEL_LABELS}
                onChange={(v) => set({ ridgeKernel: v })}
              />
            </>
          ) : (
            <>
              <Select
                label="offsets"
                value={values.ringPreset}
                options={RING_PRESETS}
                onChange={(v) => set({ ringPreset: v })}
              />
              <Select
                label="kernel"
                value={values.ringKernel}
                options={KERNEL_LABELS}
                onChange={(v) => set({ ringKernel: v })}
              />
              <NumberField
                label="output row"
                value={values.row}
                onChange={(v) => set({ row: v })}
                min={1}
                max={RING_SIZE - 2}
                integer
              />
              <NumberField
                label="output column"
                value={values.col}
                onChange={(v) => set({ col: v })}
                min={1}
                max={RING_SIZE - 2}
                integer
              />
            </>
          )}
        </>
      }
      readouts={[
        { label: 'regular output $y(p_0)$', value: formatNumber(regular.value) },
        { label: 'deformable output $y(p_0)$', value: formatNumber(deformed.value) },
        { label: 'effective dilation', value: formatNumber(dilation) },
        {
          label: `tap ${selected + 1}: offset $\\Delta p$`,
          value: `(${formatNumber(offsets[selected]?.[0] ?? 0)}, ${formatNumber(offsets[selected]?.[1] ?? 0)})`,
        },
        {
          label: `tap ${selected + 1}: $x$ at (${formatNumber(tap.position[0])}, ${formatNumber(tap.position[1])})`,
          value: formatNumber(tap.value),
        },
        { label: 'bilinear weights', value: tap.neighbours.map((q) => formatNumber(q.weight)).join(', ') },
        {
          label: '$\\partial y / \\partial \\Delta p$ (row, column)',
          value: `(${formatNumber(deformed.offsetGradient[selected]?.[0] ?? 0)}, ${formatNumber(deformed.offsetGradient[selected]?.[1] ?? 0)})`,
        },
      ]}
    >
      <div className="mx-auto max-w-lg">
        <ResponsiveChart
          square
          build={build}
          overlay={
            <DraggablePoints
              points={deformed.taps.map((q) => xy(q.position))}
              colour={tk.tab1}
              onActive={(i) => setSelected(i)}
              onChange={drag}
            />
          }
        />
      </div>
    </FigureFrame>
  )
}
