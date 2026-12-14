import { useCallback, useMemo } from 'react'
import { cartesian, heatmap, lines, points, type Layer } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  chain,
  DraggablePoints,
  FigureFrame,
  inBox,
  NumberField,
  onGrid,
  ResponsiveChart,
  useParams,
  useTokens,
  Choice,
  Select,
} from 'omai-render/react'
import { dependencyField, gatedKernels, rasterMask, type Architecture } from '../_shared/masked-convolution'
import {
  cellEdges,
  cellsOf,
  columnAxis,
  faintCell,
  rowAxis,
  rowY,
  SEQUENTIAL,
  topRowFirst,
  yRow,
} from '../_shared/grid-chart'

/** Image side in pixels. */
const N = 15
const ARCHITECTURES: { value: Architecture; label: string }[] = [
  { value: 'pixelcnn', label: 'PixelCNN: one masked stack' },
  { value: 'gated', label: 'gated PixelCNN: vertical + horizontal stacks' },
]
const KERNELS: { value: 3 | 5 | 7; label: string }[] = [
  { value: 3, label: '$3 \\times 3$' },
  { value: 5, label: '$5 \\times 5$' },
  { value: 7, label: '$7 \\times 7$' },
]

/** A kernel mask as a small grid chart: kept weights dark, zeroed weights pale, the centre marked. */
function kernelPanel(fig: Figure, rows: number[][], ink: string, faint: string): ReturnType<typeof cartesian> {
  const h = rows.length
  const w = rows[0]?.length ?? 0
  const edges = cellEdges(h, w)
  const centre = { x: [(w - 1) / 2], y: [rowY((h - 1) / 2, h)] }
  return cartesian(
    [
      heatmap(topRowFirst(rows), {
        x: cellsOf(w),
        y: cellsOf(h),
        smooth: 'cells',
        ramp: [faint, SEQUENTIAL[SEQUENTIAL.length - 3] ?? ink],
        range: [0, 1],
        colourBar: false,
      }),
      lines([{ x: edges.x, y: edges.y, colour: ink, width: 0.5, opacity: 0.4 }]),
      points([{ ...centre, colour: ink, symbol: 'diamond', size: 7 }]),
    ],
    {
      figure: fig,
      aspect: 'equal',
      legend: false,
      adjustable: 'box',
      x: { limits: [-0.5, w - 0.5], show: false, splitLine: false },
      y: { limits: [-0.5, h - 0.5], show: false, splitLine: false },
    },
  )
}

/**
 * Masked convolutions and the pixels one output depends on. The stack is built from the engine's conv2d with 0/1
 * kernels, and the field is the engine's effective receptive field (the output's gradient with respect to the
 * input), so a pixel counts as read exactly when the output depends on it.
 */
export function MaskedReceptiveField() {
  const t = useTokens()
  const { values, set } = useParams({
    architecture: 'pixelcnn' as Architecture,
    kernel: 3 as 3 | 5 | 7,
    layers: 3,
    row: 10,
    col: 7,
  })
  const { architecture, kernel: k, layers: L, row, col } = values

  const field = useMemo(() => dependencyField(architecture, N, k, L, row, col), [architecture, k, L, row, col])

  const kernels = useMemo(() => {
    if (architecture === 'pixelcnn')
      return [
        { title: 'mask A (layer 1)', rows: rasterMask(k, 'A') },
        { title: 'mask B (layers 2 and on)', rows: rasterMask(k, 'B') },
      ]
    const a = gatedKernels(k, 'A')
    const b = gatedKernels(k, 'B')
    return [
      { title: 'vertical stack (then shifted down one row)', rows: a.vertical },
      { title: 'horizontal, mask A (layer 1)', rows: a.horizontal },
      { title: 'horizontal, mask B', rows: b.horizontal },
    ]
  }, [architecture, k])

  const buildKernels = useMemo(
    () => kernels.map((kn) => (fig: Figure) => kernelPanel(fig, kn.rows, t.fg, faintCell(t.mode))),
    [kernels, t.fg, t.mode],
  )

  const layers = useMemo(() => {
    const peak = Math.max(...field.weight.flat())
    const shade = field.weight.map((r) => r.map((w) => (w > 0 ? Math.sqrt(w / peak) : Number.NaN)))
    const blind = field.blind.map((r) => r.map((b) => (b ? 1 : Number.NaN)))
    const edges = cellEdges(N, N)
    const out: Layer[] = [
      heatmap(topRowFirst(shade), {
        x: cellsOf(N),
        y: cellsOf(N),
        smooth: 'cells',
        ramp: SEQUENTIAL,
        range: [0, 1],
        colourBar: false,
      }),
    ]
    if (field.blindCount > 0)
      out.push(
        heatmap(topRowFirst(blind), {
          x: cellsOf(N),
          y: cellsOf(N),
          smooth: 'cells',
          ramp: [t.tab1, t.tab1],
          range: [0, 1],
          colourBar: false,
          opacity: 0.75,
        }),
      )
    out.push(lines([{ x: edges.x, y: edges.y, colour: t.muted, width: 0.5, opacity: 0.5 }]))
    out.push(points([{ name: 'target pixel', x: [col], y: [rowY(row, N)], colour: t.fg, symbol: 'diamond', size: 11 }]))
    return out
  }, [field, row, col, t])

  const buildField = useCallback(
    (fig: Figure) =>
      cartesian(layers, {
        figure: fig,
        aspect: 'equal',
        legend: false,
        x: columnAxis('column', N),
        y: rowAxis('row', N),
      }),
    [layers],
  )

  const handle = (
    <DraggablePoints
      points={[[col, rowY(row, N)]]}
      labels={['target pixel']}
      colour={t.tab2}
      constrain={chain(onGrid(1), inBox([0, N - 1], [0, N - 1]))}
      onChange={(pts) => {
        const p = pts[0]
        if (p) set({ col: Math.round(p[0]), row: Math.round(yRow(p[1], N)) })
      }}
    />
  )

  const before = row * N + col
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Masked convolutions and the blind spot"
      caption="Top: the kernel masks of the chosen architecture; blue cells are kept weights, pale cells are fixed at zero, the diamond is the kernel centre. Bottom: a $15 \times 15$ image and the pixels that the output at the target pixel (ink diamond) depends on after $L$ layers, shaded in blue by their share of the paths from input to output. Orange cells come before the target in raster order and lie within the stack's reach, yet the output never reads them: the blind spot. Drag the green handle on the target pixel. A plain PixelCNN's field grows up and to the left but never to the upper right, because mask B lets each layer look only at pixels left of the centre in the centre row, and that gap is inherited layer by layer. Gated PixelCNN's vertical stack sees full rows above and reaches the horizontal stack one row lower, so its field has no blind spot. The count of pixels read at or after the target stays zero in both: the masks are causal."
      controls={
        <>
          <Select
            label="architecture"
            value={architecture}
            options={ARCHITECTURES}
            onChange={(v) => set({ architecture: v })}
          />
          <Choice label="kernel" value={k} options={KERNELS} onChange={(v) => set({ kernel: v })} />
          <NumberField
            label="layers $L$"
            value={L}
            onChange={(v) => set({ layers: v })}
            min={1}
            max={8}
            step={1}
            integer
          />
        </>
      }
      readouts={[
        { label: 'pixels before the target', value: String(before) },
        { label: 'pixels the output reads', value: String(field.seen) },
        { label: 'blind spot within reach', value: String(field.blindCount) },
        { label: 'pixels read at or after the target', value: String(field.leaks) },
      ]}
    >
      <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
        {buildKernels.map((build, i) => (
          <div key={kernels[i]?.title ?? i} className="min-w-0 space-y-1">
            <div className="text-center text-xs text-muted-foreground">{kernels[i]?.title}</div>
            <ResponsiveChart className="min-w-0" aspect={240 / 130} build={build} />
          </div>
        ))}
      </div>
      <div className="mx-auto mt-3 max-w-[520px]">
        <ResponsiveChart square build={buildField} overlay={handle} />
      </div>
    </FigureFrame>
  )
}
