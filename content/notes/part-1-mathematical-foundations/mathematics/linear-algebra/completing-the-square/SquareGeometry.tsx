import { useCallback, useMemo } from 'react'
import { linspace, toFlat } from 'omai-engine/tensor'
import { cartesian, lines, points, polygons } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggablePoints,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  Tex,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'

const B = { min: 1, max: 12, step: 0.5 }
const C = { min: 1, max: 60, step: 1 }
// The largest completed square, at b and c both maximal, sets a fixed view so the picture does not rescale.
const VIEW: [number, number] = [0, Math.ceil(Math.sqrt(C.max + (B.max / 2) ** 2))]
const PARABOLA_X = toFlat(linspace(-20, 10, 301))
/** Palette slots of the four pieces: the square x², the two strips x · (b/2), and the missing corner (b/2)². */
const SLOT = { square: 0, stripA: 1, stripB: 2, corner: 4 } as const
const snap = (v: number, r: { min: number; max: number; step: number }) =>
  Math.min(Math.max(Math.round(v / r.step) * r.step, r.min), r.max)

type Piece = {
  name: string
  x0: number
  x1: number
  y0: number
  y1: number
  slot: number
  label: string
  dashed?: boolean
}

/**
 * The geometric solution of x² + bx = c.
 * Left: the square is partitioned into four pieces: the square x², two strips x · (b/2), and the dashed missing corner
 * (b/2)² that completes the square.
 * Right: the parabola y = x² + bx − c with its vertex handle and roots.
 */
export function SquareGeometry() {
  const { values: state, set } = useParams({ b: 10, c: 39 })
  const { b, c } = state
  const tk = useTokens()
  const col = useCallback((slot: number) => tk[`tab${slot}` as 'tab0'], [tk])
  const h = b / 2
  // A memo, so the React compiler can treat side as a stable value in the memos below.
  const side = useMemo(() => Math.sqrt(c + h * h), [c, h])
  const x = side - h

  const bVal = b
  const cVal = c
  const bHalf = formatNumber(h)
  const bHalfSq = formatNumber(h * h)
  const totalArea = formatNumber(cVal + h * h)
  const sideStr = formatNumber(side)
  const xStr = formatNumber(x)
  const rootNeg = formatNumber(-h - side)

  const pieces = useMemo(
    (): Piece[] => [
      { name: 'square x²', x0: 0, x1: x, y0: 0, y1: x, slot: SLOT.square, label: `x² = ${formatNumber(x * x)}` },
      {
        name: 'strip x · (b/2)',
        x0: x,
        x1: side,
        y0: 0,
        y1: x,
        slot: SLOT.stripA,
        label: `x · (b/2) = ${formatNumber(x * h)}`,
      },
      {
        name: 'strip (b/2) · x',
        x0: 0,
        x1: x,
        y0: x,
        y1: side,
        slot: SLOT.stripB,
        label: `(b/2) · x = ${formatNumber(h * x)}`,
      },
      {
        name: 'missing corner (b/2)²',
        x0: x,
        x1: side,
        y0: x,
        y1: side,
        slot: SLOT.corner,
        label: `(b/2)² = +${bHalfSq}`,
        dashed: true,
      },
    ],
    [x, side, h, bHalfSq],
  )
  const curve = useMemo(() => {
    const roots = [x, -h - side]
    return { x: PARABOLA_X, y: PARABOLA_X.map((t) => t * t + bVal * t - cVal), roots }
  }, [bVal, cVal, h, side, x])

  // The vertex (−b/2, −c − b²/4) is a location on the chart, so dragging it sets b and c: b = −2vₓ, c = −v_y − vₓ².

  const polySignB = bVal >= 0 ? `+ ${formatNumber(bVal)}x` : `- ${formatNumber(Math.abs(bVal))}x`
  const polySignC = cVal >= 0 ? `- ${formatNumber(cVal)}` : `+ ${formatNumber(Math.abs(cVal))}`
  const polyTex = String.raw`y = x^2 ${polySignB} ${polySignC}`
  const vertexTex = String.raw`\text{Vertex: } (${formatNumber(-h)}, ${formatNumber(-cVal - h * h)}) \quad \text{Roots: } x = ${xStr}, \; ${rootNeg}`

  const buildSquare = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          polygons(
            pieces.map((p) => ({
              name: p.name,
              points: [
                [p.x0, p.y0],
                [p.x1, p.y0],
                [p.x1, p.y1],
                [p.x0, p.y1],
              ] as [number, number][],
              colour: col(p.slot),
              opacity: 0.2,
              dash: p.dashed ? ('dashed' as const) : ('solid' as const),
            })),
          ),
          points(
            pieces.map((p) => ({
              x: [(p.x0 + p.x1) / 2],
              y: [(p.y0 + p.y1) / 2],
              labels: [p.label],
              labelPosition: 'inside' as const,
              labelColour: col(p.slot),
              symbol: 'none',
            })),
          ),
        ],
        {
          figure: fig,
          aspect: 'equal',
          legend: true,
          x: { label: 'x', limits: VIEW },
          y: { label: 'y', limits: VIEW },
        },
      ),
    [pieces, col],
  )
  const buildParabola = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([{ name: 'Parabola', x: curve.x, y: curve.y, colour: col(SLOT.square) }]),
          points([{ name: 'Roots', x: curve.roots, y: [0, 0], colour: tk.fg, size: 10 }]),
          points([{ x: [-h], y: [-cVal - h * h], labels: ['vertex'], symbol: 'none', labelOffset: [6, -10] }]),
        ],
        { figure: fig, x: { label: 'x', limits: [-20, 10] }, y: { label: 'y', limits: [-80, 40] } },
      ),
    [curve, h, cVal, col, tk],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Completing the square, as a construction"
      caption="Solve $x^2 + bx = c$. Left: the square of side $x$ and two strips of width $b/2$ form an L-shaped gnomon of area $c$. The gnomon is a square of side $x + b/2$ missing its dashed corner of area $(b/2)^2$. Adding that corner to both sides gives $(x + b/2)^2 = c + (b/2)^2$, so the side of the completed square is known, and $x$ is that side minus $b/2$. Right: the parabola $x^2 + bx - c$ crosses zero at the same $x$, and at a negative root that has no geometric meaning. Drag the amber vertex, or use the sliders."
      controls={
        <>
          <NumberField label="b" value={b} onChange={(v) => set({ b: v })} {...B} />
          <NumberField label="c (area of the gnomon)" value={c} onChange={(v) => set({ c: v })} {...C} />
        </>
      }
      readouts={[
        { label: 'gnomon area c', value: formatNumber(c) },
        { label: 'missing corner (b/2)²', value: formatNumber(h * h) },
        { label: 'completed square c + (b/2)²', value: formatNumber(c + h * h) },
        { label: 'its side x + b/2', value: formatNumber(side) },
        { label: 'x', value: formatNumber(x) },
      ]}
    >
      <div className="space-y-2.5 py-1 text-xs sm:text-sm">
        <div className="flex flex-wrap items-center gap-x-3 gap-y-1">
          <span className="text-[11px] font-semibold tracking-wider text-muted-foreground uppercase">
            1. Equation &amp; Gnomon:
          </span>
          <Tex>
            {String.raw`\textcolor{${col(SLOT.square)}}{x^2} + \textcolor{${col(SLOT.stripA)}}{x \cdot ${bHalf}} + \textcolor{${col(SLOT.stripB)}}{${bHalf} \cdot x} = ${formatNumber(cVal)} \quad \Longleftrightarrow \quad x^2 + ${formatNumber(bVal)}x = ${formatNumber(cVal)}`}
          </Tex>
        </div>
        <div className="flex flex-wrap items-center gap-x-3 gap-y-1">
          <span className="text-[11px] font-semibold tracking-wider text-muted-foreground uppercase">
            2. Complete the square:
          </span>
          <Tex>
            {String.raw`\textcolor{${col(SLOT.square)}}{x^2} + \textcolor{${col(SLOT.stripA)}}{${bHalf}x} + \textcolor{${col(SLOT.stripB)}}{${bHalf}x} + \textcolor{${col(SLOT.corner)}}{${bHalfSq}} = ${formatNumber(cVal)} + \textcolor{${col(SLOT.corner)}}{${bHalfSq}} = \mathbf{${totalArea}}`}
          </Tex>
        </div>
        <div className="flex flex-wrap items-center gap-x-3 gap-y-1">
          <span className="text-[11px] font-semibold tracking-wider text-muted-foreground uppercase">
            3. Factor into a single square:
          </span>
          <Tex>
            {String.raw`\left(x + \textcolor{${col(SLOT.corner)}}{${bHalf}}\right)^2 = \mathbf{${totalArea}} = \left(${sideStr}\right)^2`}
          </Tex>
        </div>
        <div className="flex flex-wrap items-center gap-x-3 gap-y-1">
          <span className="text-[11px] font-semibold tracking-wider text-muted-foreground uppercase">
            4. Geometric solution:
          </span>
          <Tex>
            {String.raw`x + ${bHalf} = ${sideStr} \quad \Longrightarrow \quad \mathbf{x = ${sideStr} - ${bHalf} = ${xStr}} \quad \left(\text{algebraic root: } x = ${rootNeg}\right)`}
          </Tex>
        </div>
      </div>
      <div className="grid gap-6 md:grid-cols-2">
        <div className="min-w-0 space-y-2">
          <div className="rounded-md bg-muted/30 px-3 py-1.5 text-center">
            <div className="text-xs font-medium sm:text-sm">
              <Tex>{String.raw`\text{Completed square: } (x + ${bHalf})^2 = ${totalArea}`}</Tex>
            </div>
            <div className="text-[11px] text-muted-foreground">
              <Tex>{String.raw`\text{Side } = ${sideStr}, \quad \mathbf{x = ${xStr}}`}</Tex>
            </div>
          </div>
          <ResponsiveChart square build={buildSquare} />
        </div>
        <div className="min-w-0 space-y-2">
          <div className="rounded-md bg-muted/30 px-3 py-1.5 text-center">
            <div className="text-xs font-medium sm:text-sm">
              <Tex>{polyTex}</Tex>
            </div>
            <div className="text-[11px] text-muted-foreground">
              <Tex>{vertexTex}</Tex>
            </div>
          </div>
          <ResponsiveChart
            aspect={0.95}
            build={buildParabola}
            overlay={
              <DraggablePoints
                points={[[-h, -cVal - h * h]]}
                onChange={([[vx, vy]]) => set({ b: snap(-2 * vx, B), c: snap(-vy - vx * vx, C) })}
                colour={tk.tab3}
                labels={['vertex']}
              />
            }
          />
        </div>
      </div>
    </FigureFrame>
  )
}
