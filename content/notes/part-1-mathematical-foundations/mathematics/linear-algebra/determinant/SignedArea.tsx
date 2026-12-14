import { useCallback, useMemo } from 'react'
import { cartesian, lines, points, vectorField } from 'omai-render/charts'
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
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'

type Vec = [number, number]
const R = 3
const ENTRY = { min: -2.5, max: 2.5, step: 0.05 }
const keep = chain(onGrid(0.05), inBox([-2.5, 2.5], [-2.5, 2.5]))

/** An asymmetric letter F inside the unit square, so that a reflection shows as a mirrored letter. */
const F: Vec[] = [
  [0.2, 0.1],
  [0.2, 0.9],
  [0.75, 0.9],
  [0.75, 0.75],
  [0.35, 0.75],
  [0.35, 0.55],
  [0.65, 0.55],
  [0.65, 0.4],
  [0.35, 0.4],
  [0.35, 0.1],
  [0.2, 0.1],
]

/** The unit square under a 2 × 2 matrix: its area scales by |det A| and its orientation flips when det A < 0. */
export function SignedArea() {
  const { values: state, set } = useParams({ a: 1.5, b: 0.5, c: 0.25, d: 1.25 })
  const tk = useTokens()
  const [a, b, c, d] = [state.a, state.b, state.c, state.d]

  const r = useMemo(() => {
    const map = (p: Vec): Vec => [a * p[0] + b * p[1], c * p[0] + d * p[1]]
    const square: Vec[] = [
      [0, 0],
      [1, 0],
      [1, 1],
      [0, 1],
      [0, 0],
    ]
    const image = square.map(map)
    const letter = F.map(map)
    const curves = [
      {
        name: 'unit square',
        x: square.map((p) => p[0]),
        y: square.map((p) => p[1]),
        colour: tk.tab0,
        dash: 'dashed' as const,
      },
      { name: 'image of the square', x: image.map((p) => p[0]), y: image.map((p) => p[1]), colour: tk.tab1 },
      { name: 'image of the letter F', x: letter.map((p) => p[0]), y: letter.map((p) => p[1]), colour: tk.tab2 },
    ]
    return { det: a * d - b * c, curves }
  }, [a, b, c, d, tk])

  // The columns of A are the images of e₁ and e₂, the two sides of the parallelogram.
  const orientation = Math.abs(r.det) < 1e-9 ? 'collapsed' : r.det > 0 ? 'kept' : 'reversed'

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines(r.curves),
          vectorField(
            [
              { from: [0, 0], to: [a, c], magnitude: 1 },
              { from: [0, 0], to: [b, d], magnitude: 1 },
            ],
            { colour: tk.fg, head: 10, width: 2 },
          ),
          points([{ x: [a, b], y: [c, d], labels: ['A e₁', 'A e₂'], symbol: 'none', labelOffset: [6, -10] }]),
        ],
        { figure: fig, aspect: 'equal', x: { label: 'x₁', limits: [-R, R] }, y: { label: 'x₂', limits: [-R, R] } },
      ),
    [r, a, b, c, d, tk],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Area and orientation"
      caption="The matrix $A = [[a, b], [c, d]]$ sends the dashed unit square to the solid parallelogram, whose sides are the columns $Ae_1$ and $Ae_2$. Drag their tips. The area of the parallelogram is $|\det A|$. Swing $Ae_2$ past the line through $Ae_1$ and the determinant changes sign: the letter F comes out mirrored. With the two columns on one line the square collapses to a segment and $\det A = 0$."
      controls={
        <>
          <NumberField label="a" value={a} onChange={(v) => set({ a: v })} {...ENTRY} />
          <NumberField label="b" value={b} onChange={(v) => set({ b: v })} {...ENTRY} />
          <NumberField label="c" value={c} onChange={(v) => set({ c: v })} {...ENTRY} />
          <NumberField label="d" value={d} onChange={(v) => set({ d: v })} {...ENTRY} />
        </>
      }
      readouts={[
        { label: 'det A = ad − bc', value: formatNumber(r.det) },
        { label: 'area', value: formatNumber(Math.abs(r.det)) },
        { label: 'orientation', value: orientation },
      ]}
    >
      {/* Equal-aspect charts take their height from their width; keep square plots a readable size. */}
      <div className="mx-auto w-full max-w-lg">
        <ResponsiveChart
          square
          build={build}
          overlay={
            <DraggablePoints
              points={[
                [a, c],
                [b, d],
              ]}
              onChange={([e1, e2]) => set({ a: e1[0], c: e1[1], b: e2[0], d: e2[1] })}
              constrain={keep}
              colour={tk.tab3}
              labels={['A e₁', 'A e₂']}
            />
          }
        />
      </div>
    </FigureFrame>
  )
}
