import { useCallback, useMemo } from 'react'
import type { Point2 } from 'omai-engine/numerics/geometry'
import { eig, eigh } from 'omai-engine/numerics/linalg'
import { matmul, toArray, toFlat } from 'omai-engine/tensor'
import { cartesian, type Curve, lines, points } from 'omai-render/charts'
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

type Vec2 = [number, number]
type Mat2 = [Vec2, Vec2]
type Eigen2 = { kind: 'real'; values: Vec2; vectors: [Vec2, Vec2] } | { kind: 'complex'; re: number; im: number }

/**
 * The eigenvalues of a 2 × 2 matrix, the larger first, with unit eigenvectors when they are real, or the complex pair
 * re ± i·im. A symmetric matrix goes through `eigh`, whose eigenvectors stay orthogonal at a repeated eigenvalue (a
 * multiple of the identity keeps the coordinate axes); a general one through `eig`.
 */
function eigen2(m: Mat2): Eigen2 {
  let re: number[]
  let v: number[][]
  if (m[0][1] === m[1][0]) {
    const { eigenvalues, eigenvectors } = eigh(m)
    re = toFlat(eigenvalues)
    v = toArray(eigenvectors) as number[][]
  } else {
    const { values, vectors } = eig(m)
    re = toFlat(values.re)
    const im = toFlat(values.im)
    if (im[0] !== 0 || im[1] !== 0) return { kind: 'complex', re: re[0], im: Math.abs(im[0]) }
    v = toArray(vectors.re) as number[][]
  }
  // Larger eigenvalue first; the sort is stable, so equal eigenvalues keep the engine's column order.
  const pairs = [0, 1].map((j) => ({ value: re[j], vector: [v[0][j], v[1][j]] as Vec2 }))
  pairs.sort((p, q) => q.value - p.value)
  return { kind: 'real', values: [pairs[0].value, pairs[1].value], vectors: [pairs[0].vector, pairs[1].vector] }
}

const R = 4
const ENTRY = { min: -1.5, max: 1.5, step: 0.05 }
const keep = chain(onGrid(0.1), inBox([-R, R], [-R, R]))

/** Repeated multiplication x, Ax, A²x, … drifts toward the eigenvector with the largest |λ|. */
export function MatrixPowers() {
  const { values: state, set } = useParams({ a: 1.1, b: 0.3, c: 0.2, d: 0.6, k: 8, x1: -1.5, x2: 2.5 })
  const t = useTokens()
  const x: Vec2 = useMemo(() => [state.x1, state.x2], [state.x1, state.x2])

  const A: Mat2 = useMemo(
    () => [
      [state.a, state.b],
      [state.c, state.d],
    ],
    [state.a, state.b, state.c, state.d],
  )

  const r = useMemo(() => {
    const path: Vec2[] = [x]
    for (let i = 0; i < state.k; i++) path.push(toFlat(matmul(A, path[path.length - 1])) as Vec2)
    const eig = eigen2(A)
    const curves: Curve[] = []
    if (eig.kind === 'real') {
      eig.vectors.forEach((v, i) =>
        curves.push({
          name: `eigenvector ${i + 1} direction`,
          x: [-2 * R * v[0], 2 * R * v[0]],
          y: [-2 * R * v[1], 2 * R * v[1]],
          colour: [t.tab0, t.tab1][i],
          dash: 'dashed',
        }),
      )
    }
    curves.push({ name: 'x, Ax, A²x, …', x: path.map((p) => p[0]), y: path.map((p) => p[1]), colour: t.tab2 })
    return { path, eig, curves }
  }, [A, x, state.k, t])

  const last = r.path[state.k]
  const eigText =
    r.eig.kind === 'real'
      ? `${formatNumber(r.eig.values[0])}, ${formatNumber(r.eig.values[1])}`
      : `${formatNumber(r.eig.re)} ± ${formatNumber(r.eig.im)}i`

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines(r.curves),
          points([
            { name: 'iterates', x: r.path.map((p) => p[0]), y: r.path.map((p) => p[1]), colour: t.tab2 },
            { name: 'Aᵏx', x: [last[0]], y: [last[1]], colour: t.fg, size: 11 },
          ]),
        ],
        { figure: fig, aspect: 'equal', x: { label: 'x₁', limits: [-R, R] }, y: { label: 'x₂', limits: [-R, R] } },
      ),
    [r, last, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Powers of a matrix follow its eigenvectors"
      controls={
        <>
          <NumberField label="a" value={state.a} onChange={(a) => set({ a })} {...ENTRY} />
          <NumberField label="b" value={state.b} onChange={(b) => set({ b })} {...ENTRY} />
          <NumberField label="c" value={state.c} onChange={(c) => set({ c })} {...ENTRY} />
          <NumberField label="d" value={state.d} onChange={(d) => set({ d })} {...ENTRY} />
          <NumberField label="power k" value={state.k} onChange={(k) => set({ k })} min={1} max={20} step={1} integer />
        </>
      }
      caption="Set the entries of $A = [[a, b], [c, d]]$ and drag the starting point $x$. The path joins $x, Ax, A^2x, \dots$ up to $A^kx$. Write $x$ in the eigenbasis: each application multiplies the coordinate along eigenvector $i$ by $\lambda_i$, so the component with the largest $|\lambda|$ takes over and the path turns towards that direction. Eigenvalues above 1 in size push the path out; below 1 pull it in. Complex eigenvalues have no real eigen-directions, and the path spirals."
      readouts={[
        { label: 'eigenvalues', value: eigText },
        { label: 'Aᵏx', value: `(${formatNumber(last[0])}, ${formatNumber(last[1])})` },
        { label: '‖Aᵏx‖', value: formatNumber(Math.hypot(...last)) },
      ]}
    >
      <div className="mx-auto w-full max-w-lg">
        <ResponsiveChart
          square
          build={build}
          overlay={
            <DraggablePoints
              points={[x as Point2]}
              onChange={([p]) => set({ x1: p[0], x2: p[1] })}
              constrain={keep}
              colour={t.tab2}
              labels={['x']}
            />
          }
        />
      </div>
    </FigureFrame>
  )
}
