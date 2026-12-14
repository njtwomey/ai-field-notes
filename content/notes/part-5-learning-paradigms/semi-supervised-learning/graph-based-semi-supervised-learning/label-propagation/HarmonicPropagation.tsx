import { useCallback, useMemo } from 'react'
import { cartesian, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { cdist } from 'omai-engine/numerics/geometry'
import { solve } from 'omai-engine/numerics/linalg'
import { Generator, keyFromPath } from 'omai-engine/random'
import { add, argmin, exp, eye, item, matmul, mul, sub, sum, take, tensor, toFlat } from 'omai-engine/tensor'

const PER_CLASS = 150
const NOISE = 0.1
const X_RANGE: [number, number] = [-1.5, 2.5]
const Y_RANGE: [number, number] = [-1, 1.5]

/** Two interleaved half-circles ("two moons"). */
function moons(seed: number) {
  const g = new Generator(keyFromPath(0, seed))
  const x: number[] = []
  const y: number[] = []
  const label: number[] = []
  for (let c = 0; c < 2; c++) {
    for (let i = 0; i < PER_CLASS; i++) {
      const t = Math.PI * item(g.uniform([]))
      x.push((c === 0 ? Math.cos(t) : 1 - Math.cos(t)) + NOISE * item(g.normal([])))
      y.push((c === 0 ? Math.sin(t) : 0.5 - Math.sin(t)) + NOISE * item(g.normal([])))
      label.push(c)
    }
  }
  return { x, y, label }
}

/**
 * The harmonic solution of Zhu, Ghahramani and Lafferty on a Gaussian-weighted graph: each unlabelled point's score is
 * the weighted average of its neighbours' scores, with labelled points clamped to 0 or 1.
 */
export function HarmonicPropagation() {
  const { values: state, set } = useParams({ perClass: 2, sigma: 0.15, seed: 4 })
  const t = useTokens()

  const data = useMemo(() => moons(state.seed), [state.seed])
  const labelsPerClass = state.perClass
  const width = state.sigma

  const r = useMemo(() => {
    const n = data.x.length
    // The first perClass points of each class are labelled; points are generated in random positions, so this is a
    // random choice.
    const labelled = new Set<number>()
    for (let c = 0; c < 2; c++) for (let i = 0; i < labelsPerClass; i++) labelled.add(c * PER_CLASS + i)
    const L = [...labelled]
    const U = data.x.map((_, i) => i).filter((i) => !labelled.has(i))
    const rows = tensor(data.x.map((x, i) => [x, data.y[i]]))
    // Gaussian weights exp(−d²/2σ²) on every pair, no self-loops.
    const W = mul(exp(mul(cdist(rows, rows, 'sqeuclidean'), -1 / (2 * width ** 2))), sub(1, eye(n)))
    const u = tensor(U, { dtype: 'int32' })
    const l = tensor(L, { dtype: 'int32' })
    // (D_UU − W_UU) f_U = W_UL f_L. A tiny ridge ties isolated points to the neutral score 0.5.
    const eps = 1e-8
    const fromU = take(W, u, 0)
    const A = add(sub(mul(eye(U.length), take(sum(W, 1), u, 0)), take(fromU, u, 1)), mul(eye(U.length), eps))
    const b = add(matmul(take(fromU, l, 1), tensor(L.map((i) => data.label[i]))), 0.5 * eps)
    const fU = toFlat(solve(A, b))
    const f = new Array<number>(n).fill(0)
    L.forEach((i) => (f[i] = data.label[i]))
    U.forEach((i, a) => (f[i] = fU[a]))
    const pred = f.map((v) => (v > 0.5 ? 1 : 0))
    const accuracy = U.filter((i) => pred[i] === data.label[i]).length / U.length
    // Supervised baseline: 1-nearest neighbour among the labelled points only.
    const nearest = toFlat(argmin(cdist(take(rows, u, 0), take(rows, l, 0), 'sqeuclidean'), 1))
    const nn = U.filter((i, a) => data.label[L[nearest[a]]] === data.label[i]).length / U.length
    return { L, U, pred, accuracy, nn, undecided: U.filter((i) => Math.abs(f[i] - 0.5) < 1e-3).length }
  }, [data, labelsPerClass, width])

  const axes = { x: { label: '$x_1$', limits: X_RANGE }, y: { label: '$x_2$', limits: Y_RANGE } }
  const buildBefore = useCallback(
    (fig: Figure) => {
      const lab = [0, 1].map((c) => r.L.filter((i) => data.label[i] === c))
      return cartesian(
        [
          points([
            {
              name: 'unlabelled',
              x: r.U.map((i) => data.x[i]),
              y: r.U.map((i) => data.y[i]),
              colour: t.muted,
              size: 5,
            },
            ...lab.map((rows, c) => ({
              name: `class ${c}`,
              x: rows.map((i) => data.x[i]),
              y: rows.map((i) => data.y[i]),
              colour: c === 0 ? t.tab0 : t.tab1,
              size: 9,
            })),
          ]),
        ],
        { figure: fig, ...axes },
      )
    },
    [r, data, t],
  )
  const buildAfter = useCallback(
    (fig: Figure) => {
      const pred = [0, 1].map((c) => data.x.map((_, i) => i).filter((i) => r.pred[i] === c))
      return cartesian(
        [
          points([
            ...pred.map((rows, c) => ({
              name: `predicted ${c}`,
              x: rows.map((i) => data.x[i]),
              y: rows.map((i) => data.y[i]),
              colour: c === 0 ? t.tab0 : t.tab1,
              size: 5,
            })),
            {
              name: 'labelled',
              x: r.L.map((i) => data.x[i]),
              y: r.L.map((i) => data.y[i]),
              colour: t.fg,
              size: 10,
              symbol: 'diamond',
            },
          ]),
        ],
        { figure: fig, ...axes },
      )
    },
    [r, data, t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Label propagation on two moons"
      caption="Three hundred points on two interleaved half-circles, of which only a few per class are labelled (left). The graph joins every pair of points at distance $d$ with weight $\exp(-d^2 / 2\sigma^2)$. The harmonic solution gives each unlabelled point the weighted average score of its neighbours, so labels flow along the dense moons rather than across the gap (right; diamonds are the labelled points). A supervised 1-nearest-neighbour rule using only the labelled points cuts straight across the moons. Too large a $\sigma$ joins the moons and labels leak across; too small a $\sigma$ disconnects the graph and leaves points undecided."
      controls={
        <>
          <NumberField
            label="labelled points per class"
            value={state.perClass}
            onChange={(v) => set({ perClass: v })}
            min={1}
            max={10}
            step={1}
            integer
          />
          <NumberField
            label="kernel width $\sigma$"
            value={state.sigma}
            onChange={(v) => set({ sigma: v })}
            min={0.01}
            max={1}
            step={0.01}
          />
          <NumberField
            label="data seed"
            value={state.seed}
            onChange={(v) => set({ seed: v })}
            min={1}
            max={20}
            step={1}
            integer
          />
        </>
      }
      readouts={[
        { label: 'propagation accuracy', value: formatNumber(r.accuracy) },
        { label: '1-NN on labels only', value: formatNumber(r.nn) },
        { label: 'undecided points', value: String(r.undecided) },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" aspect={360 / 320} build={buildBefore} />
        <ResponsiveChart className="min-w-0" aspect={360 / 320} build={buildAfter} />
      </div>
    </FigureFrame>
  )
}
