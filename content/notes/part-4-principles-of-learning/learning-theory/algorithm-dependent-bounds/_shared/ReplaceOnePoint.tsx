import { useCallback, useMemo } from 'react'
import { kNeighboursRegressor } from 'omai-engine/learn'
import { linearModel } from 'omai-engine/linear'
import { polyfit, polyval, polyvander } from 'omai-engine/numerics/polynomial'
import { Generator, keyFromPath } from 'omai-engine/random'
import { add, linspace, mul, sin, toFlat } from 'omai-engine/tensor'
import { cartesian, lines, points } from 'omai-render/charts'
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
  Select,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'

type LearnerName = 'least-squares' | 'ridge' | 'one-nn' | 'nine-nn'

const LEARNERS: { value: LearnerName; label: string }[] = [
  { value: 'least-squares', label: 'least squares, degree 9' },
  { value: 'ridge', label: 'ridge, degree 9' },
  { value: 'one-nn', label: '1-nearest neighbour' },
  { value: 'nine-nn', label: '9-nearest neighbours' },
]
/** Least squares on the monomials 1, x, …, x^degree (ridge-penalised when `ridge` > 0), or k-nearest-neighbour regression. */
type ResampledModel = { kind: 'polynomial'; degree: number; ridge?: number } | { kind: 'knn'; k: number }

const GRID = toFlat(linspace(-1, 1, 301))
const GRID_ROWS = GRID.map((v) => [v])
const LIMIT = 2.5
const NOISE = 0.25

/** m pairs with x uniform on [−1, 1] and y = sin(πx) + ε, ε ~ N(0, noise²). */
function drawTrainingSet(seed: number, m: number, noise: number) {
  const g = new Generator(keyFromPath(0, 'algorithmic-stability/replace', seed))
  const x = g.uniform([m], -1, 1)
  const y = add(sin(mul(x, Math.PI)), g.normal([m], 0, noise))
  return { x: Float64Array.from(x.data), y: Float64Array.from(toFlat(y)) }
}

/**
 * The model's fit to (x, y), predicted on GRID. Ridge penalises every coefficient, ‖y − Φw‖² + λ‖w‖², which is omai's
 * per-sample penalty alpha = λ/m.
 */
function fitAndPredict(model: ResampledModel, x: Float64Array, y: Float64Array): number[] {
  const xs = Array.from(x)
  const ys = Array.from(y)
  if (model.kind === 'knn') {
    const knn = kNeighboursRegressor({ nNeighbors: Math.min(model.k, xs.length) }).fit({ x: xs.map((v) => [v]), y: ys })
    return toFlat(knn.predict(GRID_ROWS))
  }
  if (!model.ridge) return toFlat(polyval(GRID, polyfit(xs, ys, model.degree)))
  const ridge = linearModel({ family: 'gaussian', fitIntercept: false, alpha: model.ridge / xs.length })
  return toFlat(ridge.fit({ x: polyvander(xs, model.degree), y: ys }).predict(polyvander(GRID, model.degree)))
}

function modelOf(learner: LearnerName, lambda: number): ResampledModel {
  if (learner === 'least-squares') return { kind: 'polynomial', degree: 9 }
  if (learner === 'ridge') return { kind: 'polynomial', degree: 9, ridge: lambda }
  return { kind: 'knn', k: learner === 'one-nn' ? 1 : 9 }
}

const clip = (a: ArrayLike<number>) => Array.from(a, (v) => Math.max(-LIMIT, Math.min(LIMIT, v)))

const HANDLE = chain(onGrid(0.01), inBox([-1, 1], [-LIMIT, LIMIT]))

/**
 * Replace-one stability made visible. A learner is fitted to a sample S and to the sample S⁽¹⁾ in which the first
 * point is replaced by a point the reader drags. The vertical distance between the two fits is the change that
 * uniform stability bounds.
 */
export function ReplaceOnePoint({ learner = 'least-squares' }: { learner?: LearnerName }) {
  const t = useTokens()
  const { values, set } = useParams({
    learner: learner as LearnerName,
    lambda: 0.1,
    m: 20,
    zx: 0.55,
    zy: -1.6,
    seed: 4,
  })
  const data = useMemo(() => drawTrainingSet(values.seed, values.m, NOISE), [values.m, values.seed])
  const replaced = useMemo(() => {
    const x = Float64Array.from(data.x)
    const y = Float64Array.from(data.y)
    x[0] = values.zx
    y[0] = values.zy
    return { x, y }
  }, [data, values.zx, values.zy])
  const model = useMemo(() => modelOf(values.learner, values.lambda), [values.learner, values.lambda])
  const before = useMemo(() => fitAndPredict(model, data.x, data.y), [data, model])
  const after = useMemo(() => fitAndPredict(model, replaced.x, replaced.y), [replaced, model])
  // The largest vertical gap between the two fits over the plotted grid, for the readout.
  let largest = 0
  for (let j = 0; j < GRID.length; j++) largest = Math.max(largest, Math.abs(after[j] - before[j]))

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'fit to $S$', x: GRID, y: clip(before), colour: t.muted, width: 1, opacity: 0.7, dash: 'dashed' },
            { name: 'fit to $S^{(1)}$', x: GRID, y: clip(after), colour: t.tab0, width: 2 },
          ]),
          points([
            { name: 'shared training points', x: data.x.subarray(1), y: data.y.subarray(1), colour: t.tab1, size: 5 },
            { name: 'replaced point $z_1$', x: [data.x[0]], y: [data.y[0]], colour: t.muted, size: 8 },
            { name: "replacement $z_1'$", x: [values.zx], y: [values.zy], colour: t.fg, size: 9, symbol: 'diamond' },
          ]),
        ],
        { figure: fig, x: { label: '$x$', limits: [-1, 1] }, y: { label: '$y$', limits: [-LIMIT, LIMIT] } },
      ),
    [before, after, data, values.zx, values.zy, t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Replace one training point, refit, compare"
      controls={
        <>
          <Select label="learner" value={values.learner} options={LEARNERS} onChange={(v) => set({ learner: v })} />
          {values.learner === 'ridge' && (
            <NumberField
              label="ridge penalty $\lambda$"
              value={values.lambda}
              onChange={(v) => set({ lambda: v })}
              min={0.001}
              max={100}
              log
              ladder={[0.001, 0.01, 0.1, 1, 10]}
            />
          )}
          <NumberField
            label="training points $m$"
            value={values.m}
            onChange={(v) => set({ m: v })}
            min={10}
            max={200}
            integer
            ladder={[10, 20, 50, 200]}
          />
          <NumberField label="seed" value={values.seed} onChange={(v) => set({ seed: v })} min={0} max={999} integer />
        </>
      }
      readouts={[
        { label: 'largest change in prediction on [−1, 1]', value: formatNumber(Number(largest.toPrecision(3))) },
      ]}
      caption={`A sample $S$ of $m$ points drawn from $y = \\sin(\\pi x) + \\varepsilon$ with $x$ uniform on $[-1, 1]$ and noise standard deviation ${NOISE}. The orange points are shared by both samples. The grey point is the first training point $z_1$; drag the green point to choose its replacement $z_1'$, which gives the sample $S^{(1)}$. The grey dashed curve is the learner's fit to $S$ and the blue solid curve its fit to $S^{(1)}$. Uniform stability asks how far apart the two curves can be, over every sample, every replacement and every input. Least squares with a degree-9 polynomial swings across the whole interval when one point moves, and more so with few points. Ridge with a larger penalty $\\lambda$ (on the sum of squared residuals) moves less. The 1-nearest-neighbour rule changes only near the moved point, but there it changes by the full jump in the label; with 9 neighbours the jump is shared nine ways. Raising $m$ shrinks the change for least squares and ridge, because each point carries less weight; for the nearest-neighbour rules it shrinks the region that changes but not the size of the jump. The penalty $\\lambda$ multiplies $\\|w\\|^2$ against the sum of squared residuals, which is the per-example penalty $(\\lambda'/2)\\|w\\|^2$ with $\\lambda' = 2\\lambda/m$. Predictions are clipped to $[-${LIMIT}, ${LIMIT}]$.`}
    >
      <ResponsiveChart
        aspect={720 / 340}
        narrowAspect={1.2}
        build={build}
        overlay={
          <DraggablePoints
            points={[[values.zx, values.zy]]}
            constrain={HANDLE}
            colour={t.tab2}
            labels={['z₁′']}
            onChange={(p) => {
              const q = p[0]
              if (q) set({ zx: q[0], zy: q[1] })
            }}
          />
        }
      />
    </FigureFrame>
  )
}
