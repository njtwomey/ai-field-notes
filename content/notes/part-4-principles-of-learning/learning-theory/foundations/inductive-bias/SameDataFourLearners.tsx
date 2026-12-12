import { useCallback, useMemo } from 'react'
import { kNeighboursRegressor } from 'omai-engine/learn'
import { lstsq } from 'omai-engine/numerics/linalg'
import { polyvander } from 'omai-engine/numerics/polynomial'
import { Generator, keyFromPath } from 'omai-engine/random'
import { add, linspace, matmul, mul, sin, toFlat } from 'omai-engine/tensor'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'

/** Least squares on the monomials 1, x, …, x^degree (minimum-norm when underdetermined), or k-nearest-neighbour regression. */
type ResampledModel = { kind: 'polynomial'; degree: number } | { kind: 'knn'; k: number }

const GRID = toFlat(linspace(-1, 1, 401))
const GRID_ROWS = GRID.map((v) => [v])
const LEARNERS: { name: string; model: ResampledModel }[] = [
  { name: 'straight line (least squares)', model: { kind: 'polynomial', degree: 1 } },
  { name: 'cubic (least squares)', model: { kind: 'polynomial', degree: 3 } },
  { name: 'degree 20, minimum norm', model: { kind: 'polynomial', degree: 20 } },
  { name: '1-nearest neighbour', model: { kind: 'knn', k: 1 } },
]
const TRUTH = toFlat(sin(mul(GRID, Math.PI)))
const LIMIT = 2.5

/** m pairs with x uniform on [−1, 1] and y = sin(πx) + ε, ε ~ N(0, noise²). */
function drawTrainingSet(seed: number, m: number, noise: number) {
  const g = new Generator(keyFromPath(0, 'inductive-bias', seed))
  const x = g.uniform([m], -1, 1)
  const y = add(sin(mul(x, Math.PI)), g.normal([m], 0, noise))
  return { x: toFlat(x), y: toFlat(y) }
}

/** The model's fit to (x, y), predicted on GRID; the polynomial is lstsq's minimum-norm solution when underdetermined. */
function fitAndPredict(model: ResampledModel, x: number[], y: number[]): number[] {
  if (model.kind === 'knn') {
    const knn = kNeighboursRegressor({ nNeighbors: Math.min(model.k, x.length) }).fit({ x: x.map((v) => [v]), y })
    return toFlat(knn.predict(GRID_ROWS))
  }
  const w = lstsq(polyvander(x, model.degree), y)
  return toFlat(matmul(polyvander(GRID, model.degree), w))
}

/**
 * Four learners fitted to the same training points. Where there are data they roughly agree; between and beyond the
 * points each fills the gaps according to its own assumptions.
 */
export function SameDataFourLearners() {
  const t = useTokens()
  const { values, set } = useParams({ m: 8, noise: 0.15, seed: 3 })
  const data = useMemo(
    () => drawTrainingSet(values.seed, values.m, values.noise),
    [values.m, values.noise, values.seed],
  )
  const fits = useMemo(
    () =>
      LEARNERS.map(({ name, model }) => ({
        name,
        y: fitAndPredict(model, data.x, data.y).map((v) => Math.max(-LIMIT, Math.min(LIMIT, v))),
      })),
    [data],
  )
  const build = useCallback(
    (fig: Figure) => {
      const slots = [t.tab0, t.tab1, t.tab2, t.tab3]
      return cartesian(
        [
          lines([
            { name: 'sin(πx)', x: GRID, y: TRUTH, colour: t.muted, width: 1, opacity: 0.7, dash: 'dashed' },
            ...fits.map((f, i) => ({ name: f.name, x: GRID, y: f.y, colour: slots[i], width: 2 })),
          ]),
          points([{ name: 'training points', x: data.x, y: data.y, colour: t.fg, size: 7, symbol: 'diamond' }]),
        ],
        { figure: fig, x: { label: 'x', limits: [-1, 1] }, y: { label: 'y', limits: [-LIMIT, LIMIT] } },
      )
    },
    [fits, data, t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="The same data, four inductive biases"
      caption="Training points (ink) drawn from y = sin(πx) + σε with x uniform on [−1, 1]; the dashed curve is sin(πx), which the learners never see. Each learner returns the hypothesis its bias prefers given the points: the least-squares line, the least-squares cubic, the smallest-norm polynomial of degree 20 that passes through every point, and the step function that copies the label of the nearest training point. The last two both have zero training error and still disagree everywhere between the points. With few points the choice of bias decides the prediction; with 20 points the cubic and the nearest-neighbour rule track the sine, the line still cannot, and the degree-20 interpolant still swings between the points. Predictions are clipped to [−2.5, 2.5]."
      controls={
        <>
          <NumberField
            label="training points m"
            value={values.m}
            onChange={(v) => set({ m: v })}
            min={3}
            max={20}
            integer
            ladder={[5, 8, 20]}
          />
          <NumberField
            label="noise σ"
            value={values.noise}
            onChange={(v) => set({ noise: v })}
            min={0}
            max={0.6}
            step={0.05}
          />
          <NumberField
            label="seed"
            value={values.seed}
            onChange={(v) => set({ seed: v })}
            min={0}
            max={999}
            integer
            slider={false}
          />
        </>
      }
    >
      <ResponsiveChart aspect={720 / 360} narrowAspect={1.2} build={build} />
    </FigureFrame>
  )
}
