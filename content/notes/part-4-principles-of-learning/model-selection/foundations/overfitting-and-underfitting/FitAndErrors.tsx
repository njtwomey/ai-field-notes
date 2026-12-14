import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { DraggableLine, FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { lstsq } from 'omai-engine/numerics/linalg'
import { polyval, polyvander } from 'omai-engine/numerics/polynomial'
import { Generator, keyFromPath } from 'omai-engine/random'
import { add, item, linspace, mean, mul, sin, square, sub, toFlat } from 'omai-engine/tensor'

const MAX_DEGREE = 15
const DEGREES = Array.from({ length: MAX_DEGREE + 1 }, (_, d) => d)
const TEST_SIZE = 2000
const GRID = toFlat(linspace(-1, 1, 201))
const TRUTH = toFlat(sin(mul(GRID, Math.PI)))
const LOW = 1e-3
const HIGH = 1e3
const Y_LIMIT = 2.5

const fmt = (v: number) => (Number.isFinite(v) ? formatNumber(Number(v.toPrecision(3))) : '—')
const clip = (v: number, lo: number, hi: number) => Math.max(lo, Math.min(hi, v))

/** n pairs with x uniform on [−1, 1] and y = sin(πx) + σε, from the keys `[...path, 'x']` and `[...path, 'noise']`. */
function drawTrainingSet(path: readonly (string | number)[], n: number, noise: number) {
  const x = new Generator(keyFromPath(0, ...path, 'x')).uniform([n], -1, 1)
  const y = add(sin(mul(x, Math.PI)), new Generator(keyFromPath(0, ...path, 'noise')).normal([n], 0, noise))
  return { x: Float64Array.from(toFlat(x)), y: Float64Array.from(toFlat(y)) }
}

/**
 * Least squares on the monomials 1, x, …, x^degree fitted to (x, y), as a predictor: lstsq's minimum-norm solution when
 * there are more coefficients than points.
 */
function fitPolynomial(degree: number, x: Float64Array, y: Float64Array) {
  const w = lstsq(polyvander(x, degree), y)
  return (at: Float64Array) => toFlat(polyval(at, w))
}

/** The mean squared error of a predictor on a sample. */
const mse = (predict: (at: Float64Array) => number[], sample: { x: Float64Array; y: Float64Array }) =>
  item(mean(square(sub(sample.y, predict(sample.x)))))

const GRID_POINTS = Float64Array.from(GRID)

/**
 * One training set of n points from y = sin(πx) + σε, fitted by least-squares polynomials of every degree from 0 to 15.
 * Left: the data, the truth and the fit of the chosen degree. Right: each fit's training error and its test error on
 * 2000 fresh points from the same distribution, against the degree.
 */
export function FitAndErrors() {
  const t = useTokens()
  const { values: state, set } = useParams({ degree: 3, n: 20, noise: 0.3, seed: 5 })

  const train = useMemo(
    () => drawTrainingSet(['overfitting', 'train', state.seed], state.n, state.noise),
    [state.seed, state.n, state.noise],
  )
  const test = useMemo(
    () => drawTrainingSet(['overfitting', 'test', state.seed], TEST_SIZE, state.noise),
    [state.seed, state.noise],
  )
  const errors = useMemo(
    () =>
      DEGREES.map((degree) => {
        const predict = fitPolynomial(degree, train.x, train.y)
        return { train: mse(predict, train), test: mse(predict, test) }
      }),
    [train, test],
  )
  const fit = useMemo(
    () => fitPolynomial(state.degree, train.x, train.y)(GRID_POINTS).map((v) => clip(v, -Y_LIMIT - 1, Y_LIMIT + 1)),
    [train, state.degree],
  )

  const chosen = errors[state.degree]
  const noiseVariance = state.noise ** 2
  const buildFit = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          points([{ name: 'training points', x: train.x, y: train.y, colour: t.muted }]),
          lines([
            { name: 'true curve', x: GRID, y: TRUTH, colour: t.fg, dash: 'dashed' },
            { name: `degree-${state.degree} fit`, x: GRID, y: fit, colour: t.tab0 },
          ]),
        ],
        {
          figure: fig,
          title: `degree ${state.degree}`,
          x: { label: 'x', limits: [-1, 1] },
          y: { label: 'y', limits: [-Y_LIMIT, Y_LIMIT] },
        },
      ),
    [train, fit, state.degree, t],
  )
  const buildErrors = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name: 'noise σ²',
              x: [0, MAX_DEGREE],
              y: [noiseVariance, noiseVariance],
              colour: t.muted,
              dash: 'dashed',
              width: 1,
            },
            {
              name: 'training error',
              x: DEGREES,
              y: errors.map((e) => clip(e.train, LOW, HIGH)),
              colour: t.tab1,
              markers: true,
            },
            {
              name: 'test error',
              x: DEGREES,
              y: errors.map((e) => clip(e.test, LOW, HIGH)),
              colour: t.tab0,
              markers: true,
            },
          ]),
        ],
        {
          figure: fig,
          title: `n = ${state.n}`,
          x: { label: 'polynomial degree', limits: [0, MAX_DEGREE] },
          y: { label: 'mean squared error', scale: 'log', limits: [LOW, HIGH] },
        },
      ),
    [errors, noiseVariance, state.n, t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Underfitting, a good fit and overfitting"
      controls={
        <>
          <NumberField
            label="polynomial degree"
            value={state.degree}
            onChange={(x) => set({ degree: x })}
            min={0}
            max={MAX_DEGREE}
            integer
          />
          <NumberField
            label="training points n"
            value={state.n}
            onChange={(x) => set({ n: x })}
            min={5}
            max={200}
            integer
            ladder={[10, 20, 50, 100]}
          />
          <NumberField
            label="noise σ"
            value={state.noise}
            onChange={(x) => set({ noise: x })}
            min={0.05}
            max={1}
            step={0.05}
          />
          <NumberField
            label="seed"
            value={state.seed}
            onChange={(x) => set({ seed: x })}
            min={0}
            integer
            slider={false}
          />
        </>
      }
      readouts={[
        { label: 'training error', value: fmt(chosen.train) },
        { label: 'test error', value: fmt(chosen.test) },
        { label: 'test − training', value: fmt(chosen.test - chosen.train) },
        { label: 'noise σ²', value: fmt(noiseVariance) },
      ]}
      caption="One training set of $n$ points with $x$ uniform on $[-1, 1]$ and $y = \sin(\pi x) + \sigma\varepsilon$. Left: the data (grey), the true curve (ink dashed) and the least-squares polynomial of the chosen degree (blue). Right: for every degree, the fit's mean squared error on its own training points (orange) and on 2000 fresh test points from the same distribution (blue); the grey dashed line is the noise variance $\sigma^2$, the smallest test error any predictor can reach. Training error falls with every added degree. Test error falls while the fit gains the shape of the curve, then rises once the fit follows the noise and swings between and beyond the data. Drag the vertical line on the right chart to change the degree; change the seed to draw another training set. Errors are clipped to $[0.001, 1000]$."
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" aspect={720 / 280} narrowAspect={360 / 280} build={buildFit} />
        <ResponsiveChart
          className="min-w-0"
          aspect={720 / 280}
          narrowAspect={360 / 280}
          build={buildErrors}
          overlay={
            <DraggableLine
              colour={t.tab2}
              axis="x"
              value={state.degree}
              onChange={(x) => set({ degree: Math.max(0, Math.min(MAX_DEGREE, Math.round(x))) })}
              min={0}
              max={MAX_DEGREE}
              step={1}
              label={`degree ${state.degree}`}
            />
          }
        />
      </div>
    </FigureFrame>
  )
}
