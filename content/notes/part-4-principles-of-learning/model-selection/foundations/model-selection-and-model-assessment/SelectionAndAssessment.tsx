import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { lstsq } from 'omai-engine/numerics/linalg'
import { polyval, polyvander } from 'omai-engine/numerics/polynomial'
import { Generator, keyFromPath } from 'omai-engine/random'
import { add, item, mean as average, mul, sin, square, sub, toFlat } from 'omai-engine/tensor'
import { useSettled } from '../../cross-validation/_shared/figure'

/** The candidates: least-squares polynomials of degree 0 to 8. */
const CANDIDATES = Array.from({ length: 9 }, (_, degree) => degree)
const TRAIN_SIZE = 40
const TRUTH_SIZE = 2000
const NOISE = 0.3
const LIMITS: [number, number] = [0.02, 0.3]

const fmt = (v: number) => (Number.isFinite(v) ? formatNumber(Number(v.toPrecision(3))) : '—')
const mean = (v: readonly number[]) => v.reduce((a, b) => a + b, 0) / v.length
const clip = (v: number) => Math.max(LIMITS[0], Math.min(LIMITS[1], v))

/** n pairs with x uniform on [−1, 1] and y = sin(πx) + σε, from the keys `[...path, 'x']` and `[...path, 'noise']`. */
function drawTrainingSet(path: readonly (string | number)[], n: number, noise: number) {
  const x = new Generator(keyFromPath(0, ...path, 'x')).uniform([n], -1, 1)
  const y = add(sin(mul(x, Math.PI)), new Generator(keyFromPath(0, ...path, 'noise')).normal([n], 0, noise))
  return { x: Float64Array.from(toFlat(x)), y: Float64Array.from(toFlat(y)) }
}

/** Least squares on the monomials 1, x, …, x^degree (minimum-norm when underdetermined), as a predictor. */
function fitPolynomial(degree: number, x: Float64Array, y: Float64Array) {
  const w = lstsq(polyvander(x, degree), y)
  return (at: Float64Array) => toFlat(polyval(at, w))
}

/** The mean squared error of a predictor on a sample. */
const mse = (predict: (at: Float64Array) => number[], sample: { x: Float64Array; y: Float64Array }) =>
  item(average(square(sub(sample.y, predict(sample.x)))))

type Inputs = { nVal: number; nTest: number; replicates: number }

/** Per replicate: the winner's validation, test and true errors, and the best candidate's true error. */
function study({ nVal, nTest, replicates }: Inputs) {
  return Array.from({ length: replicates }, (_, r) => {
    const path = ['selection-and-assessment', 'replicate', r]
    const train = drawTrainingSet([...path, 'train'], TRAIN_SIZE, NOISE)
    const val = drawTrainingSet([...path, 'validation'], nVal, NOISE)
    const test = drawTrainingSet([...path, 'test'], nTest, NOISE)
    const fresh = drawTrainingSet([...path, 'truth'], TRUTH_SIZE, NOISE)
    const scored = CANDIDATES.map((degree) => {
      const predict = fitPolynomial(degree, train.x, train.y)
      return { predict, validation: mse(predict, val), truth: mse(predict, fresh) }
    })
    const winner = scored.reduce((a, b) => (b.validation < a.validation ? b : a))
    return {
      validation: winner.validation,
      test: mse(winner.predict, test),
      truth: winner.truth,
      oracle: Math.min(...scored.map((c) => c.truth)),
    }
  })
}

/**
 * Many replicate problems, each with its own training, validation and test sets. The nine polynomial candidates are
 * fitted on the training set, the one with the lowest validation error is chosen, and its validation error and test
 * error are set against its true error on 2000 fresh points.
 */
export function SelectionAndAssessment() {
  const t = useTokens()
  const { values, set } = useParams({ nVal: 10, nTest: 100, replicates: 150 })
  const { nVal, nTest, replicates } = values
  const latest = useMemo<Inputs>(() => ({ nVal, nTest, replicates }), [nVal, nTest, replicates])
  const settled = useSettled(latest)
  const stale = settled !== latest
  const rows = useMemo(() => study(settled), [settled])
  const truths = rows.map((r) => clip(r.truth))
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([{ name: 'estimate = truth', x: LIMITS, y: LIMITS, colour: t.muted, dash: 'dashed', width: 1 }]),
          points([
            {
              name: 'validation error of the winner',
              x: truths,
              y: rows.map((r) => clip(r.validation)),
              colour: t.tab1,
              opacity: stale ? 0.4 : 1,
            },
          ]),
          points([
            {
              name: 'test error of the winner',
              x: truths,
              y: rows.map((r) => clip(r.test)),
              colour: t.tab0,
              opacity: stale ? 0.4 : 1,
            },
          ]),
        ],
        {
          figure: fig,
          aspect: 'equal',
          x: { label: 'true error of the chosen model', limits: LIMITS },
          y: { label: 'estimate of that error', limits: LIMITS },
        },
      ),
    [rows, truths, t, stale],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Selection on validation data, assessment on test data"
      controls={
        <>
          <NumberField
            label="validation points"
            value={nVal}
            onChange={(x) => set({ nVal: x })}
            min={5}
            max={1000}
            integer
            log
            ladder={[10, 20, 50, 200]}
            slider={false}
          />
          <NumberField
            label="test points"
            value={nTest}
            onChange={(x) => set({ nTest: x })}
            min={5}
            max={1000}
            integer
            log
            ladder={[20, 100, 500]}
            slider={false}
          />
          <NumberField
            label="replicate problems"
            value={replicates}
            onChange={(x) => set({ replicates: x })}
            min={20}
            max={300}
            step={10}
            integer
          />
        </>
      }
      readouts={[
        { label: 'mean validation error of the winner', value: fmt(mean(rows.map((r) => r.validation))) },
        { label: 'mean test error of the winner', value: fmt(mean(rows.map((r) => r.test))) },
        { label: 'mean true error of the winner', value: fmt(mean(rows.map((r) => r.truth))) },
        { label: 'mean true error of the best candidate', value: fmt(mean(rows.map((r) => r.oracle))) },
      ]}
      caption={`Each point is one replicate problem: ${TRAIN_SIZE} training points from y = sin(πx) + ${NOISE}ε, polynomials of degree 0 to 8 fitted to them, and the degree with the lowest validation error chosen. Its validation error and its error on a separate test set are plotted against its true error, measured on ${TRUTH_SIZE} fresh points. Points on the dashed diagonal are exact. The validation points sit mostly below it, because the winner was chosen partly for luck on the validation set; the test points scatter evenly about it. Enlarge the validation set to shrink the optimism, and the test set to shrink the test scatter. Values are clipped to [${LIMITS[0]}, ${LIMITS[1]}].`}
    >
      <div className="mx-auto w-full max-w-lg">
        <ResponsiveChart square build={build} />
      </div>
    </FigureFrame>
  )
}
