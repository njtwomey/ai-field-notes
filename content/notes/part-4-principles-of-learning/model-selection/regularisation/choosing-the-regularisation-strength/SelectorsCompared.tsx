import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens, useSettled, Choice } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { asGenerated, withCorrelatedFeatures, xy } from 'omai-engine/data'
import { gcv, kFold, oneStandardErrorRule } from 'omai-engine/learn/model-selection'
import { designOf, maximiseEvidence } from 'omai-engine/linear'
import {
  discrepancyPrinciple,
  filterFactors,
  lCurve,
  spectralData,
  tikhonov,
  tikhonovPath,
  type SpectralData,
} from 'omai-engine/numerics/inverse'
import { Generator, keyFromPath, type Key } from 'omai-engine/random'
import {
  add,
  argmax,
  div,
  item,
  matmul,
  mean,
  reshape,
  square,
  std,
  sub,
  sum,
  take,
  tensor,
  toFlat,
  transpose,
  zeros,
  type Value,
} from 'omai-engine/tensor'

const P = 20
const TEST = 4000
const FOLDS = 10
/** 41 penalties, log-spaced from 10⁻³ to 10³, in the scaling ‖y − Xw‖² + λ‖w‖². */
const LAMBDAS = Array.from({ length: 41 }, (_, i) => Number((10 ** (-3 + i * 0.15)).toPrecision(3)))
/** omai's Tikhonov parameter multiplies ‖w‖ (Hansen's λ²‖w‖²), so each λ enters as √λ. */
const ROOTS = LAMBDAS.map(Math.sqrt)
const SMOOTH = Array.from({ length: P }, (_, j) => Math.sin((Math.PI * (j + 1)) / (P + 1)))
const RULES = ['10-fold CV', 'one-SE rule', 'GCV', 'evidence', 'L-curve', 'discrepancy'] as const

const fmt = (v: number) => formatNumber(Number(v.toPrecision(3)))
const argmin = (v: ArrayLike<number>) => Array.from(v).reduce((b, x, i, a) => (x < a[b] ? i : b), 0)

/**
 * n rows of d standard-normal features, AR(1)-correlated along the feature index (corr(x_j, x_k) = ρ^|j − k|, by
 * `withCorrelatedFeatures`), and targets y = Xw + σε with ε ~ N(0, 1).
 */
function linearRegressionData(key: Key, n: number, weights: readonly number[], noise: number, correlation: number) {
  const g = new Generator(key)
  const raw = g.normal([n, weights.length])
  const x = withCorrelatedFeatures(asGenerated(xy(raw, zeros([n]))), { rho: correlation }).data.x
  const y = add(matmul(x, tensor(weights)), g.normal([n], 0, noise))
  return { x, y }
}

/** The Tikhonov solutions at every penalty, one row each: [penalties, P]. */
const solutions = (data: SpectralData, y: Value) =>
  tensor(tikhonovPath(data, y, ROOTS).map((p) => Array.from(toFlat(p.x))))

/** Mean squared error on (x, y) of each row of a coefficient matrix [k, P], in one tensor expression. */
function errors(x: Value, y: Value, coefs: Value) {
  const n = x.shape[0] ?? 0
  return Array.from(toFlat(mean(square(sub(reshape(y, [n, 1]), matmul(x, transpose(coefs)))), 0)))
}

/**
 * Morozov's discrepancy principle at noise level σ: the λ whose residual is σ√n, with its residual and solution norms.
 * Above ‖y‖ the target is met only by the zero fit (λ = ∞); below the least-squares residual it is not attained (λ = 0).
 */
function discrepancyAt(data: SpectralData, y: Value, sigma: number, bNormSquared: number) {
  const n = y.shape[0] ?? 0
  const target = sigma * Math.sqrt(n)
  if (target * target >= bNormSquared)
    return { lambda: Infinity, residualNorm: Math.sqrt(bNormSquared), solutionNorm: 0 }
  let root = 0
  try {
    root = discrepancyPrinciple(data, target, { bNormSquared })
  } catch {
    root = 0
  }
  const point = tikhonovPath(data, y, [root])[0]
  return { lambda: root * root, residualNorm: point.residualNorm, solutionNorm: point.solutionNorm }
}

const COEFFICIENTS: { value: 'smooth' | 'random'; label: string }[] = [
  { value: 'smooth', label: 'smooth' },
  { value: 'random', label: 'random' },
]

/**
 * Six rules for the ridge penalty on one simulated regression, each choice marked on the true prediction error, with
 * the L-curve beside it.
 */
export function SelectorsCompared() {
  const { values: state, set } = useParams({
    coefficients: 'smooth' as 'smooth' | 'random',
    n: 50,
    noise: 1,
    correlation: 0.9,
    seed: 1,
  })
  const { coefficients, n, noise, correlation, seed } = state

  // The study reruns once the controls come to rest.
  const inputs = useMemo(
    () => ({ coefficients, n, noise, correlation, seed }),
    [coefficients, n, noise, correlation, seed],
  )
  const settled = useSettled(inputs)
  const r = useMemo(() => {
    const weights =
      settled.coefficients === 'smooth'
        ? SMOOTH
        : Array.from(new Generator(keyFromPath(0, 'choosing-lambda', settled.seed, 'weights')).normal([P]).data)
    const train = linearRegressionData(
      keyFromPath(0, 'choosing-lambda', settled.seed, 'train'),
      settled.n,
      weights,
      settled.noise,
      settled.correlation,
    )
    const test = linearRegressionData(
      keyFromPath(0, 'choosing-lambda', 'test'),
      TEST,
      weights,
      settled.noise,
      settled.correlation,
    )
    const truth = tensor(weights)

    // The truth along the grid: prediction error on fresh rows and squared solution error.
    const spectral = spectralData(train.x, train.y)
    // ‖y‖², so that residual norms include the part of y outside the range of X.
    const bNormSquared = item(sum(square(train.y)))
    const path = tikhonovPath(spectral, train.y, ROOTS)
    const prediction = errors(test.x, test.y, tensor(path.map((p) => Array.from(toFlat(p.x)))))
    const solution = path.map((p) => item(sum(square(sub(p.x, truth)))))
    const at = (lambda: number) => {
      // The discrepancy principle reports λ = ∞ when its target is above ‖y‖; the fit is then zero.
      const w = tikhonov(spectral, Math.sqrt(Number.isFinite(lambda) ? lambda : 1e15))
      return {
        prediction: errors(test.x, test.y, reshape(w, [1, P]))[0],
        solution: item(sum(square(sub(w, truth)))),
      }
    }

    // Ten-fold cross-validation: one Tikhonov path per fold, scored on the fold's held-out rows.
    const folds = kFold(FOLDS, { shuffle: true }).split(
      { n: settled.n },
      keyFromPath(0, 'choosing-lambda', settled.seed, 'folds'),
    )
    const scores = tensor(
      folds.map(({ train: rows, test: held }) => {
        const x = take(train.x, rows, 0)
        const y = take(train.y, rows, 0)
        return errors(take(train.x, held, 0), take(train.y, held, 0), solutions(spectralData(x, y), y))
      }),
    )
    const cvMean = Array.from(toFlat(mean(scores, 0)))
    const cvSe = Array.from(toFlat(div(std(scores, 0, { ddof: 1 }), Math.sqrt(FOLDS))))
    // The one-standard-error rule picks the largest λ within one standard error of the best (higher is better).
    const oseChosen = oneStandardErrorRule(
      cvMean.map((v) => -v),
      cvSe,
      { complexity: LAMBDAS.map((l) => -l) },
    )
    // GCV, n RSS / (n − df)², with df the sum of the filter factors.
    const s = toFlat(spectral.s)
    const gcvCurve = path.map((p, k) => gcv(p.residualNorm ** 2, settled.n, item(sum(filterFactors(s, ROOTS[k])))))
    // The evidence: MacKay's fixed point for the prior precision α and the noise precision β, λ = α/β.
    const evidence = maximiseEvidence(designOf(train, 'choosing-lambda'), { alpha: 1, beta: 1 })
    const curve = lCurve(spectral, { lambdas: ROOTS, bNormSquared })
    const corner = item(argmax(curve.criterion))
    const discrepancy = discrepancyAt(spectral, train.y, settled.noise, bNormSquared)

    const chosen = [
      LAMBDAS[argmin(cvMean)],
      LAMBDAS[oseChosen],
      LAMBDAS[argmin(gcvCurve)],
      evidence.alpha / evidence.beta,
      LAMBDAS[corner],
      discrepancy.lambda,
    ]
    return {
      prediction,
      solution,
      cv: cvMean,
      gcv: gcvCurve,
      chosen,
      scores: chosen.map(at),
      lcurve: {
        residual: path.map((p) => p.residualNorm),
        solution: path.map((p) => p.solutionNorm),
        corner,
      },
      discrepancy: { residual: discrepancy.residualNorm, solution: discrepancy.solutionNorm },
    }
  }, [settled])
  const stale = settled !== inputs
  const best = useMemo(() => ({ prediction: argmin(r.prediction), solution: argmin(r.solution) }), [r])
  // A discrepancy target outside the attainable range gives λ = 0 or ∞, which a log axis cannot show.
  const shown = useMemo(
    () => RULES.map((_, i) => i).filter((i) => r.chosen[i] > 0 && Number.isFinite(r.chosen[i])),
    [r],
  )

  // Rules that land on the same spot share one label: within 0.15 decades of λ and about 2% of the error.
  const marks = useMemo(() => {
    const groups: number[][] = []
    for (const i of [...shown].sort((a, b) => r.chosen[a] - r.chosen[b])) {
      const last = groups.at(-1)
      const j = last?.[0]
      if (
        j !== undefined &&
        Math.abs(Math.log10(r.chosen[i] / r.chosen[j])) < 0.15 &&
        Math.abs(Math.log10(r.scores[i].prediction / r.scores[j].prediction)) < 0.01
      )
        last?.push(i)
      else groups.push([i])
    }
    return groups.map((g) => ({
      x: r.chosen[g[0]],
      y: r.scores[g[0]].prediction,
      label: g.map((i) => RULES[i]).join(', '),
      // Labels of choices below the best penalty go to the left, the rest to the right, so the two sides do not crowd.
      side: r.chosen[g[0]] < LAMBDAS[best.prediction] ? ('left' as const) : ('right' as const),
    }))
  }, [r, shown, best])

  // Zoom on the trough: from just below the lowest curve to two and a half times the best true error.
  const floor = r.prediction[best.prediction]
  const lowest = Math.min(floor, ...r.cv, ...r.gcv)
  const t = useTokens()
  const opacity = stale ? 0.4 : 1
  const buildErrors = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: `${FOLDS}-fold CV`, x: LAMBDAS, y: r.cv, colour: t.tab0, width: 2, opacity },
            { name: 'GCV', x: LAMBDAS, y: r.gcv, colour: t.tab1, width: 2, dash: 'dashed', opacity },
            { name: 'true prediction error', x: LAMBDAS, y: r.prediction, colour: t.fg, width: 2, opacity },
          ]),
          ...(['left', 'right'] as const).flatMap((side) => {
            const these = marks.filter((m) => m.side === side)
            return these.length === 0
              ? []
              : [
                  points([
                    {
                      name: 'chosen $\\lambda$',
                      x: these.map((m) => m.x),
                      y: these.map((m) => m.y),
                      labels: these.map((m) => m.label),
                      labelPosition: side,
                      colour: t.tab2,
                      opacity,
                    },
                  ]),
                ]
          }),
        ],
        {
          figure: fig,
          x: { label: '$\\lambda$', scale: 'log' },
          y: { label: 'prediction error', scale: 'log', limits: [0.95 * lowest, 2.5 * floor] },
        },
      ),
    [r, marks, floor, lowest, opacity, t],
  )
  const buildLCurve = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([{ name: 'L-curve', x: r.lcurve.residual, y: r.lcurve.solution, colour: t.fg, width: 2, opacity }]),
          points([
            {
              name: 'corner and discrepancy',
              x: [r.lcurve.residual[r.lcurve.corner], r.discrepancy.residual],
              y: [r.lcurve.solution[r.lcurve.corner], r.discrepancy.solution],
              labels: ['L-curve corner', 'discrepancy'],
              colour: t.tab2,
              opacity,
            },
          ]),
        ],
        {
          figure: fig,
          x: { label: '$\\norm{y - X\\hat w}$', scale: 'log' },
          y: { label: '$\\norm{\\hat w}$', scale: 'log' },
        },
      ),
    [r, opacity, t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Six rules for one ridge penalty"
      caption={`Ridge regression without intercept on $n$ rows of ${P} standard-normal predictors, neighbours correlated $\\rho$, with smooth true coefficients $\\sin(\\pi j/21)$ or coefficients drawn from $\\Gauss(0, 1)$, and noise $\\sigma$. Left: the true prediction error (ink) near its minimum of the fit at each of 41 penalties, measured on ${TEST} fresh rows, with the ${FOLDS}-fold cross-validation (blue) and GCV (orange, dashed) curves; the labelled green points are the $\\lambda$ chosen by each rule, placed on the true error. The evidence fits both the prior precision and the noise; the discrepancy principle is given the true $\\sigma$. Right: the L-curve (ink), with its corner (largest curvature) and the discrepancy point in green. Switch the coefficients to random to see the evidence improve and the L-curve lose its corner.`}
      controls={
        <>
          <Choice
            label="true coefficients"
            value={state.coefficients}
            options={COEFFICIENTS}
            onChange={(v) => set({ coefficients: v })}
          />
          <NumberField
            label="training rows $n$"
            value={state.n}
            onChange={(v) => set({ n: v })}
            min={25}
            max={400}
            integer
            ladder={[25, 50, 100, 400]}
          />
          <NumberField
            label="noise $\sigma$"
            value={state.noise}
            onChange={(v) => set({ noise: v })}
            min={0.25}
            max={3}
            step={0.25}
          />
          <NumberField
            label="neighbour correlation $\rho$"
            value={state.correlation}
            onChange={(v) => set({ correlation: v })}
            min={0}
            max={0.95}
            step={0.05}
          />
          <NumberField
            label="data set (seed)"
            value={state.seed}
            onChange={(v) => set({ seed: v })}
            min={1}
            max={999}
            integer
            ladder={[1, 2, 3]}
          />
        </>
      }
      readouts={[
        ...RULES.map((name, i) => ({
          label: name,
          value: `λ = ${fmt(r.chosen[i])}, error ${fmt(r.scores[i].prediction)}, ‖ŵ − w*‖² ${fmt(r.scores[i].solution)}`,
        })),
        {
          label: 'best for prediction',
          value: `λ = ${fmt(LAMBDAS[best.prediction])}, error ${fmt(r.prediction[best.prediction])}`,
        },
        {
          label: 'best for the coefficients',
          value: `λ = ${fmt(LAMBDAS[best.solution])}, ‖ŵ − w*‖² ${fmt(r.solution[best.solution])}`,
        },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" aspect={360 / 280} build={buildErrors} />
        <ResponsiveChart className="min-w-0" aspect={360 / 280} build={buildLCurve} />
      </div>
    </FigureFrame>
  )
}
