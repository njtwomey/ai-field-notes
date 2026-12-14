import { useCallback, useMemo } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  useParams,
  useTokens,
  useSettled,
  Choice,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { asGenerated, withCorrelatedFeatures, xy } from 'omai-engine/data'
import { ridgeDegreesOfFreedom } from 'omai-engine/learn'
import { enetPath, ridgePath } from 'omai-engine/linear'
import { svd } from 'omai-engine/numerics/linalg'
import { Generator, keyFromPath, type Key } from 'omai-engine/random'
import {
  add,
  matmul,
  mean,
  reshape,
  square,
  sub,
  tensor,
  toFlat,
  transpose,
  zeros,
  type Value,
} from 'omai-engine/tensor'

/** True coefficients: three large, three small, six null. */
const WEIGHTS = [3, -2, 1.5, 0.5, -0.5, 0.5, 0, 0, 0, 0, 0, 0]
const KIND = WEIGHTS.map((w) => (Math.abs(w) > 1 ? 'large' : w !== 0 ? 'small' : 'null'))
const NOISE = 2
const TEST = 4000
const LOG_MIN = -1
const LOG_MAX = 4
const STEP = 0.0625
/** One grid of λ for both penalties, decreasing, in the note's scaling ½‖y − Xw‖² + λΩ(w). */
const LOG_LAMBDAS = Array.from({ length: (LOG_MAX - LOG_MIN) / STEP + 1 }, (_, k) => LOG_MAX - k * STEP)
const LAMBDAS = LOG_LAMBDAS.map((l) => 10 ** l)

const fmt = (v: number) => formatNumber(Number(v.toPrecision(3)))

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

/** Mean squared error of the fit at each grid point: predictions Xw + b for every fit of the path, one column each. */
function errors(x: Value, y: Value, coefs: readonly (readonly number[])[], intercepts: readonly number[]) {
  const n = x.shape[0] ?? 0
  const predictions = add(matmul(x, transpose(tensor(coefs))), reshape(tensor(intercepts), [1, intercepts.length]))
  return Array.from(toFlat(mean(square(sub(reshape(y, [n, 1]), predictions)), 0)))
}

/** One row per coefficient, one column per penalty, from one row per penalty. */
const byCoefficient = (coefs: readonly (readonly number[])[]) => WEIGHTS.map((_, j) => coefs.map((w) => w[j]))

const PENALTIES: { value: 'lasso' | 'ridge'; label: string }[] = [
  { value: 'lasso', label: 'lasso' },
  { value: 'ridge', label: 'ridge' },
]

/**
 * Ridge and lasso paths on one simulated regression, against the training error and the true error of each fit. The
 * handle marks a penalty; the readouts give its degrees of freedom and errors.
 */
export function PathAgainstError() {
  const { values: state, set } = useParams({
    penalty: 'lasso' as 'lasso' | 'ridge',
    logLambda: 1.5,
    n: 50,
    correlation: 0.5,
    seed: 1,
  })
  const { penalty, n, correlation, seed } = state

  // The path reruns once the controls come to rest.
  const inputs = useMemo(() => ({ penalty, n, correlation, seed }), [penalty, n, correlation, seed])
  const settled = useSettled(inputs)
  const r = useMemo(() => {
    const train = linearRegressionData(
      keyFromPath(0, 'regularisation-paths', settled.seed, 'train'),
      settled.n,
      WEIGHTS,
      NOISE,
      settled.correlation,
    )
    const test = linearRegressionData(
      keyFromPath(0, 'regularisation-paths', 'test'),
      TEST,
      WEIGHTS,
      NOISE,
      settled.correlation,
    )
    if (settled.penalty === 'ridge') {
      // ‖y − Xw − b‖² + λ‖w‖², the intercept by centring: b = ȳ − x̄ᵀw.
      const coefs = ridgePath(train, LAMBDAS).coefs
      const xMean = mean(train.x, 0)
      const intercepts = Array.from(toFlat(sub(mean(train.y), matmul(tensor(coefs), xMean))))
      // Σ d²/(d² + λ) over the singular values d of the centred design.
      const singular = svd(sub(train.x, xMean)).s
      return {
        penalty: settled.penalty,
        coef: byCoefficient(coefs),
        dof: LAMBDAS.map((lambda) => ridgeDegreesOfFreedom(singular, lambda, true)),
        train: errors(train.x, train.y, coefs, intercepts),
        truth: errors(test.x, test.y, coefs, intercepts),
        sweeps: null,
      }
    }
    // The lasso in the scaling (1/2n)‖y − Xw − b‖² + α‖w‖₁, so α = λ/n; the tolerance 1e-10 keeps its sweeps.
    const path = enetPath(train, { l1Ratio: 1, alphas: LAMBDAS.map((l) => l / settled.n), tol: 1e-10, maxIter: 10000 })
    return {
      penalty: settled.penalty,
      coef: byCoefficient(path.coefs),
      dof: path.coefs.map((w) => w.filter((v) => v !== 0).length),
      train: errors(train.x, train.y, path.coefs, path.intercepts),
      truth: errors(test.x, test.y, path.coefs, path.intercepts),
      sweeps: path.iterations.reduce((a, b) => a + b, 0),
    }
  }, [settled])
  const stale = settled !== inputs
  const at = Math.max(0, Math.min(LOG_LAMBDAS.length - 1, Math.round((LOG_MAX - state.logLambda) / STEP)))
  const best = useMemo(() => r.truth.reduce((b, v, i) => (v < r.truth[b] ? i : b), 0), [r])

  const t = useTokens()
  const opacity = stale ? 0.4 : 1
  const buildPath = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines(
            r.coef.map((row, j) =>
              KIND[j] === 'null'
                ? { name: 'null predictors', x: LOG_LAMBDAS, y: row, colour: t.muted, width: 1, opacity: 0.7 * opacity }
                : {
                    name: `${KIND[j]} true coefficients`,
                    x: LOG_LAMBDAS,
                    y: row,
                    colour: KIND[j] === 'large' ? t.tab0 : t.tab1,
                    width: 2,
                    opacity,
                  },
            ),
          ),
        ],
        {
          figure: fig,
          x: { label: '$\\log_{10} \\lambda$ (more regularised →)', limits: [LOG_MIN, LOG_MAX] },
          y: { label: 'coefficient' },
        },
      ),
    [r, opacity, t],
  )
  const buildError = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'training error', x: LOG_LAMBDAS, y: r.train, colour: t.tab2, width: 2, opacity },
            { name: 'true error', x: LOG_LAMBDAS, y: r.truth, colour: t.fg, width: 2, opacity },
          ]),
        ],
        {
          figure: fig,
          x: { label: '$\\log_{10} \\lambda$ (more regularised →)', limits: [LOG_MIN, LOG_MAX] },
          y: { label: 'mean squared error' },
        },
      ),
    [r, opacity, t],
  )
  const snap = (v: number) =>
    Number(Math.max(LOG_MIN, Math.min(LOG_MAX, LOG_MIN + Math.round((v - LOG_MIN) / STEP) * STEP)).toFixed(4))
  const handle = (
    <DraggableLine
      colour={t.tab3}
      axis="x"
      value={state.logLambda}
      onChange={(v) => set({ logLambda: snap(v) })}
      min={LOG_MIN}
      max={LOG_MAX}
      step={STEP}
      label="λ"
    />
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="A regularisation path and the error along it"
      caption={`Ridge or lasso fits to $n$ rows of 12 standard-normal predictors, neighbours correlated $\\rho$ (an AR(1) design), with true coefficients $(3, -2, 1.5)$ (large, blue), $(0.5, -0.5, 0.5)$ (small, orange) and six zeros (grey), and noise of standard deviation ${NOISE}. Top: the coefficient path against $\\log_{10} \\lambda$, in the scaling $\\tfrac{1}{2}\\norm{y - Xw}^2 + \\lambda\\Omega(w)$. Bottom: the training error (green) and the true error (ink) of each fit, measured on ${TEST} fresh rows. Drag the $\\lambda$ handle. The lasso zeroes the null predictors one by one as $\\lambda$ grows and keeps the large ones longest; ridge shrinks all twelve together and zeroes none. The degrees of freedom are $\\sum_j d_j^2/(d_j^2 + \\lambda)$ for ridge and the number of nonzero coefficients for the lasso.`}
      controls={
        <>
          <Choice label="penalty" value={state.penalty} options={PENALTIES} onChange={(v) => set({ penalty: v })} />
          <NumberField
            label="$\log_{10} \lambda$"
            value={state.logLambda}
            onChange={(v) => set({ logLambda: v })}
            min={LOG_MIN}
            max={LOG_MAX}
            step={STEP}
            format={(v) => v.toFixed(2)}
          />
          <NumberField
            label="training rows $n$"
            value={state.n}
            onChange={(v) => set({ n: v })}
            min={20}
            max={400}
            integer
            ladder={[20, 50, 100, 400]}
          />
          <NumberField
            label="neighbour correlation $\rho$"
            value={state.correlation}
            onChange={(v) => set({ correlation: v })}
            min={0}
            max={0.9}
            step={0.1}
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
        { label: '$\\lambda$', value: fmt(LAMBDAS[at]) },
        {
          label: r.penalty === 'ridge' ? 'degrees of freedom' : 'nonzero coefficients (df estimate)',
          value: fmt(r.dof[at]),
        },
        { label: 'training error at $\\lambda$', value: fmt(r.train[at]) },
        { label: 'true error at $\\lambda$', value: fmt(r.truth[at]) },
        {
          label: '$\\lambda$ with the smallest true error',
          value: `${fmt(LAMBDAS[best])} (error ${fmt(r.truth[best])})`,
        },
        ...(r.sweeps !== null ? [{ label: 'coordinate sweeps for the whole path', value: String(r.sweeps) }] : []),
      ]}
    >
      <div className="flex flex-col gap-2">
        <ResponsiveChart aspect={720 / 240} narrowAspect={1.6} build={buildPath} overlay={handle} />
        <ResponsiveChart aspect={720 / 240} narrowAspect={1.6} build={buildError} overlay={handle} />
      </div>
    </FigureFrame>
  )
}
