import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  Toggle,
  useParams,
  useTokens,
  useSettled,
} from 'omai-render/react'
import { normal } from 'omai-engine/dists'
import { aic, gaussianLogLikelihood } from 'omai-engine/learn/model-selection'
import { logScore } from 'omai-engine/metrics'
import { polyfit, polyval } from 'omai-engine/numerics/polynomial'
import { Generator, keyFromPath } from 'omai-engine/random'
import { linspace, toFlat } from 'omai-engine/tensor'

const DEGREES = Array.from({ length: 11 }, (_, d) => d)
const FRESH = 2000
const REPLICATES = 40
const GRID = Array.from(toFlat(linspace(-1, 1, 201)))
const target = (x: number) => Math.sin(Math.PI * x)
const TRUTH = GRID.map(target)
const LOW = -2.5
const HIGH = 3.5

const clip = (v: number) => (Number.isFinite(v) ? Math.max(LOW, Math.min(HIGH, v)) : HIGH)
const fmt = (v: number) => (Number.isFinite(v) ? v.toFixed(2) : '—')
const argmin = (v: readonly number[]) => v.reduce((best, x, i) => (x < v[best] ? i : best), 0)

/** n pairs with x uniform on [−1, 1] and y = sin(πx) + σε, ε ~ N(0, 1). */
function drawTrainingSet(seed: string, part: 'train' | 'fresh', n: number, noise: number) {
  const g = new Generator(keyFromPath(0, seed, part))
  const x = Array.from(g.uniform([n], -1, 1).data)
  const e = g.normal([n]).data
  return { x, y: x.map((v, i) => target(v) + noise * e[i]) }
}

/**
 * A polynomial of degree d with Gaussian noise of unknown variance, fitted by maximum likelihood: least-squares
 * coefficients, and the noise sd √(RSS / n).
 */
function fitPolynomial(degree: number, x: readonly number[], y: readonly number[]) {
  const coef = polyfit(x, y, degree)
  const predict = (at: readonly number[]) => polyval(at, coef)
  const fitted = toFlat(predict(x))
  const rss = fitted.reduce((a, v, i) => a + (y[i] - v) ** 2, 0)
  const logLikelihood = gaussianLogLikelihood(rss, x.length)
  // p = degree + 2 parameters: the coefficients and the noise variance.
  return { predict, logLikelihood, aic: aic(logLikelihood, degree + 2), sd: Math.sqrt(rss / x.length) }
}

/**
 * For one sample: per degree, the training deviance −2 log L̂ / n, AIC / n, and the true value of what AIC estimates,
 * −2 E log f(Y | θ̂) per observation, measured on fresh data from the same generator.
 */
function scoreSample(seed: string, n: number, noise: number) {
  const train = drawTrainingSet(seed, 'train', n, noise)
  const fresh = drawTrainingSet(seed, 'fresh', FRESH, noise)
  const rows = DEGREES.map((degree) => {
    const fit = fitPolynomial(degree, train.x, train.y)
    return {
      training: (-2 * fit.logLikelihood) / n,
      aic: fit.aic / n,
      // The log score is the mean negative log density, −(1/n) Σ log f(yᵢ | θ̂).
      truth: 2 * logScore(normal(fit.predict(fresh.x), fit.sd), fresh.y).estimate.value,
    }
  })
  return { train, rows }
}

/**
 * AIC of polynomial regressions of degree 0 to 10 beside the quantity it estimates. Left: per observation, the training
 * deviance, AIC and the true expected deviance on new data, for one sample or averaged over 40. Right: the sample and the
 * fit at the degree under the handle.
 */
export function AicAgainstTruth() {
  const { values: state, set } = useParams({ degree: 3, n: 40, noise: 0.3, seed: 0, average: false as boolean })

  const sample = useMemo(
    () => scoreSample(`aic-against-truth/${state.seed}`, state.n, state.noise),
    [state.seed, state.n, state.noise],
  )

  // The average over replicates is heavy: it reruns once the controls come to rest.
  const inputs = useMemo(
    () => ({ average: state.average, seed: state.seed, n: state.n, noise: state.noise }),
    [state.average, state.seed, state.n, state.noise],
  )
  const settled = useSettled(inputs)
  const averaged = useMemo(() => {
    if (!settled.average) return null
    const runs = Array.from({ length: REPLICATES }, (_, r) =>
      scoreSample(`aic-against-truth/replicate/${settled.seed}/${r}`, settled.n, settled.noise),
    )
    const mean = (key: 'training' | 'aic' | 'truth', d: number) =>
      runs.reduce((a, run) => a + run.rows[d][key], 0) / REPLICATES
    return DEGREES.map((d) => ({ training: mean('training', d), aic: mean('aic', d), truth: mean('truth', d) }))
  }, [settled])

  const rows = state.average && averaged ? averaged : sample.rows
  const stale = state.average && settled !== inputs
  const aicBest = argmin(rows.map((r) => r.aic))
  const trueBest = argmin(rows.map((r) => r.truth))
  const here = rows[state.degree]

  const fit = useMemo(() => {
    const { predict } = fitPolynomial(state.degree, sample.train.x, sample.train.y)
    return Array.from(toFlat(predict(GRID)), (v) => Math.max(-3, Math.min(3, v)))
  }, [sample, state.degree])

  const t = useTokens()
  const opacity = stale ? 0.4 : 1
  const buildDeviance = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name: 'training deviance',
              x: DEGREES,
              y: rows.map((r) => clip(r.training)),
              colour: t.tab1,
              width: 2,
              markers: true,
              opacity,
            },
            {
              name: 'AIC / $n$',
              x: DEGREES,
              y: rows.map((r) => clip(r.aic)),
              colour: t.tab0,
              width: 2,
              markers: true,
              opacity,
            },
            {
              name: 'true deviance on new data',
              x: DEGREES,
              y: rows.map((r) => clip(r.truth)),
              colour: t.fg,
              width: 2,
              dash: 'dashed',
              opacity,
            },
          ]),
        ],
        {
          figure: fig,
          title: state.average ? `mean of ${REPLICATES} samples` : 'one sample',
          x: { label: 'polynomial degree', limits: [0, 10] },
          y: { label: 'deviance per observation', limits: [LOW, HIGH] },
        },
      ),
    [rows, opacity, state.average, t],
  )
  const buildFit = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          points([{ name: 'training points', x: sample.train.x, y: sample.train.y, colour: t.muted }]),
          lines([
            { name: 'true curve', x: GRID, y: TRUTH, colour: t.fg, width: 2, dash: 'dashed' },
            { name: 'fit', x: GRID, y: fit, colour: t.tab2, width: 2 },
          ]),
        ],
        {
          figure: fig,
          title: `degree ${state.degree}`,
          x: { label: 'x', limits: [-1, 1] },
          y: { label: 'y', limits: [-2.5, 2.5] },
        },
      ),
    [sample, fit, state.degree, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="AIC against the quantity it estimates"
      caption={`Polynomials of degree 0 to 10 fitted by maximum likelihood, with Gaussian noise of unknown variance, to $n$ points with $x$ uniform on $[-1, 1]$ and $y = \\sin(\\pi x) + \\sigma\\varepsilon$. Left, per observation: the training deviance $-2 \\log \\hat L / n$ (orange), $\\AIC / n$ (blue), and the true expected deviance on new data, $-2 \\expect \\log f(Y \\mid \\hat\\theta)$ per observation, measured on ${FRESH} fresh points (ink, dashed). The training deviance keeps falling with the degree. AIC adds $2p/n$, with $p$ = degree + 2 parameters, and tracks the true curve. On one sample AIC can sit above or below the truth; switch on the average over ${REPLICATES} samples to see that it is close to unbiased at low degrees. At high degrees AIC undercharges: $p$ is then a sizeable fraction of $n$, the fit swings between and beyond the training inputs, and the large-sample derivation no longer holds. Right: the sample (grey), the true curve (ink, dashed) and the fit (green) at the degree under the handle. Drag the handle on the left chart. Values are clipped to [${LOW}, ${HIGH}].`}
      controls={
        <>
          <NumberField
            label="degree"
            value={state.degree}
            onChange={(v) => set({ degree: v })}
            min={0}
            max={10}
            integer
          />
          <NumberField
            label="observations $n$"
            value={state.n}
            onChange={(v) => set({ n: v })}
            min={20}
            max={500}
            integer
            log
            ladder={[20, 40, 100, 400]}
          />
          <NumberField
            label="noise $\sigma$"
            value={state.noise}
            onChange={(v) => set({ noise: v })}
            min={0.1}
            max={1}
            step={0.05}
          />
          <NumberField
            label="seed"
            value={state.seed}
            onChange={(v) => set({ seed: v })}
            min={0}
            integer
            slider={false}
          />
          <Toggle
            label={`average over ${REPLICATES} samples`}
            value={state.average}
            onChange={(v) => set({ average: v })}
          />
        </>
      }
      readouts={[
        { label: 'training deviance at degree', value: fmt(here.training) },
        { label: 'AIC / n at degree', value: fmt(here.aic) },
        { label: 'true deviance at degree', value: fmt(here.truth) },
        { label: 'degree chosen by AIC', value: String(aicBest) },
        { label: 'degree best on truth', value: String(trueBest) },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart
          className="min-w-0"
          aspect={360 / 280}
          build={buildDeviance}
          overlay={
            <DraggableLine
              colour={t.tab3}
              axis="x"
              value={state.degree}
              onChange={(v) => set({ degree: Math.max(0, Math.min(10, Math.round(v))) })}
              min={0}
              max={10}
              step={1}
              label="degree"
            />
          }
        />
        <ResponsiveChart className="min-w-0" aspect={360 / 280} build={buildFit} />
      </div>
    </FigureFrame>
  )
}
