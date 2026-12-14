import { useCallback, useMemo } from 'react'
import { cartesian, lines, points, referenceLines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  useParams,
  useTokens,
  useHeldRange,
  useSettled,
  Select,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { fitRange } from 'omai-render/figure'
import { asGenerated, withCorrelatedFeatures, xy } from 'omai-engine/data'
import { enetPath, ridgePath } from 'omai-engine/linear'
import { Generator, keyFromPath, type Key } from 'omai-engine/random'
import { add, matmul, mean, sub, tensor, toArray, toFlat, zeros } from 'omai-engine/tensor'

const N = 40
const TRUE_W = [2, 0.6]
const LOG_LAMBDAS = Array.from({ length: 101 }, (_, i) => -1 + i * 0.05)
const LAMBDAS = LOG_LAMBDAS.map((l) => 10 ** l)
const PENALTIES = [
  { value: 'ridge', label: 'ridge, $\\Omega = \\norm{w}_2^2$' },
  { value: 'lasso', label: 'lasso, $\\Omega = \\norm{w}_1$' },
] as const
type Penalty = (typeof PENALTIES)[number]['value']

const fmt = (v: number) => (Number.isFinite(v) ? formatNumber(Number(v.toPrecision(3))) : '—')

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

/**
 * One regularisation path read three ways: the penalty λ, the budget t(λ) = Ω(ŵ_λ) and the training loss
 * δ(λ) = ‖y − Xŵ_λ − b‖², for ridge (`ridgePath`) or the lasso (`enetPath`, rescaled to λ‖w‖₁ on the residual
 * sum of squares), on two correlated features.
 */
export function ThreeForms() {
  const { values: state, set } = useParams({
    penalty: 'lasso' as Penalty,
    correlation: 0.6,
    noise: 1,
    seed: 1,
    logLambda: 1.5,
  })
  const { penalty, correlation, noise, seed } = state
  const data = useMemo(
    () => linearRegressionData(keyFromPath(0, 'three-forms', seed), N, TRUE_W, noise, correlation),
    [seed, noise, correlation],
  )
  // The path reruns once the controls come to rest.
  const inputs = useMemo(() => ({ data, penalty }), [data, penalty])
  const settled = useSettled(inputs)
  const v = useMemo(() => {
    const { data: d, penalty: kind } = settled
    const x = toArray(d.x) as number[][]
    const y = toFlat(d.y)
    const ols = ridgePath(d, [0]).coefs[0]
    let fits: readonly (readonly number[])[]
    let intercept: number[]
    if (kind === 'ridge') {
      // ‖y − Xw − b‖² + λ‖w‖², the intercept by centring: b = ȳ − x̄ᵀw.
      fits = ridgePath(d, LAMBDAS).coefs
      intercept = Array.from(toFlat(sub(mean(d.y), matmul(tensor(fits), mean(d.x, 0)))))
    } else {
      // The engine's lasso is (1/2n)‖r‖² + α‖w‖₁; the note's is ‖r‖² + λ‖w‖₁, so α = λ / 2n. The path is fitted
      // from the largest penalty down; put it back in the order of LAMBDAS. The tolerance 1e-10 keeps its zeros.
      const alphas = LAMBDAS.map((l) => l / (2 * N)).reverse()
      const path = enetPath(d, { alphas, tol: 1e-10, maxIter: 10000 })
      fits = [...path.coefs].reverse()
      intercept = [...path.intercepts].reverse()
    }
    // One row per coefficient, one column per λ.
    const coef = TRUE_W.map((_, c) => fits.map((w) => w[c]))
    const w1 = coef[0]
    const w2 = coef[1]
    const budget = w1.map((a, k) => (kind === 'ridge' ? a * a + w2[k] * w2[k] : Math.abs(a) + Math.abs(w2[k])))
    const loss = w1.map((a, k) =>
      x.reduce((s, row, i) => s + (y[i] - row[0] * a - row[1] * w2[k] - intercept[k]) ** 2, 0),
    )
    return { w1, w2, budget, loss, ols, kind }
  }, [settled])
  const stale = settled !== inputs
  const j = Math.max(0, Math.min(LOG_LAMBDAS.length - 1, Math.round((state.logLambda + 1) / 0.05)))
  const t = v.budget[j]
  const w = [v.w1[j], v.w2[j]]
  const level = N * noise * noise
  const morozov = v.loss.findIndex((d) => d >= level)
  // The multiplier as a price: the slope of the best loss against the budget, from the neighbouring grid points.
  const k0 = Math.max(0, j - 1)
  const k1 = Math.min(LOG_LAMBDAS.length - 1, j + 1)
  const dt = v.budget[k0] - v.budget[k1]
  const price = dt > 1e-9 ? (v.loss[k1] - v.loss[k0]) / dt : NaN

  const ball = useMemo(() => {
    if (v.kind === 'ridge') {
      const r = Math.sqrt(t)
      const a = Array.from({ length: 121 }, (_, i) => (2 * Math.PI * i) / 120)
      return { x: a.map((s) => r * Math.cos(s)), y: a.map((s) => r * Math.sin(s)) }
    }
    return { x: [t, 0, -t, 0, t], y: [0, t, 0, -t, 0] }
  }, [v.kind, t])

  const budgetRange = useHeldRange(fitRange(v.budget, [0, 1]), penalty)
  const lossRange = useHeldRange(fitRange([...v.loss, level], [0, 1]), `${penalty}/${noise}/${correlation}/${seed}`)
  const tk = useTokens()
  const opacity = stale ? 0.4 : 1
  const buildCoefficients = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'path', x: v.w1, y: v.w2, colour: tk.tab0, width: 2, opacity },
            {
              name: 'ball $\\Omega(w) \\le t$',
              x: ball.x,
              y: ball.y,
              colour: tk.tab1,
              width: 2,
              dash: 'dashed',
              opacity,
            },
          ]),
          points([
            { name: 'least squares', x: [v.ols[0]], y: [v.ols[1]], colour: tk.tab0, opacity },
            { name: 'true $w$', x: [TRUE_W[0]], y: [TRUE_W[1]], colour: tk.muted },
            { name: '$\\hat{w}_\\lambda$', x: [w[0]], y: [w[1]], colour: tk.fg, symbol: 'diamond', size: 9, opacity },
          ]),
        ],
        {
          figure: fig,
          title: 'coefficients',
          aspect: 'equal',
          x: { label: '$w_1$', limits: [-1.5, 4] },
          y: { label: '$w_2$', limits: [-2, 3] },
        },
      ),
    [v, ball, w, opacity, tk],
  )
  const buildBudget = useCallback(
    (fig: Figure) =>
      cartesian([lines([{ name: '$t(\\lambda)$', x: LOG_LAMBDAS, y: v.budget, colour: tk.tab1, width: 2, opacity }])], {
        figure: fig,
        title: 'budget $t(\\lambda)$',
        x: { label: '$\\log_{10}$ penalty $\\lambda$', limits: [-1, 4] },
        y: {
          label: penalty === 'ridge' ? 'budget $t = \\|\\hat{w}\\|_2^2$' : 'budget $t = \\|\\hat{w}\\|_1$',
          limits: budgetRange,
        },
      }),
    [v, opacity, penalty, budgetRange, tk],
  )
  const buildLoss = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([{ name: '$\\delta(\\lambda)$', x: LOG_LAMBDAS, y: v.loss, colour: tk.tab2, width: 2, opacity }]),
          referenceLines({ y: [{ value: level, label: '$n\\sigma^2$' }] }, { colour: tk.fg, dash: 'dashed' }),
        ],
        {
          figure: fig,
          title: 'training loss $\\delta(\\lambda)$',
          x: { label: '$\\log_{10}$ penalty $\\lambda$', limits: [-1, 4] },
          y: { label: 'training loss $\\delta$ = RSS', limits: lossRange },
        },
      ),
    [v, opacity, level, lossRange, tk],
  )
  const setLambda = (x: number) => set({ logLambda: Math.max(-1, Math.min(4, Math.round(x * 20) / 20)) })
  const handle = (
    <DraggableLine
      colour={tk.tab3}
      axis="x"
      value={LOG_LAMBDAS[j]}
      onChange={setLambda}
      min={-1}
      max={4}
      step={0.05}
      label="λ"
    />
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="One path, three parameters"
      caption={`A linear model $y = 2x_1 + 0.6x_2 + \\sigma\\varepsilon$ with $n = ${N}$ points and two standard normal features of correlation $\\rho$, fitted by ridge or the lasso along a grid of penalties $\\lambda$ (loss written as the residual sum of squares). Left: the solution path in the coefficient plane (blue), from the least-squares fit ($\\lambda$ near 0) to the origin, with the ball $\\Omega(w) \\le t(\\lambda)$ (orange, dashed) whose surface the current solution (ink diamond) lies on, and the true coefficients (grey). Middle: the budget $t(\\lambda) = \\Omega(\\hat w_\\lambda)$ falls as $\\lambda$ grows. Right: the training loss $\\delta(\\lambda)$ rises, and the dashed line marks $n\\sigma^2$, the level the discrepancy principle aims for. Each $\\lambda$ is one budget and one loss level: the Ivanov problem with budget $t(\\lambda)$ and the Morozov problem with level $\\delta(\\lambda)$ return the same point. The readout checks that the slope $-\\Delta\\delta/\\Delta t$ between neighbouring grid points equals $\\lambda$. Drag the vertical line in the middle or right panel to move $\\lambda$.`}
      controls={
        <>
          <Select label="penalty" value={state.penalty} options={PENALTIES} onChange={(x) => set({ penalty: x })} />
          <NumberField
            label="feature correlation $\rho$"
            value={state.correlation}
            onChange={(x) => set({ correlation: x })}
            min={-0.9}
            max={0.9}
            step={0.05}
          />
          <NumberField
            label="noise $\sigma$"
            value={state.noise}
            onChange={(x) => set({ noise: x })}
            min={0.2}
            max={3}
            step={0.1}
          />
          <NumberField
            label="dataset"
            value={state.seed}
            onChange={(x) => set({ seed: x })}
            min={1}
            max={999}
            integer
          />
          <NumberField
            label="$\log_{10}$ penalty $\lambda$"
            value={state.logLambda}
            onChange={(x) => set({ logLambda: x })}
            min={-1}
            max={4}
            step={0.05}
          />
        </>
      }
      readouts={[
        { label: '$\\lambda$', value: fmt(LAMBDAS[j]) },
        { label: 'solution $\\hat{w}_\\lambda$', value: `(${fmt(w[0])}, ${fmt(w[1])})` },
        { label: 'budget $t(\\lambda)$ / loss $\\delta(\\lambda)$', value: `${fmt(t)} / ${fmt(v.loss[j])}` },
        { label: 'price $-\\Delta\\delta/\\Delta t$ along the path', value: fmt(price) },
        {
          label: '$\\lambda$ where $\\delta$ reaches $n\\sigma^2$ (Morozov)',
          value: morozov > 0 ? fmt(LAMBDAS[morozov]) : morozov === 0 ? `below ${fmt(LAMBDAS[0])}` : 'not reached',
        },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-3">
        <ResponsiveChart className="min-w-0" aspect={240 / 280} build={buildCoefficients} />
        <ResponsiveChart className="min-w-0" aspect={240 / 280} build={buildBudget} overlay={handle} />
        <ResponsiveChart className="min-w-0" aspect={240 / 280} build={buildLoss} overlay={handle} />
      </div>
    </FigureFrame>
  )
}
