import { useCallback, useEffect, useMemo, useState } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import { extentOf, padRange, type Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useTokens } from 'omai-render/react'
import { meanSquaredError } from 'omai-engine/metrics'
import {
  centre,
  designOf,
  interceptFor,
  linearPredictor,
  matrixTensor,
  maximiseEvidence,
  ridgeLoo,
} from 'omai-engine/linear'
import { item, tensor, variance } from 'omai-engine/tensor'
import { design, drawData, fmt, linearEvidence } from '../_shared/blr'

const LOG_LAMBDAS = Array.from({ length: 33 }, (_, i) => -6 + i * 0.25)
const LAMBDAS = LOG_LAMBDAS.map((l) => 10 ** l)

/** The value once it has stopped changing for `ms` milliseconds: heavy work runs once a control is released. */
function useSettled<T>(value: T, ms = 200): T {
  const [settled, setSettled] = useState(value)
  useEffect(() => {
    const id = setTimeout(() => setSettled(value), ms)
    return () => clearTimeout(id)
  }, [value, ms])
  return settled
}

/** A range that only grows while `key` stays the same, and starts again from `fit` when it changes. */
function useHeldRange(fit: readonly [number, number], key: string): [number, number] {
  const [held, setHeld] = useState({ key, range: [fit[0], fit[1]] as [number, number] })
  const next: [number, number] =
    held.key === key ? [Math.min(held.range[0], fit[0]), Math.max(held.range[1], fit[1])] : [fit[0], fit[1]]
  if (held.key !== key || next[0] !== held.range[0] || next[1] !== held.range[1]) setHeld({ key, range: next })
  return next
}

/** Whole decades around positive values, for a held log axis. */
function decades(values: readonly number[]): [number, number] {
  const [lo, hi] = extentOf(values.filter((v) => v > 0)) ?? [0.1, 1]
  return [10 ** Math.floor(Math.log10(lo)), 10 ** Math.ceil(Math.log10(hi))]
}

/**
 * Empirical Bayes for a ridge penalty: MacKay's evidence maximisation on a polynomial design, beside leave-one-out
 * cross-validation of the same ridge fits and their true test error on a large fresh sample.
 */
export function EvidenceAgainstCrossValidation() {
  const tk = useTokens()
  const [n, setN] = useState(30)
  const [degree, setDegree] = useState(9)
  const [noise, setNoise] = useState(0.3)
  const [seed, setSeed] = useState(1)
  const latest = useMemo(() => ({ n, degree, noise, seed }), [n, degree, noise, seed])
  const settled = useSettled(latest)
  const stale = settled !== latest
  const v = useMemo(() => {
    const { n, degree, noise, seed } = settled
    const data = drawData(`eb/${seed}`, n, noise)
    const fresh = drawData('eb/fresh', 2000, noise)
    const { X, map } = design(data.x, degree, false)
    const Xf = map(fresh.x)
    // An unpenalised intercept: the evidence of the centred design and target, with n still the number of rows.
    const c = centre(designOf({ x: X, y: data.y }, 'eb'), true)
    const Xc = matrixTensor(c.x, n, X.shape[1] ?? 0)
    const yc = tensor(Array.from(c.y))
    // MacKay's updates from alpha = 1 and beta = 1 / var(y), with scikit-learn's budget of 300 updates.
    const eb = maximiseEvidence(
      designOf({ x: Xc, y: yc }, 'eb'),
      { alpha: 1, beta: 1 / item(variance(data.y)) },
      { maxIter: 300 },
    )
    const testError = (coef: readonly number[]) =>
      meanSquaredError(fresh.y, linearPredictor(Xf, coef, interceptFor(c, coef), 'eb')).estimate.value
    const evidence: number[] = []
    const truth: number[] = []
    for (const lambda of LAMBDAS) {
      const ev = linearEvidence(Xc, yc, lambda * eb.beta, eb.beta)
      evidence.push(ev.logEvidence)
      truth.push(testError(ev.posterior.mean))
    }
    // Ridge leave-one-out with an unpenalised intercept, from one SVD of the centred design.
    const cv = ridgeLoo({ x: X, y: data.y }, LAMBDAS)
    return {
      evidence,
      truth,
      loo: [...cv.loo],
      bestLoo: LAMBDAS.indexOf(cv.bestLoo),
      eb: {
        logLambda: Math.log10(eb.alpha / eb.beta),
        sd: 1 / Math.sqrt(eb.beta),
        gamma: eb.gamma,
        steps: eb.iterations,
        truth: testError(eb.posterior.mean),
      },
    }
  }, [settled])
  const bestTruth = v.truth.reduce((b, x, i) => (x < v.truth[b] ? i : b), 0)
  const key = `${settled.n}/${settled.degree}/${settled.noise}/${settled.seed}`
  const evidenceRange = useHeldRange(padRange(extentOf(v.evidence) ?? [-1, 1], 0.05), key)
  const errorRange = useHeldRange(decades([...v.loo, ...v.truth]), key)
  const vline = (x: number, range: readonly [number, number]) => ({ x: [x, x], y: [range[0], range[1]] })
  const buildEvidence = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'log evidence', x: LOG_LAMBDAS, y: v.evidence, colour: tk.tab0, opacity: stale ? 0.4 : 1 },
            { name: 'empirical Bayes λ', ...vline(v.eb.logLambda, evidenceRange), colour: tk.fg, dash: 'dashed' },
          ]),
        ],
        {
          figure: fig,
          title: 'log evidence at the estimated noise level',
          x: { label: 'log₁₀ ridge penalty λ = α/β', limits: [-6, 2] },
          y: { label: 'log evidence (nats)', limits: evidenceRange },
        },
      ),
    [v, evidenceRange, stale, tk],
  )
  const buildErrors = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'leave-one-out error', x: LOG_LAMBDAS, y: v.loo, colour: tk.tab1, opacity: stale ? 0.4 : 1 },
            {
              name: 'true error',
              x: LOG_LAMBDAS,
              y: v.truth,
              colour: tk.tab2,
              dash: 'dashed',
              opacity: stale ? 0.4 : 1,
            },
            { name: 'empirical Bayes λ', ...vline(v.eb.logLambda, errorRange), colour: tk.fg, dash: 'dashed' },
          ]),
        ],
        {
          figure: fig,
          title: 'cross-validation and the truth',
          x: { label: 'log₁₀ ridge penalty λ = α/β', limits: [-6, 2] },
          y: { label: 'mean squared error (log scale)', scale: 'log', limits: errorRange },
        },
      ),
    [v, errorRange, stale, tk],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="The evidence and cross-validation choose a ridge penalty"
      caption="A polynomial of the chosen degree fitted to n points of y = sin(πx) + σε by Bayesian linear regression with an unpenalised intercept; the posterior mean is the ridge fit with penalty λ = α/β. Left: the log evidence against the penalty, with the noise precision β held at its empirical Bayes value; the vertical line marks the penalty that MacKay's updates reach by maximising over both precisions. Right: the leave-one-out error of the same ridge fits and their true error on 2,000 fresh points, with the empirical Bayes penalty marked. Both criteria usually land near the minimum of the true error. With few points and a high degree, change the dataset to see the evidence and leave-one-out disagree, each in its own direction."
      controls={
        <>
          <NumberField
            label="data points n"
            value={n}
            onChange={setN}
            min={10}
            max={300}
            integer
            ladder={[15, 30, 100, 300]}
            slider={false}
          />
          <NumberField
            label="polynomial degree"
            value={degree}
            onChange={setDegree}
            min={2}
            max={15}
            integer
            ladder={[5, 9, 12]}
            slider={false}
          />
          <NumberField
            label="noise σ"
            value={noise}
            onChange={setNoise}
            min={0.05}
            max={1}
            step={0.05}
            slider={false}
          />
          <NumberField label="dataset" value={seed} onChange={setSeed} min={1} max={999} integer slider={false} />
        </>
      }
      readouts={[
        {
          label: 'log₁₀ λ by empirical Bayes / leave-one-out',
          value: `${fmt(v.eb.logLambda)} / ${LOG_LAMBDAS[v.bestLoo]}`,
        },
        { label: 'log₁₀ λ with the smallest true error', value: `${LOG_LAMBDAS[bestTruth]}` },
        {
          label: 'true error at the empirical Bayes / leave-one-out choice',
          value: `${fmt(v.eb.truth)} / ${fmt(v.truth[v.bestLoo])}`,
        },
        { label: 'noise sd estimated by empirical Bayes (true σ)', value: `${fmt(v.eb.sd)} (${settled.noise})` },
        {
          label: `effective parameters γ of ${settled.degree}, after MacKay steps`,
          value: `${fmt(v.eb.gamma)}, ${v.eb.steps}`,
        },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" aspect={360 / 280} build={buildEvidence} />
        <ResponsiveChart className="min-w-0" aspect={360 / 280} build={buildErrors} />
      </div>
    </FigureFrame>
  )
}
