import { useCallback, useEffect, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, Player, ResponsiveChart, useParams, usePlayback, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { adjustPriors, emPriorAdjustmentAlgorithm } from 'omai-engine/learn'
import { Generator, keyFromPath } from 'omai-engine/random'
import { linspace, toFlat } from 'omai-engine/tensor'
import { iterate } from 'omai-engine/trace'
import { posterior, rates, scoreForPosterior } from '../_shared/binormal'

const N = 5000
const ITERATIONS = 30
const S = toFlat(linspace(-4, 6, 201))
const ITS = Array.from({ length: ITERATIONS + 1 }, (_, i) => i)
/** Eight frames an EM iteration, the estimate interpolated between iterations. */
const PER_ITERATION = 8
const FRAMES = ITERATIONS * PER_ITERATION + 1

/** Two-class probability rows [1 − p, p]. */
const rowsOf = (ps: readonly number[]) => ps.map((p) => [1 - p, p])

/**
 * Label shift between training and deployment. A calibrated classifier for the training prior scores an unlabelled
 * deployment sample; EM re-estimates the deployment prior (Saerens et al.), and black-box shift estimation inverts the
 * classifier's confusion rates (Lipton et al.).
 */
export function PriorShiftEm() {
  const tk = useTokens()
  const { values: state, set } = useParams({ piTrain: 0.5, piNew: 0.1, d: 1.5, seed: 1 })

  const result = useMemo(() => {
    const g = new Generator(keyFromPath(0, state.seed))
    const u = toFlat(g.uniform([N]))
    const z = toFlat(g.normal([N]))
    const y = u.map((v): number => (v < state.piNew ? 1 : 0))
    const s = z.map((v, i) => (y[i] === 1 ? state.d : 0) + v)
    const p = s.map((v) => posterior(v, state.piTrain, state.d))
    const naive = p.reduce((a, b) => a + b, 0) / N
    // EM (Saerens et al.): the E-step adjusts every posterior to the current prior estimate, the M-step sets the prior
    // to their mean. State 0 is the training prior; a run that settles early holds its last value.
    const em = emPriorAdjustmentAlgorithm([1 - state.piTrain, state.piTrain], rowsOf(p), { tol: 1e-300 })
    const trace = Array.from(iterate(em, { maxSteps: ITERATIONS }), (st) => st.state.priors[1])
    while (trace.length < ITERATIONS + 1) trace.push(trace[trace.length - 1])
    const est = trace[ITERATIONS]
    // BBSE with hard predictions at p ≥ 0.5; the rates are those of the training population.
    const t = scoreForPosterior(0.5, state.piTrain, state.d)
    const { tpr, fpr } = rates(t, state.d)
    const predictedPositive = s.filter((v) => v >= t).length / N
    const bbse = Math.min(1, Math.max(0, (predictedPositive - fpr) / (tpr - fpr)))
    const actual = y.reduce((a, b) => a + b, 0) / N
    return { trace, est, naive, bbse, actual }
  }, [state.seed, state.piTrain, state.piNew, state.d])

  const playback = usePlayback(FRAMES, { fps: 60 })
  const { pause, seek } = playback
  // A new sample opens at iteration 0, the training prior.
  useEffect(() => {
    pause()
    seek(0)
  }, [result, pause, seek])
  const u = playback.frame / PER_ITERATION
  const k = Math.min(Math.floor(u), ITERATIONS)
  const now = result.trace[k] + (u - k) * ((result.trace[Math.min(k + 1, ITERATIONS)] ?? 0) - result.trace[k])

  const buildTrace = useCallback(
    (fig: Figure) => {
      const flat = (v: number) => [v, v]
      return cartesian(
        [
          lines([
            {
              name: 'EM estimate',
              x: [...ITS.slice(0, k + 1), u],
              y: [...result.trace.slice(0, k + 1), now],
              colour: tk.tab0,
            },
            {
              name: 'mean of unadjusted posteriors',
              x: [0, ITERATIONS],
              y: flat(result.naive),
              colour: tk.tab1,
              dash: 'dashed',
            },
            { name: 'BBSE estimate', x: [0, ITERATIONS], y: flat(result.bbse), colour: tk.tab3, dash: 'dashed' },
            { name: 'true deployment prior', x: [0, ITERATIONS], y: flat(state.piNew), colour: tk.fg, dash: 'dashed' },
          ]),
          points([{ name: 'current estimate', x: [u], y: [now], colour: tk.fg, symbol: 'diamond', size: 9 }]),
        ],
        {
          figure: fig,
          x: { label: 'EM iteration', limits: [0, ITERATIONS] },
          y: { label: 'estimated prior', limits: [0, 0.6] },
        },
      )
    },
    [result, state.piNew, k, u, now, tk],
  )

  const buildPosterior = useCallback(
    (fig: Figure) => {
      const training = S.map((v) => posterior(v, state.piTrain, state.d))
      const adjusted = toFlat(
        adjustPriors(rowsOf(training), [1 - state.piTrain, state.piTrain], [1 - now, now]),
      ).filter((_, i) => i % 2 === 1)
      return cartesian(
        [
          lines([
            { name: 'training posterior', x: S, y: training, colour: tk.tab1 },
            { name: 'adjusted with EM prior', x: S, y: adjusted, colour: tk.tab0 },
            {
              name: 'true deployment posterior',
              x: S,
              y: S.map((v) => posterior(v, state.piNew, state.d)),
              colour: tk.fg,
              dash: 'dashed',
            },
          ]),
        ],
        { figure: fig, x: { label: 'score $s$', limits: [-4, 6] }, y: { label: '$P(y = 1 \\mid s)$', limits: [0, 1] } },
      )
    },
    [state.piTrain, state.piNew, state.d, now, tk],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      playback={playback}
      title="Estimating the deployment prior"
      caption={`A classifier is calibrated for the training prior. It scores ${N} unlabelled deployment cases drawn at a different prior. The mean of its posteriors is pulled towards the training prior. EM alternates between adjusting every posterior to the current estimate and averaging them, and converges to the maximum-likelihood prior. BBSE inverts the classifier's true- and false-positive rates. Right: the posterior before and after adjustment to the current EM estimate. Play to watch EM move the estimate (diamond) and the adjusted posterior iteration by iteration.`}
      controls={
        <>
          <NumberField
            label="training prior"
            value={state.piTrain}
            onChange={(v) => set({ piTrain: v })}
            min={0.05}
            max={0.5}
            step={0.01}
          />
          <NumberField
            label="deployment prior"
            value={state.piNew}
            onChange={(v) => set({ piNew: v })}
            min={0.01}
            max={0.5}
            step={0.01}
          />
          <NumberField
            label="separation $d$"
            value={state.d}
            onChange={(v) => set({ d: v })}
            min={0.5}
            max={4}
            step={0.1}
          />
          <NumberField label="seed" value={state.seed} onChange={(v) => set({ seed: v })} min={0} step={1} integer />
          <div className="w-full">
            <Player
              controller={playback}
              stamp={(f) => `EM iteration ${Math.min(Math.floor(f / PER_ITERATION), ITERATIONS)}`}
            />
          </div>
        </>
      }
      readouts={[
        { label: 'positives in sample', value: formatNumber(result.actual) },
        { label: 'EM (current iteration)', value: formatNumber(now) },
        { label: 'BBSE', value: formatNumber(result.bbse) },
        { label: 'mean unadjusted posterior', value: formatNumber(result.naive) },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" aspect={720 / 280} narrowAspect={350 / 280} build={buildTrace} />
        <ResponsiveChart className="min-w-0" aspect={720 / 280} narrowAspect={350 / 280} build={buildPosterior} />
      </div>
    </FigureFrame>
  )
}
