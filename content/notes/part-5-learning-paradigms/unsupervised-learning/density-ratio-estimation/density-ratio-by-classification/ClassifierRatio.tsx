import { useCallback, useEffect, useMemo } from 'react'
import { cartesian, lines, points as pointLayer } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  FigureFrame,
  NumberField,
  Player,
  ResponsiveChart,
  useParams,
  usePlayback,
  useTokens,
  Select,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { expit } from 'omai-engine/numerics/special'
import { item, linspace, toFlat } from 'omai-engine/tensor'
import {
  classifierLogRatio,
  classifierTrace,
  drawSamples,
  featureRows,
  logRatio,
  pickCentres,
  ratioErrors,
  type Features,
  type Shift,
} from '../_shared/ratio'

const LO = -4
const HI = 5
const X = toFlat(linspace(LO, HI, 241))
const SIGMA = 0.6
const CENTRES = 15

const FEATURES: { value: Features; label: string }[] = [
  { value: 'linear', label: 'linear: 1, $x$' },
  { value: 'quadratic', label: 'quadratic: 1, $x$, $x^2$' },
  { value: 'kernel', label: `${CENTRES} Gaussian bumps` },
]

/**
 * Logistic regression between a sample from p (label 1) and a sample from q (label 0), trained by gradient descent and
 * scrubbed step by step. The classifier's log odds, shifted by log(n_q/n_p), is the estimate of log r(x).
 */
export function ClassifierRatio() {
  const t = useTokens()
  const { values, set } = useParams({
    features: 'quadratic' as Features,
    mean: 1,
    sd: 0.6,
    np: 100,
    nq: 200,
    lambda: 0.001,
    steps: 150,
    seed: 1,
  })
  const { features, mean, sd, np, nq, lambda, steps, seed } = values
  const shift: Shift = useMemo(() => ({ mean, sd }), [mean, sd])

  const run = useMemo(() => {
    const { xp, xq } = drawSamples(seed, np, nq, shift)
    const centres = pickCentres(
      [...xp, ...xq].sort((a, b) => a - b),
      CENTRES,
    )
    const rows = (xs: readonly number[]) => featureRows(xs, features, centres, SIGMA)
    const tr = classifierTrace(rows(xp), rows(xq), lambda, steps)
    return { xp, xq, grid: rows(X), tr }
  }, [seed, np, nq, shift, features, lambda, steps])

  // The walk-through restarts at step 0 whenever the run changes.
  const pb = usePlayback(run.tr.weights.length, { fps: 60 })
  const { pause, seek } = pb
  useEffect(() => {
    pause()
    seek(0)
  }, [run, pause, seek])
  const k = Math.min(pb.frame, run.tr.weights.length - 1)
  const w = run.tr.weights[k]

  const logR = useMemo(() => classifierLogRatio(run.grid, w, np, nq), [run, w, np, nq])
  const truth = useMemo(() => X.map((x) => logRatio(x, shift)), [shift])
  // The classifier's probability that x came from p, and the Bayes-optimal one for these sample sizes.
  const prob = useMemo(() => logR.map((l) => item(expit(l + Math.log(np / nq)))), [logR, np, nq])
  const bayes = useMemo(() => truth.map((l) => item(expit(l + Math.log(np / nq)))), [truth, np, nq])
  const errors = ratioErrors(X, logR, shift)

  // Labels on the probability chart: 1 for the p sample, 0 for the q sample, spread a little so the points separate.
  const jitter = (i: number) => 0.04 * Math.sin(12.9898 * i)

  const buildProb = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          pointLayer([
            {
              name: 'from $q$ (label 0)',
              x: run.xq,
              y: run.xq.map((_, i) => jitter(i)),
              colour: t.tab0,
              size: 4,
              opacity: 0.6,
            },
            {
              name: 'from $p$ (label 1)',
              x: run.xp,
              y: run.xp.map((_, i) => 1 + jitter(i + 7)),
              colour: t.tab1,
              size: 4,
              opacity: 0.6,
            },
          ]),
          lines([
            { name: 'best possible', x: X, y: bayes, colour: t.fg, width: 2, dash: 'dashed' },
            { name: 'classifier', x: X, y: prob, colour: t.tab2, width: 3 },
          ]),
        ],
        {
          figure: fig,
          x: { label: '$x$', limits: [LO, HI] },
          y: { label: '$P(\\text{from } p \\mid x)$', limits: [-0.1, 1.1] },
        },
      ),
    [run, bayes, prob, t],
  )

  const buildLog = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: '$\\log r(x)$', x: X, y: truth, colour: t.fg, width: 2, dash: 'dashed' },
            { name: '$\\log \\hat{r}(x)$', x: X, y: logR, colour: t.tab2, width: 3 },
          ]),
        ],
        { figure: fig, x: { label: '$x$', limits: [LO, HI] }, y: { label: '$\\log r(x)$', limits: [-8, 4] } },
      ),
    [truth, logR, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="A classifier between the two samples"
      caption="Left: the sample from $p$ at label 1 and the sample from $q$ at label 0, the trained classifier's probability that a point came from $p$, and the best possible one for these sample sizes (dashed). Right: the classifier's log odds plus $\log(n_q/n_p)$, which estimates $\log r(x)$, against the truth. Play to watch gradient descent fit it. Two Gaussians have a quadratic log ratio, so quadratic features can match it exactly; linear features can only draw a straight line, and Gaussian bumps fit it where the data are and flatten beyond them."
      playback={pb}
      controls={
        <div className="flex w-full flex-col gap-3">
          <div className="flex flex-wrap items-end gap-3">
            <Select
              label="features $\phi(x)$"
              width="auto"
              value={features}
              options={FEATURES}
              onChange={(v) => set({ features: v })}
            />
            <NumberField
              label="mean of $p$"
              value={mean}
              onChange={(v) => set({ mean: v })}
              min={-2}
              max={3}
              step={0.05}
            />
            <NumberField
              label="standard deviation of $p$"
              value={sd}
              onChange={(v) => set({ sd: v })}
              min={0.3}
              max={1.6}
              step={0.05}
            />
            <NumberField
              label="points from $p$"
              value={np}
              onChange={(v) => set({ np: v })}
              min={10}
              max={1000}
              integer
              ladder={[30, 100, 1000]}
            />
            <NumberField
              label="points from $q$"
              value={nq}
              onChange={(v) => set({ nq: v })}
              min={10}
              max={1000}
              integer
              ladder={[30, 200, 1000]}
            />
            <NumberField
              label="L2 penalty $\lambda$"
              value={lambda}
              onChange={(v) => set({ lambda: v })}
              min={0}
              max={1}
              step={0.001}
              ladder={[0, 0.001, 0.1]}
            />
            <NumberField
              label="gradient steps"
              value={steps}
              onChange={(v) => set({ steps: v })}
              min={10}
              max={2000}
              integer
              ladder={[50, 150, 1000]}
            />
            <NumberField label="seed" value={seed} onChange={(v) => set({ seed: v })} min={0} max={999} integer />
          </div>
          <Player controller={pb} stamp={(f) => `step ${run.tr.index[Math.min(f, run.tr.index.length - 1)]}`} />
        </div>
      }
      readouts={[
        { label: 'step', value: String(run.tr.index[k]) },
        { label: 'penalised log loss', value: formatNumber(run.tr.loss[k]) },
        {
          label: 'squared error $\\frac{1}{2} \\mathbb{E}_q[(\\hat{r} - r)^2]$',
          value: formatNumber(errors.squared),
        },
        { label: 'KL error', value: formatNumber(errors.kl) },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" aspect={720 / 300} narrowAspect={350 / 300} build={buildProb} />
        <ResponsiveChart className="min-w-0" aspect={720 / 300} narrowAspect={350 / 300} build={buildLog} />
      </div>
    </FigureFrame>
  )
}
