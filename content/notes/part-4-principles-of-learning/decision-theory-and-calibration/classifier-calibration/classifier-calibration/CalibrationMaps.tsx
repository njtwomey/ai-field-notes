import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { Choice, FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { brentq } from 'omai-engine/numerics/roots'
import { Generator, keyFromPath } from 'omai-engine/random'
import { item, linspace, toFlat } from 'omai-engine/tensor'
import { expit, fitBeta, fitIsotonic, fitPlatt, logLoss, logit } from '../../_shared/calibration'

type Distortion = 'calibrated' | 'overconfident' | 'underconfident' | 'shifted' | 'wavy'
const DISTORTIONS: { value: Distortion; label: string }[] = [
  { value: 'calibrated', label: 'none' },
  { value: 'overconfident', label: 'over' },
  { value: 'underconfident', label: 'under' },
  { value: 'shifted', label: 'shifted' },
  { value: 'wavy', label: 'wavy' },
]
const GRID = toFlat(linspace(0.005, 0.995, 100))
const TEST = 4000
const BINS = 10

/** The raw score a model reports for a case whose true probability is q. Every distortion is increasing in q. */
function distort(kind: Distortion, q: number): number {
  switch (kind) {
    case 'calibrated':
      return q
    case 'overconfident':
      return expit(2.5 * logit(q))
    case 'underconfident':
      return expit(0.45 * logit(q))
    case 'shifted':
      return expit(logit(q) + 1.2)
    case 'wavy':
      return q + 0.04 * Math.sin(6 * Math.PI * q)
  }
}

/** The true calibration map: the q whose distorted score is s, a root of distort(q) − s (distortions are increasing). */
function trueMap(kind: Distortion, s: number): number {
  const lo = 1e-9
  const hi = 1 - 1e-9
  const g = (q: number) => distort(kind, q) - s
  if (g(lo) >= 0) return lo
  if (g(hi) <= 0) return hi
  return brentq(g, lo, hi).root
}

function sample(kind: Distortion, n: number, seed: number) {
  const g = new Generator(keyFromPath(0, seed))
  const scores: number[] = []
  const labels: boolean[] = []
  for (let i = 0; i < n; i++) {
    const q = expit(1.5 * item(g.normal([])))
    labels.push(item(g.uniform([])) < q)
    scores.push(Math.min(1 - 1e-6, Math.max(1e-6, distort(kind, q))))
  }
  return { scores, labels }
}

/**
 * Logistic (Platt), isotonic and beta calibration maps fitted to the same calibration set, drawn over the raw score,
 * against the true calibration map of a simulated miscalibrated model. The test set is fixed; the calibration set size
 * and the model's distortion are chosen by the reader.
 */
export function CalibrationMaps() {
  const { values: state, set } = useParams({ kind: 'overconfident' as Distortion, n: 300, seed: 1 })

  const r = useMemo(() => {
    const cal = sample(state.kind, state.n, 100 + state.seed)
    const test = sample(state.kind, TEST, 7)
    const platt = fitPlatt(cal.scores, cal.labels)
    const iso = fitIsotonic(cal.scores, cal.labels)
    const beta = fitBeta(cal.scores, cal.labels)
    const loss = (f: (s: number) => number) => logLoss(test.scores.map(f), test.labels)
    // Reliability of the raw scores on the calibration set, equal-width bins, plotted at the mean score in each bin.
    const sumS = new Array<number>(BINS).fill(0)
    const sumY = new Array<number>(BINS).fill(0)
    const count = new Array<number>(BINS).fill(0)
    cal.scores.forEach((s, i) => {
      const b = Math.min(BINS - 1, Math.floor(s * BINS))
      sumS[b] += s
      sumY[b] += cal.labels[i] ? 1 : 0
      count[b]++
    })
    const bins = count.flatMap((c, b) => (c ? [{ x: sumS[b] / c, y: sumY[b] / c }] : []))
    return {
      truth: GRID.map((s) => trueMap(state.kind, s)),
      platt: GRID.map(platt),
      iso: GRID.map(iso),
      beta: GRID.map(beta),
      bins,
      losses: {
        raw: loss((s) => s),
        platt: loss(platt),
        iso: loss(iso),
        beta: loss(beta),
        truth: loss((s) => trueMap(state.kind, s)),
      },
    }
  }, [state.kind, state.n, state.seed])

  const t = useTokens()
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([{ name: 'identity', x: [0, 1], y: [0, 1], colour: t.muted, width: 1, opacity: 0.7, dash: 'dashed' }]),
          points([
            {
              name: 'binned frequency',
              x: r.bins.map((b) => b.x),
              y: r.bins.map((b) => b.y),
              colour: t.muted,
              opacity: 0.7,
            },
          ]),
          lines([
            { name: 'true map', x: GRID, y: r.truth, colour: t.fg, width: 2 },
            { name: 'logistic (Platt)', x: GRID, y: r.platt, colour: t.tab0, width: 2 },
            { name: 'isotonic', x: GRID, y: r.iso, colour: t.tab1, width: 2 },
            { name: 'beta', x: GRID, y: r.beta, colour: t.tab2, width: 2 },
          ]),
        ],
        {
          figure: fig,
          aspect: 'equal',
          x: { label: 'raw score s', limits: [0, 1] },
          y: { label: 'calibrated probability', limits: [0, 1] },
        },
      ),
    [r, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Three calibration maps on the same data"
      caption="A simulated model reports a distorted version of each case's true probability. The thick line is the true calibration map from raw score to probability; dots are the observed frequencies of the calibration set in ten bins. Logistic (Platt) calibration fits a sigmoid in the score, isotonic calibration a step function, beta calibration the family σ(a ln s − b ln(1 − s) + c). Log losses are on a separate test set of 4000 cases. Try a calibrated model: beta and isotonic stay near the diagonal, logistic cannot. Shrink the calibration set to see isotonic overfit."
      controls={
        <>
          <Choice
            label="model distortion"
            value={state.kind}
            options={DISTORTIONS}
            onChange={(v) => set({ kind: v })}
          />
          <NumberField
            label="calibration set size"
            value={state.n}
            onChange={(v) => set({ n: v })}
            min={30}
            max={3000}
            step={10}
            integer
            slider={false}
          />
          <NumberField
            label="seed"
            value={state.seed}
            onChange={(v) => set({ seed: v })}
            min={1}
            max={30}
            step={1}
            integer
            slider={false}
          />
        </>
      }
      readouts={[
        { label: 'test log loss: raw', value: formatNumber(r.losses.raw) },
        { label: 'logistic', value: formatNumber(r.losses.platt) },
        { label: 'isotonic', value: formatNumber(r.losses.iso) },
        { label: 'beta', value: formatNumber(r.losses.beta) },
        { label: 'true map', value: formatNumber(r.losses.truth) },
      ]}
    >
      <div className="mx-auto w-full max-w-md">
        <ResponsiveChart square build={build} />
      </div>
    </FigureFrame>
  )
}
