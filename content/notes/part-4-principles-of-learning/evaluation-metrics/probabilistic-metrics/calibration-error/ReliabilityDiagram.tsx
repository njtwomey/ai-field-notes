import { useCallback, useMemo } from 'react'
import {
  brierScoreLoss,
  calibrationCurve,
  expectedCalibrationError,
  logLoss,
  maximumCalibrationError,
} from 'omai-engine/metrics'
import { expit } from 'omai-engine/numerics/special'
import { Generator, keyFromPath } from 'omai-engine/random'
import { histogram as binCounts } from 'omai-engine/stats'
import { item, toFlat } from 'omai-engine/tensor'
import { cartesian, histogram, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'

const sigmoid = (z: number) => item(expit(z))

/**
 * A simulated binary classifier with known true probabilities q = σ(z), z ~ N(0, 1.5²), labels y ~ Bernoulli(q), and
 * reported probabilities p = σ(k z + b): k > 1 is overconfident, k < 1 underconfident, b shifts every prediction. The
 * reliability diagram bins p and compares the mean prediction with the observed frequency in each bin.
 */
export function ReliabilityDiagram() {
  const tk = useTokens()
  const { values, set } = useParams({ k: 2, b: 0, bins: 10, n: 2000, seed: 1 })
  const { k, b, bins, n, seed } = values

  const r = useMemo(() => {
    const g = new Generator(keyFromPath(0, seed))
    const ys: number[] = []
    const ps: number[] = []
    for (let i = 0; i < n; i++) {
      const z = 1.5 * item(g.normal([]))
      ys.push(item(g.uniform([])) < sigmoid(z) ? 1 : 0)
      ps.push(sigmoid(k * z + b))
    }
    const curve = calibrationCurve(ys, ps, { nBins: bins })
    // The centres of the non-empty bins, in the order calibrationCurve reports them.
    const counts = toFlat(binCounts(ps, { bins, range: [0, 1] }).counts)
    const centres = counts.flatMap((c, j) => (c > 0 ? [(j + 0.5) / bins] : []))
    return {
      ece: expectedCalibrationError(ys, ps, { nBins: bins }).estimate.value,
      mce: maximumCalibrationError(ys, ps, { nBins: bins }).estimate.value,
      logLoss: logLoss(ys, ps).estimate.value,
      brier: brierScoreLoss(ys, ps).estimate.value,
      centres,
      observed: toFlat(curve.probTrue),
      predicted: toFlat(curve.probPred),
    }
  }, [k, b, bins, n, seed])

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name: 'perfect calibration',
              x: [0, 1],
              y: [0, 1],
              colour: tk.muted,
              dash: 'dashed',
              width: 1,
              opacity: 0.7,
            },
          ]),
          ...(r.centres.length > 0
            ? [
                histogram(r.centres, {
                  bins: r.centres.flatMap((c) => [c - 0.45 / bins, c + 0.45 / bins]),
                  weights: r.observed,
                  name: 'observed frequency',
                  colour: tk.tab0,
                  opacity: 0.85,
                }),
                points([
                  { name: 'mean prediction in bin', x: r.centres, y: r.predicted, colour: tk.fg, symbol: 'diamond' },
                ]),
              ]
            : []),
        ],
        {
          figure: fig,
          aspect: 'equal',
          x: { label: 'predicted probability', limits: [0, 1] },
          y: { label: 'frequency of positives', limits: [0, 1] },
        },
      ),
    [r, bins, tk],
  )

  const intField = (
    label: string,
    value: number,
    min: number,
    max: number,
    step: number,
    onChange: (v: number) => void,
  ) => (
    <NumberField
      label={label}
      value={value}
      onChange={onChange}
      min={min}
      max={max}
      step={step}
      integer
      slider={false}
      format={(v) => String(v)}
    />
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Reliability diagram and expected calibration error"
      caption="A classifier reports p = σ(k·z + b) where the true probability is σ(z). Bars show the observed frequency of positives in each bin of p; diamonds show the mean prediction in the bin. Where they differ the classifier is miscalibrated. k > 1 makes it overconfident (bars flatter than the diagonal), k < 1 underconfident, and b biases every prediction. At k = 1, b = 0 the model is calibrated and the remaining ECE is sampling noise, which grows with more bins and fewer cases."
      controls={
        <>
          <NumberField
            label="sharpness k"
            value={k}
            onChange={(v) => set({ k: v })}
            min={0.3}
            max={3}
            step={0.05}
            slider={false}
          />
          <NumberField
            label="bias b"
            value={b}
            onChange={(v) => set({ b: v })}
            min={-2}
            max={2}
            step={0.05}
            slider={false}
          />
          {intField('bins', bins, 3, 20, 1, (v) => set({ bins: v }))}
          {intField('cases', n, 200, 5000, 100, (v) => set({ n: v }))}
          {intField('seed', seed, 1, 30, 1, (v) => set({ seed: v }))}
        </>
      }
      readouts={[
        { label: 'ECE', value: formatNumber(r.ece) },
        { label: 'MCE', value: formatNumber(r.mce) },
        { label: 'log loss', value: formatNumber(r.logLoss) },
        { label: 'Brier score', value: formatNumber(r.brier) },
      ]}
    >
      <div className="mx-auto w-full max-w-xl">
        <ResponsiveChart square build={build} />
      </div>
    </FigureFrame>
  )
}
