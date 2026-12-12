import { useCallback, useMemo, useState } from 'react'
import { cartesian, histogram, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { ControlPanel, FigureFrame, NumberField, ResponsiveChart, Select, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import {
  betaCalibration,
  histogramBinning,
  isotonicCalibration,
  plattScaling,
  temperatureScaling,
} from 'omai-engine/learn'
import { multinomial } from 'omai-engine/linear'
import { calibrationCurve, expectedCalibrationError, maximumCalibrationError } from 'omai-engine/metrics'
import { categorical, foldIn, keyFromPath, normal } from 'omai-engine/random'
import { histogram as binCounts } from 'omai-engine/stats'
import { argmax, asTensor, item, max, softmax, toArray, toFlat, type TensorLike } from 'omai-engine/tensor'

const fmt = (v: number, digits = 3) => (Number.isFinite(v) ? formatNumber(Number(v.toPrecision(digits))) : '—')
const flat = (t: TensorLike) => toFlat(asTensor(t))

/**
 * A classifier's reported logits with a known truth: true logits z ~ N(0, s² I), labels drawn from softmax(z), and
 * reported logits T z + β (k − (K − 1)/2), so T > 1 is overconfident and β biases the classes.
 */
function classifierOutputs(seed: number, n: number, K: number, temperature: number, bias: number, separation = 1.5) {
  const k = keyFromPath(0, 'calibration/outputs', seed)
  const z = toArray(normal(foldIn(k, 0), [n, K], { scale: separation })) as number[][]
  const truth = toArray(softmax(z, 1)) as number[][]
  const y = truth.map((p, i) => item(categorical(foldIn(foldIn(k, 1), i), p, [])))
  const x = z.map((row) => row.map((v, c) => temperature * v + bias * (c - (K - 1) / 2)))
  return { x, y }
}

/**
 * Dirichlet calibration (Kull et al., 2019) as what it is: a multinomial logistic regression on the log-probabilities,
 * q ↦ softmax(W ln q + b). Fitted without the ODIR penalty; probabilities are clipped before the log.
 */
function dirichletCalibration(probabilities: number[][], labels: number[]) {
  const logs = (rows: number[][]) => rows.map((r) => r.map((v) => Math.log(Math.max(v, 1e-12))))
  const model = multinomial().fit({ x: logs(probabilities), y: labels })
  return { apply: (rows: number[][]) => toArray(model.predictProba(logs(rows))) as number[][] }
}

/** The top-label view of rows of class probabilities: each case's largest probability and whether its class is right. */
function topLabelConfidence(p: TensorLike, labels: number[]) {
  const predicted = toFlat(argmax(p, 1))
  return { confidence: toFlat(max(p, 1)), correct: predicted.map((c, i) => (c === labels[i] ? 1 : 0)) }
}

/** The largest value seen since `key` last changed (an axis top that only grows while the data are the same). */
function useHeldTop(peak: number, key: string): number {
  const [held, setHeld] = useState({ key, top: peak })
  const top = held.key === key ? Math.max(held.top, peak) : peak
  if (held.key !== key || top !== held.top) setHeld({ key, top })
  return top
}

const MAPS = [
  { value: 'temperature', label: 'temperature scaling' },
  { value: 'dirichlet', label: 'Dirichlet calibration' },
  { value: 'histogram', label: 'histogram binning (top label)' },
  { value: 'isotonic', label: 'isotonic (top label)' },
  { value: 'beta', label: 'beta calibration (top label)' },
  { value: 'platt', label: 'Platt scaling (top label)' },
] as const
type MapName = (typeof MAPS)[number]['value']

export function ReliabilityMapsExplorer() {
  const [K, setK] = useState(4)
  const [temperature, setTemperature] = useState(2.5)
  const [map, setMap] = useState<MapName>('temperature')
  const [bins, setBins] = useState(12)

  const n = 2000
  const bias = 0
  const seed = 0

  const r = useMemo(() => {
    const d = classifierOutputs(seed, n, K, temperature, bias)
    const half = Math.floor(n / 2)
    const y = d.y
    const z = d.x
    const calZ = z.slice(0, half)
    const testZ = z.slice(half, n)
    const calY = y.slice(0, half)
    const testY = y.slice(half)
    const calP = softmax(calZ, 1)
    const testP = softmax(testZ, 1)
    const before = topLabelConfidence(testP, testY)
    const cal = topLabelConfidence(calP, calY)
    let after: number[]
    const m = map as MapName
    if (m === 'temperature' || m === 'dirichlet') {
      const P =
        m === 'temperature'
          ? temperatureScaling(calZ, calY).predict(testZ)
          : dirichletCalibration(toArray(calP) as number[][], calY).apply(toArray(testP) as number[][])
      after = topLabelConfidence(P, testY).confidence
    } else {
      const s = flat(cal.confidence)
      const c = flat(cal.correct)
      const t = flat(before.confidence)
      if (m === 'histogram') after = flat(histogramBinning(s, c, { nBins: bins }).predict(t))
      else if (m === 'isotonic') after = flat(isotonicCalibration(s, c).predict(t))
      else if (m === 'beta') after = flat(betaCalibration(s, c).predict(t))
      else after = flat(plattScaling(s, c).predict(t))
    }
    const correct = flat(before.correct)
    const conf = flat(before.confidence)
    return {
      correct,
      conf,
      after,
      dBefore: calibrationCurve(correct, conf, { nBins: bins }),
      dAfter: calibrationCurve(correct, after, { nBins: bins }),
      eceBefore: expectedCalibrationError(correct, conf, { nBins: bins }).estimate.value,
      eceAfter: expectedCalibrationError(correct, after, { nBins: bins }).estimate.value,
      mceBefore: maximumCalibrationError(correct, conf, { nBins: bins }).estimate.value,
      mceAfter: maximumCalibrationError(correct, after, { nBins: bins }).estimate.value,
      accuracy: correct.reduce((a, b) => a + b, 0) / correct.length,
    }
  }, [K, temperature, bias, n, seed, map, bins])

  // The curve holds the non-empty bins only: mean confidence (x) and accuracy (y) of each.
  const valid = (d: typeof r.dBefore) => {
    const x = flat(d.probPred)
    const yv = flat(d.probTrue)
    const keep = x.map((_, i) => Number.isFinite(x[i]) && Number.isFinite(yv[i]))
    return { x: x.filter((_, i) => keep[i]), y: yv.filter((_, i) => keep[i]) }
  }
  const b = valid(r.dBefore)
  const a = valid(r.dAfter)

  const edges = useMemo(() => Array.from({ length: bins + 1 }, (_, k) => k / bins), [bins])
  const peak = useMemo(
    () =>
      Math.max(
        ...flat(binCounts(r.conf, { bins: edges, range: [0, 1] }).counts),
        ...flat(binCounts(r.after, { bins: edges, range: [0, 1] }).counts),
      ),
    [r, edges],
  )
  const countTop = useHeldTop(peak, `${n}/${bins}`)

  const t = useTokens()
  const buildReliability = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'perfect calibration', x: [0, 1], y: [0, 1], colour: t.fg, width: 2, dash: 'dashed' },
            { name: 'before', x: b.x, y: b.y, colour: t.muted, width: 1, opacity: 0.7, markers: true },
            { name: 'after', x: a.x, y: a.y, colour: t.tab0, width: 2.5, markers: true },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'top-label confidence', limits: [0, 1] },
          y: { label: 'accuracy in the bin', limits: [0, 1] },
        },
      ),
    [a, b, t],
  )
  const buildCounts = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          histogram(r.conf, { bins: edges, range: [0, 1], name: 'confidence before', colour: t.muted, opacity: 0.45 }),
          histogram(r.after, { bins: edges, range: [0, 1], name: 'confidence after', colour: t.tab0, opacity: 0.45 }),
        ],
        {
          figure: fig,
          x: { label: 'top-label confidence', limits: [0, 1] },
          y: { label: 'cases', limits: [0, countTop * 1.05] },
        },
      ),
    [r, edges, countTop, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Reliability before and after a calibration map"
      purpose="A calibrated classifier is right a fraction p of the time when it says p, so its reliability diagram follows the diagonal; a map fitted on held-out cases moves an overconfident model's points back onto it."
      controls={
        <div className="flex w-full flex-col gap-3">
          <ControlPanel title="Model & distortion" columns={2}>
            <NumberField
              label="Classes K"
              value={K}
              onChange={setK}
              min={2}
              max={10}
              step={1}
              integer
              ladder={[2, 4, 10]}
              slider={false}
            />
            <NumberField
              label="Overconfidence factor"
              value={temperature}
              onChange={setTemperature}
              min={0.5}
              max={5}
              step={0.5}
              ladder={[0.5, 1, 2.5, 5]}
              slider={false}
            />
          </ControlPanel>
          <ControlPanel title="Calibration map" columns={2}>
            <Select label="Map" value={map} onChange={setMap} options={MAPS} />
            <NumberField
              label="Bins"
              value={bins}
              onChange={setBins}
              min={5}
              max={25}
              step={1}
              integer
              ladder={[5, 10, 12, 20]}
              slider={false}
            />
          </ControlPanel>
        </div>
      }
      readouts={[
        { label: 'Accuracy', value: fmt(r.accuracy) },
        { label: 'ECE before → after', value: `${fmt(r.eceBefore)} → ${fmt(r.eceAfter)}` },
        { label: 'MCE before → after', value: `${fmt(r.mceBefore)} → ${fmt(r.mceAfter)}` },
      ]}
      caption="The model's logits are the true logits times the overconfidence factor, so its confidence runs ahead of its accuracy and the grey points fall below the diagonal. Every map is fitted on the calibration half and judged on the test half. Temperature scaling undoes a pure scale error; histogram binning and isotonic are free-form steps; beta and Platt fit smooth sigmoid curves."
    >
      <div className="flex flex-col gap-2">
        <ResponsiveChart aspect={720 / 260} narrowAspect={1.3} build={buildReliability} />
        <ResponsiveChart aspect={720 / 110} narrowAspect={3.2} build={buildCounts} />
      </div>
    </FigureFrame>
  )
}
