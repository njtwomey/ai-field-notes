import { useCallback, useId, useMemo } from 'react'
import {
  auc,
  averagePrecisionScore,
  calibrationCurve,
  costCurve,
  detCurve,
  expectedCalibrationError,
  precisionRecallCurve,
  prGainAuc,
  prGainCurve,
  rocAucScore,
  rocCurve,
} from 'omai-engine/metrics'
import { ndtri } from 'omai-engine/numerics/special'
import { mean } from 'omai-engine/stats'
import { asTensor, linspace, toFlat, type TensorLike } from 'omai-engine/tensor'
import { cartesian, histogram, lines, points as pointsLayer, type Layer } from 'omai-render/charts'
import type { Figure, Range } from 'omai-render/figure'
import { DraggablePoints, Readouts, ResponsiveChart, useTokens, type ReadoutItem } from 'omai-render/react'
import { slot as slotColour } from '@lab/kit/plot/data'
import { formatValue } from './format'
import { registerKind, registerView } from './registry'

/** The kinds of evaluation curve the view draws. */
export type CurveName = 'roc' | 'pr' | 'reliability' | 'calibration' | 'det' | 'gain' | 'cost' | 'prg'

/**
 * An evaluation curve as the view draws it: its kind, the points in the kind's own coordinates (rates or
 * probabilities; DET rates are drawn on probit axes), its summary number and, for a reliability diagram, the bins.
 * omai-engine's metrics return one shape per curve (`RocCurve`, `CalibrationCurve`, …); `evaluationCurve` builds
 * this one from labels and scores with them.
 */
export type Curve = {
  readonly kind: 'curve'
  readonly curve: CurveName
  readonly x: readonly number[]
  readonly y: readonly number[]
  /** The area under the curve (AUROC, average precision, area under the cost curve, PRG AUC). */
  readonly area?: number
  /** The share of positives: the chance line of a precision–recall curve. */
  readonly prevalence?: number
  /** The expected calibration error of a reliability diagram. */
  readonly ece?: number
  /** The bins of a reliability diagram: edges [B + 1] and the cases in each [B]. */
  readonly bins?: { readonly edges: readonly number[]; readonly counts: readonly number[] }
}

/** A curve from its points (a gain curve, say, which has no omai-engine function). */
export const curve = (name: CurveName, x: TensorLike, y: TensorLike, extra: Partial<Curve> = {}): Curve => ({
  ...extra,
  kind: 'curve',
  curve: name,
  x: toFlat(asTensor(x)),
  y: toFlat(asTensor(y)),
})

/** Binary labels as 0/1 numbers. */
const ones = (yTrue: TensorLike) => toFlat(asTensor(yTrue)).map((v) => (v === 1 ? 1 : 0))

/**
 * Evaluation curves from binary labels and scores, by omai-engine's metrics: the curve, its summary number and (for
 * reliability) the bins.
 */
export const evaluationCurve = {
  /** ROC (`rocCurve`) with AUROC (`rocAucScore`). */
  roc: (yTrue: TensorLike, yScore: TensorLike): Curve => {
    const r = rocCurve(yTrue, yScore)
    return curve('roc', r.fpr, r.tpr, { area: rocAucScore(yTrue, yScore).estimate.value })
  },
  /** Precision against recall (`precisionRecallCurve`) with average precision and the prevalence as chance. */
  pr: (yTrue: TensorLike, yScore: TensorLike): Curve => {
    const r = precisionRecallCurve(yTrue, yScore)
    return curve('pr', r.recall, r.precision, {
      area: averagePrecisionScore(yTrue, yScore).estimate.value,
      prevalence: mean(ones(yTrue)),
    })
  },
  /** Reliability (`calibrationCurve`, uniform bins) with the expected calibration error and the bin counts. */
  reliability: (yTrue: TensorLike, yProb: TensorLike, nBins = 10): Curve => {
    const r = calibrationCurve(yTrue, yProb, { nBins })
    const edges = toFlat(linspace(0, 1, nBins + 1))
    const counts = new Array<number>(nBins).fill(0)
    // Each non-empty bin's mean forecast lies in that bin.
    const at = toFlat(r.probPred)
    toFlat(r.counts).forEach((c, i) => {
      const b = Math.min(nBins - 1, Math.max(0, Math.floor((at[i] ?? 0) * nBins)))
      counts[b] = (counts[b] ?? 0) + c
    })
    return curve('reliability', r.probPred, r.probTrue, {
      ece: expectedCalibrationError(yTrue, yProb, { nBins }).estimate.value,
      bins: { edges, counts },
    })
  },
  /** Detection error tradeoff (`detCurve`): miss rate against false-positive rate, drawn on probit axes. */
  det: (yTrue: TensorLike, yScore: TensorLike): Curve => {
    const r = detCurve(yTrue, yScore)
    return curve('det', r.fpr, r.fnr)
  },
  /** Cost curve (`costCurve`) with the area under it (`auc`). */
  cost: (yTrue: TensorLike, yScore: TensorLike): Curve => {
    const r = costCurve(yTrue, yScore)
    return curve('cost', r.probabilityCost, r.normalizedExpectedCost, {
      area: auc(r.probabilityCost, r.normalizedExpectedCost),
    })
  },
  /** Precision–recall–gain (`prGainCurve`) with its area (`prGainAuc`), on the unit square. */
  prg: (yTrue: TensorLike, yScore: TensorLike): Curve => {
    const r = prGainCurve(yTrue, yScore)
    const rg = toFlat(r.recallGain)
    const pg = toFlat(r.precisionGain)
    const keep = rg.map((v, i) => v >= 0 && (pg[i] ?? -1) >= 0)
    return curve(
      'prg',
      rg.filter((_, i) => keep[i]),
      pg.filter((_, i) => keep[i]),
      { area: prGainAuc(yTrue, yScore).estimate.value },
    )
  },
}

/**
 * Axis labels and fixed ranges per kind. Every kind with a range lives on the unit square: it is drawn with equal
 * units on exactly [0, 1]², so its plot area is square, the diagonal is at 45° and areas read truly.
 */
const AXES: Record<CurveName, { x: string; y: string; range?: Range }> = {
  roc: { x: 'false-positive rate', y: 'true-positive rate', range: [0, 1] },
  pr: { x: 'recall', y: 'precision', range: [0, 1] },
  reliability: { x: 'mean predicted probability', y: 'observed frequency', range: [0, 1] },
  calibration: { x: 'mean predicted probability', y: 'observed frequency', range: [0, 1] },
  det: { x: 'false-positive rate (probit)', y: 'false-negative rate (probit)' },
  gain: { x: 'fraction targeted', y: 'fraction of positives captured', range: [0, 1] },
  cost: { x: 'probability cost PC(+)', y: 'normalised expected cost', range: [0, 1] },
  prg: { x: 'recall gain', y: 'precision gain', range: [0, 1] },
}

/** Probit axis values (omai-engine `ndtri`), clipped away from 0 and 1 so that the ends stay on the chart. */
const probit = (p: readonly number[]) => toFlat(ndtri(p.map((v) => Math.min(0.999, Math.max(0.001, v)))))

/** The (x, y) points of a curve, in the chart's coordinates. */
function curvePoints(c: Curve): { x: number[]; y: number[] } {
  if (c.curve === 'det') return { x: probit(c.x), y: probit(c.y) }
  // Binned curves hold NaN in empty bins.
  const keep = c.x.map((v, i) => Number.isFinite(v) && Number.isFinite(c.y[i]))
  return { x: c.x.filter((_, i) => keep[i]), y: c.y.filter((_, i) => keep[i]) }
}

/** The chance or ideal reference line of a kind, if it has one. */
function reference(c: Curve): { name: string; x: number[]; y: number[] } | null {
  switch (c.curve) {
    case 'roc':
    case 'gain':
      return { name: 'chance', x: [0, 1], y: [0, 1] }
    case 'reliability':
    case 'calibration':
      return { name: 'calibrated', x: [0, 1], y: [0, 1] }
    case 'pr':
      return c.prevalence === undefined ? null : { name: 'chance (π)', x: [0, 1], y: [c.prevalence, c.prevalence] }
    case 'cost':
      // The trivial classifiers: always negative costs PC(+), always positive 1 − PC(+).
      return { name: 'trivial', x: [0, 0.5, 1], y: [0, 0.5, 0] }
    default:
      return null
  }
}

/** The summary number a kind reports, with its label. */
function summary(c: Curve): [string, number] | null {
  if ((c.curve === 'reliability' || c.curve === 'calibration') && c.ece !== undefined) return ['ECE', c.ece]
  if (c.area === undefined) return null
  const label: Partial<Record<CurveName, string>> = { roc: 'AUROC', pr: 'average precision' }
  return [label[c.curve] ?? 'area', c.area]
}

/** A short name for a curve's kind, for its legend. */
function kindName(c: Curve): string {
  const names: Record<CurveName, string> = {
    roc: 'ROC',
    pr: 'PR',
    reliability: 'reliability',
    calibration: 'calibration',
    det: 'DET',
    gain: 'gain',
    cost: 'cost',
    prg: 'PRG',
  }
  return names[c.curve]
}

const isCurve = (o: unknown): o is Curve =>
  typeof o === 'object' && o !== null && (o as Curve).kind === 'curve' && (o as Curve).curve in AXES

/** One curve or several, as named curves. */
const asList = (c: Curve | readonly { name: string; curve: Curve }[], name?: string) =>
  isCurve(c) ? [{ name: name ?? kindName(c), curve: c }] : [...c]

/** The layers of curves of one kind: the reference line, a faint reference curve, then the curves. */
function curveLayers(
  t: ReturnType<typeof useTokens>,
  list: readonly { name: string; curve: Curve }[],
  first: number,
  extra?: { name: string; curve: Curve },
): Layer[] {
  const ref = list[0] ? reference(list[0].curve) : null
  const faint = extra ? curvePoints(extra.curve) : null
  const out: Layer[] = []
  if (ref) out.push(lines([{ name: ref.name, x: ref.x, y: ref.y, colour: t.muted, dash: 'dashed', width: 1 }]))
  if (faint && extra) out.push(lines([{ name: extra.name, x: faint.x, y: faint.y, colour: t.muted, width: 1.5 }]))
  const drawn = list.map(({ name, curve: c }) => ({ name, reliability: c.curve === 'reliability', ...curvePoints(c) }))
  out.push(
    lines(
      drawn.map((c, k) => ({
        name: c.name,
        x: c.x,
        y: c.y,
        colour: slotColour(t, first + k),
        width: 2,
        markers: c.reliability,
      })),
    ),
  )
  return out
}

/** The axes of a kind: unit-square kinds have equal units on exactly [0, 1]². */
const curveAxes = (kind: CurveName) => {
  const a = AXES[kind]
  return {
    x: { label: a.x, ...(a.range ? { limits: a.range } : {}) },
    y: { label: a.y, ...(a.range ? { limits: a.range } : {}) },
    ...(a.range ? { aspect: 'equal' as const } : {}),
  }
}

export type CurveChartProps = {
  /** One curve, or several of the same kind (drawn in slots 0, 1, …). Pass a memoised value. */
  curve: Curve | readonly { name: string; curve: Curve }[]
  /** A highlighted operating point in the chart's coordinates (e.g. [FPR, TPR] while a threshold moves). */
  point?: [number, number]
  /** Make the operating point draggable: called with the dragged position (map it to the nearest threshold). */
  onPoint?: (p: [number, number]) => void
  /** The legend names each curve by its summary (e.g. "ROC, AUROC 0.93") rather than by name alone. */
  summaryInLegend?: boolean
  /** The palette slot of the (first) curve (default 0), e.g. to keep slots that mean classes elsewhere free. */
  slot?: number
  /** A reference curve of the same kind drawn faint under the others, e.g. the Bayes-optimal classifier's. */
  reference?: { name: string; curve: Curve }
}

/**
 * The chart of an evaluation curve without readouts, for dashboards: the curve with its chance or ideal line and an
 * operating point, draggable when `onPoint` is given. Unit-square kinds (ROC, PR, reliability, gain, cost, PRG) are
 * drawn square with equal units on exactly [0, 1]².
 */
export function CurveChart({
  curve: c,
  point,
  onPoint,
  summaryInLegend = false,
  slot = 0,
  reference: extra,
}: CurveChartProps) {
  const t = useTokens()
  const list = useMemo(() => {
    const raw = asList(c)
    if (!summaryInLegend) return raw
    return raw.map(({ name, curve: cv }) => {
      const s = summary(cv)
      const short = s?.[0] === 'average precision' ? 'AP' : s?.[0]
      return { name: s ? `${name}, ${short} ${formatValue(Number(s[1].toPrecision(3)))}` : name, curve: cv }
    })
  }, [c, summaryInLegend])
  const kind = list[0]?.curve.curve ?? 'roc'
  const unit = AXES[kind].range !== undefined
  const [px, py] = point ?? []
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          ...curveLayers(t, list, slot, extra),
          ...(px !== undefined && py !== undefined && !onPoint
            ? [pointsLayer([{ name: 'operating point', x: [px], y: [py], colour: t.fg, size: 11 }])]
            : []),
        ],
        { figure: fig, ...curveAxes(kind), legend: true },
      ),
    [t, list, slot, extra, px, py, onPoint, kind],
  )
  const overlay =
    onPoint && px !== undefined && py !== undefined ? (
      <DraggablePoints
        points={[[px, py]]}
        colour={t.fg}
        labels={['operating point']}
        onChange={(pts) => {
          const p = pts[0]
          if (p) onPoint([p[0], p[1]])
        }}
      />
    ) : undefined
  return <ResponsiveChart square={unit} aspect={unit ? 1 : 720 / 280} build={build} overlay={overlay} />
}

export type CurvePanelProps = {
  /** One curve, or several of the same kind to compare (drawn in slots 0, 1, …). */
  curve: Curve | readonly { name: string; curve: Curve }[]
  /** A highlighted operating point, in the chart's own coordinates (e.g. [FPR, TPR] on a ROC curve). */
  point?: [number, number]
}

/**
 * An evaluation curve (ROC, precision–recall, reliability, DET, gain, cost, precision–recall–gain; see
 * `evaluationCurve` for the omai-engine metrics behind them) as a panel: the curve with its chance or ideal line, an
 * optional operating point, and its summary number (AUROC, AP, ECE, area) as a readout. A reliability diagram adds the
 * bin counts as a strip beneath that shares its probability axis and hover. Several curves of one kind are drawn
 * together for comparison.
 */
export function CurvePanel(props: CurvePanelProps) {
  const t = useTokens()
  const group = useId()
  const list = useMemo(() => asList(props.curve, 'curve'), [props.curve])
  const kind = list[0]?.curve.curve ?? 'roc'
  const unit = AXES[kind].range !== undefined
  const [px, py] = props.point ?? []
  const bins = list[0]?.curve.bins ?? null
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          ...curveLayers(t, list, 0),
          ...(px !== undefined && py !== undefined
            ? [pointsLayer([{ name: 'operating point', x: [px], y: [py], colour: t.fg, size: 11 }])]
            : []),
        ],
        { figure: fig, ...curveAxes(kind) },
      ),
    [t, list, px, py, kind],
  )
  const buildCounts = useCallback(
    (fig: Figure) => {
      const e = bins?.edges ?? []
      const centres = e.slice(0, -1).map((v, i) => (v + (e[i + 1] ?? v)) / 2)
      return cartesian(
        bins ? [histogram(centres, { bins: e, weights: bins.counts, name: 'cases per bin', colour: t.muted })] : [],
        { figure: fig, x: { label: AXES[kind].x, limits: [0, 1] }, y: { label: 'cases' } },
      )
    },
    [bins, kind, t],
  )
  const items: ReadoutItem[] = list.flatMap(({ name, curve: c }) => {
    const s = summary(c)
    return s ? [{ label: list.length > 1 ? `${s[0]} (${name})` : s[0], value: formatValue(s[1]) }] : []
  })
  return (
    <div className={`mx-auto flex w-full flex-col gap-1 ${unit ? 'max-w-md' : ''}`}>
      <ResponsiveChart group={group} square={unit} aspect={unit ? 1 : 720 / 280} build={build} />
      {bins && <ResponsiveChart group={group} aspect={1 / 0.22} build={buildCounts} />}
      <Readouts items={items} />
    </div>
  )
}

registerKind('curve', isCurve)
registerView<Curve>({
  key: 'curve/unit-square',
  kind: 'curve',
  description:
    'An evaluation curve (ROC, PR, reliability, DET, gain, cost, PRG) with its reference line and summary number.',
  title: (c) => `${kindName(c)} curve`,
  render: (c) => <CurvePanel curve={c} />,
})
