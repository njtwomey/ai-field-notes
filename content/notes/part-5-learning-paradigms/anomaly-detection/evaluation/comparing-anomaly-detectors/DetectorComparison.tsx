import { useCallback, useMemo, useState } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  useJob,
  useParams,
  useTokens,
  Choice,
  Select,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { contentStage } from '@/workers/stage'
import {
  ANOMALY_TYPES,
  DETECTORS,
  TYPE_LABELS,
  type AnomalyType,
  type ComparisonInput,
  type DetectorId,
  type TypeResult,
} from '../_shared/comparison'

type Metric = 'auc' | 'ap'
const NONE: TypeResult[] = []
const TYPE_OPTIONS = ANOMALY_TYPES.map((value) => ({ value, label: TYPE_LABELS[value] }))
const DETECTOR_OPTIONS = DETECTORS.map((d) => ({ value: d.id, label: d.label }))
const METRIC_OPTIONS = [
  { value: 'auc' as Metric, label: 'ROC AUC' },
  { value: 'ap' as Metric, label: 'average precision' },
]
const ROC_AXIS = [0, 1]

/** The last finished result, kept while a new one runs. */
function useLastResult<R>(result: R | undefined, initial: R): R {
  const [held, setHeld] = useState(initial)
  if (result !== undefined && result !== held) setHeld(result)
  return result ?? held
}

/**
 * The operating point of one detector at a false-alarm budget: the threshold that flags at most a share `budget` of
 * the normal rows, and the rows above it.
 */
function operatingPoint(scores: readonly number[], y: readonly number[], budget: number) {
  const normal = scores.filter((_, i) => y[i] === 0).sort((a, b) => b - a)
  const allowed = Math.floor(budget * normal.length)
  const threshold = allowed >= normal.length ? -Infinity : normal[allowed]
  const flagged = scores.map((s) => s > threshold)
  const tp = flagged.filter((f, i) => f && y[i] === 1).length
  const fp = flagged.filter((f, i) => f && y[i] === 0).length
  const positives = y.filter((v) => v === 1).length
  return {
    flagged,
    tpr: positives ? tp / positives : 0,
    fpr: fp / normal.length,
    precision: tp + fp ? tp / (tp + fp) : NaN,
    tp,
    fp,
  }
}

/**
 * Eight anomaly detectors on the four ADBench anomaly types: the data with the rows one detector flags at a false-alarm
 * budget, every detector's ROC curve on that type, and a table of ROC AUC or average precision for every detector on
 * every type.
 */
export function DetectorComparison() {
  const t = useTokens()
  const { values, set } = useParams({
    type: 'local' as AnomalyType,
    detector: 'lof' as DetectorId,
    metric: 'auc' as Metric,
    contamination: 0.05,
    n: 400,
    seed: 0,
    budget: 0.05,
  })
  const { type, detector, metric, contamination, n, seed, budget } = values

  const input: ComparisonInput = useMemo(() => ({ contamination, n, seed }), [contamination, n, seed])
  const stages = useMemo(
    () => [
      contentStage<undefined, TypeResult[]>({
        name: 'fitting eight detectors to four anomaly types',
        module: 'evaluation/_shared/compare-detectors',
        fn: 'compareDetectors',
        input: () => input,
      }),
    ],
    [input],
  )
  const job = useJob<TypeResult[]>({ stages, inputs: [input] })
  const all = useLastResult(job.phase === 'done' ? job.result : undefined, NONE)
  const stale = job.phase === 'running'

  const shown = all.find((r) => r.type === type)
  const row = DETECTORS.findIndex((d) => d.id === detector)
  const result = shown?.results[row]
  const op = useMemo(
    () => (shown && result ? operatingPoint(result.scores, shown.y, budget) : undefined),
    [shown, result, budget],
  )
  const anomalies = shown ? shown.y.filter((v) => v === 1).length : 0

  const limits = useMemo(() => {
    if (!shown) return { x: [-4, 4] as [number, number], y: [-4, 4] as [number, number] }
    const pad = (lo: number, hi: number): [number, number] => {
      const m = 0.06 * (hi - lo)
      return [lo - m, hi + m]
    }
    const xs = shown.x.map((r) => r[0])
    const ys = shown.x.map((r) => r[1])
    return { x: pad(Math.min(...xs), Math.max(...xs)), y: pad(Math.min(...ys), Math.max(...ys)) }
  }, [shown])

  const buildData = useCallback(
    (fig: Figure) => {
      const opacity = stale ? 0.4 : 1
      const rows = shown?.x ?? []
      const labels = shown?.y ?? []
      const pick = (keep: (i: number) => boolean) => {
        const idx = rows.map((_, i) => i).filter(keep)
        return { x: idx.map((i) => rows[i][0]), y: idx.map((i) => rows[i][1]) }
      }
      const normal = pick((i) => labels[i] === 0)
      const anomalous = pick((i) => labels[i] === 1)
      const flagged = pick((i) => op?.flagged[i] === true)
      const sets = [
        { name: 'normal', ...normal, colour: t.tab0, size: 5, opacity: 0.6 * opacity },
        { name: 'anomaly', ...anomalous, colour: t.tab1, size: 7, opacity },
        { name: 'flagged', ...flagged, colour: t.fg, symbol: 'diamond', size: 11, opacity, outline: false },
      ].filter((s) => s.x.length > 0)
      return cartesian(sets.length ? [points(sets)] : [], {
        figure: fig,
        aspect: 'equal',
        x: { label: 'x₁', limits: limits.x },
        y: { label: 'x₂', limits: limits.y },
      })
    },
    [shown, op, limits, stale, t],
  )

  const buildRoc = useCallback(
    (fig: Figure) => {
      const opacity = stale ? 0.4 : 1
      const curves = shown
        ? shown.results
            .filter((r) => r.id !== detector && r.id !== 'oracle')
            .map((r) => ({
              name: 'other detectors',
              x: r.fpr,
              y: r.tpr,
              colour: t.muted,
              width: 1,
              opacity: 0.6 * opacity,
            }))
        : []
      const oracle = shown?.results.find((r) => r.id === 'oracle')
      return cartesian(
        [
          lines([
            { name: 'chance', x: ROC_AXIS, y: ROC_AXIS, colour: t.muted, width: 1, dash: 'dotted' },
            ...curves,
            ...(oracle && detector !== 'oracle'
              ? [
                  {
                    name: 'oracle',
                    x: oracle.fpr,
                    y: oracle.tpr,
                    colour: t.fg,
                    width: 1.5,
                    dash: 'dashed' as const,
                    opacity,
                  },
                ]
              : []),
            ...(result
              ? [{ name: DETECTORS[row].label, x: result.fpr, y: result.tpr, colour: t.tab2, width: 2.5, opacity }]
              : []),
          ]),
          ...(op
            ? [
                points([
                  { name: 'operating point', x: [op.fpr], y: [op.tpr], colour: t.fg, symbol: 'diamond', size: 11 },
                ]),
              ]
            : []),
        ],
        {
          figure: fig,
          x: { label: 'false-positive rate', limits: [0, 1] },
          y: { label: 'true-positive rate', limits: [0, 1] },
        },
      )
    },
    [shown, result, detector, row, op, stale, t],
  )

  const best = (k: number) => {
    const r = all[k]
    if (!r) return -1
    let b = 0
    // The best detector, not counting the oracle (last).
    for (let i = 1; i < r.results.length - 1; i++) if (r.results[i][metric] > r.results[b][metric]) b = i
    return b
  }
  const bests = ANOMALY_TYPES.map((_, k) => best(k))

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Eight detectors, four kinds of anomaly"
      caption={`Normal rows come from a two-component Gaussian mixture; anomalies are drawn by one of the four ADBench recipes. Every detector is fitted to all ${n} unlabelled rows and scores the same rows. Left: the rows the chosen detector flags at the false-alarm budget (ink diamonds). Right: the chosen detector's ROC curve (green), the other detectors in grey, and the oracle likelihood ratio (ink dashed), the best ROC curve any detector can have in expectation; the ink diamond is the operating point. Drag the vertical line on the ROC chart to set the false-alarm budget. The table gives the chosen metric for every detector on every type, with each type's best detector in bold; the chance level is 0.5 for ROC AUC and the contamination for average precision. Click a row to choose its detector. Raise the contamination to 0.15 and look at the clustered column.${
        stale ? ` (Fitting: ${Math.round(100 * job.progress)}%.)` : ''
      }${job.phase === 'error' ? ` (The run failed: ${String(job.error)}.)` : ''}`}
      controls={
        <>
          <Choice
            label="anomaly type"
            value={type}
            options={TYPE_OPTIONS}
            onChange={(v) => set({ type: v })}
            width="auto"
          />
          <Select
            label="detector"
            value={detector}
            options={DETECTOR_OPTIONS}
            onChange={(v) => set({ detector: v as DetectorId })}
          />
          <Choice
            label="table metric"
            value={metric}
            options={METRIC_OPTIONS}
            onChange={(v) => set({ metric: v })}
            width="auto"
          />
          <NumberField
            label="contamination π"
            value={contamination}
            onChange={(v) => set({ contamination: v })}
            min={0.01}
            max={0.3}
            step={0.01}
            ladder={[0.02, 0.05, 0.1, 0.15, 0.2]}
          />
          <NumberField
            label="rows n"
            value={n}
            onChange={(v) => set({ n: v })}
            min={100}
            max={800}
            integer
            ladder={[200, 400, 800]}
          />
          <NumberField
            label="seed"
            value={seed}
            onChange={(v) => set({ seed: v })}
            min={0}
            max={999}
            step={1}
            integer
          />
          <NumberField
            label="false-alarm budget"
            value={budget}
            onChange={(v) => set({ budget: v })}
            min={0}
            max={1}
            step={0.01}
            ladder={[0.01, 0.05, 0.1]}
          />
        </>
      }
      readouts={[
        { label: 'anomalies', value: shown ? `${anomalies} of ${shown.y.length}` : '…' },
        { label: 'ROC AUC', value: result ? formatNumber(result.auc) : '…' },
        { label: 'average precision', value: result ? formatNumber(result.ap) : '…' },
        { label: 'recall at the budget', value: op ? formatNumber(op.tpr) : '…' },
        {
          label: 'precision at the budget',
          value: op && Number.isFinite(op.precision) ? formatNumber(op.precision) : '—',
        },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart square build={buildData} />
        <ResponsiveChart
          square
          build={buildRoc}
          overlay={
            <DraggableLine
              colour={t.tab3}
              axis="x"
              value={budget}
              min={0}
              max={1}
              step={0.005}
              label="budget"
              onChange={(v) => set({ budget: Math.min(1, Math.max(0, v)) })}
            />
          }
        />
      </div>
      <div className={`mt-4 h-72 overflow-auto ${stale ? 'opacity-60 transition-opacity' : 'transition-opacity'}`}>
        <table className="w-full text-right text-xs tabular-nums">
          <thead>
            <tr className="text-muted-foreground">
              <th className="p-1 text-left font-medium">{metric === 'auc' ? 'ROC AUC' : 'average precision'}</th>
              {ANOMALY_TYPES.map((k) => (
                <th key={k} className={`p-1 font-medium ${k === type ? 'text-foreground' : ''}`}>
                  {TYPE_LABELS[k]}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {DETECTORS.map((d, i) => (
              <tr
                key={d.id}
                className={`cursor-pointer ${d.id === detector ? 'bg-muted' : ''} ${d.id === 'oracle' ? 'border-t text-muted-foreground' : ''}`}
                onClick={() => set({ detector: d.id })}
              >
                <td className="p-1 text-left">{d.label}</td>
                {ANOMALY_TYPES.map((k, j) => {
                  const r = all[j]?.results[i]
                  return (
                    <td key={k} className={`p-1 ${bests[j] === i ? 'font-semibold' : ''}`}>
                      {r ? r[metric].toFixed(2) : '…'}
                    </td>
                  )
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </FigureFrame>
  )
}
