import { useCallback, useMemo, useState } from 'react'
import { cartesian, type Curve, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  useJob,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { contentStage } from '@/workers/stage'
import {
  type ClassifierCurves,
  METRIC_NAMES,
  THRESHOLDS,
  type ThresholdInput,
  type ThresholdResult,
} from './thresholds.stage'

const fmt = (v: number | undefined) => (v !== undefined && Number.isFinite(v) ? formatNumber(v, { digits: 3 }) : '…')

/**
 * Five multilabel metrics of two classifiers (binary relevance with logistic regression and with k-nearest
 * neighbours) against one shared decision threshold, with the best threshold of each metric marked and a field for
 * the frequency of the rarest label.
 */
export function MetricThresholds() {
  const t = useTokens()
  const { values, set } = useParams({ threshold: 0.5, rare: 0.02, n: 400, neighbours: 15, seed: 1 })
  const { threshold, rare, n, neighbours, seed } = values
  const input = useMemo((): ThresholdInput => ({ rare, n, neighbours, seed }), [rare, n, neighbours, seed])
  const stages = useMemo(
    () => [
      contentStage<undefined, ThresholdResult>({
        name: 'fitting both classifiers and sweeping the threshold',
        module: 'multilabel-evaluation/thresholds',
        fn: 'thresholdStudy',
        input: () => input,
      }),
    ],
    [input],
  )
  const job = useJob<ThresholdResult>({ stages, inputs: [input] })
  const [last, setLast] = useState<ThresholdResult | undefined>(undefined)
  const finished = job.phase === 'done' ? job.result : undefined
  if (finished !== undefined && finished !== last) setLast(finished)
  const run = finished ?? last
  const stale = job.phase === 'running'

  const at = THRESHOLDS.reduce(
    (best, v, k) => (Math.abs(v - threshold) < Math.abs(THRESHOLDS[best] - threshold) ? k : best),
    0,
  )
  const colours = useMemo(() => [t.tab0, t.tab1, t.tab2, t.tab3, t.tab4], [t])

  const buildFor = useCallback(
    (c: ClassifierCurves | undefined) => (fig: Figure) => {
      const curves: Curve[] = c
        ? c.curves.map((ys, m) => ({
            name: METRIC_NAMES[m],
            x: THRESHOLDS,
            y: ys,
            colour: colours[m],
            width: 2,
            opacity: stale ? 0.4 : 1,
          }))
        : [{ name: METRIC_NAMES[0], x: [], y: [], colour: colours[0] }]
      const best = c ? c.curves.map((ys) => ys.reduce((bi, v, i) => (v > ys[bi] ? i : bi), 0)) : []
      return cartesian(
        [
          lines(curves),
          ...(c && best.length > 0
            ? [
                points([
                  {
                    name: 'best threshold of each metric',
                    x: best.map((i) => THRESHOLDS[i]),
                    y: best.map((i, m) => c.curves[m][i]),
                    colour: t.fg,
                    symbol: 'diamond',
                    size: 8,
                  },
                ]),
              ]
            : []),
        ],
        {
          figure: fig,
          title: c ? c.name : '',
          x: { label: 'decision threshold on every label probability', limits: [0, 1] },
          y: { label: 'score (higher is better)', limits: [0, 1] },
        },
      )
    },
    [colours, stale, t],
  )
  const logistic = run?.classifiers[0]
  const knn = run?.classifiers[1]
  const buildLogistic = useMemo(() => buildFor(logistic), [buildFor, logistic])
  const buildKnn = useMemo(() => buildFor(knn), [buildFor, knn])

  const handle = (
    <DraggableLine
      colour={t.tab5}
      axis="x"
      value={THRESHOLDS[at]}
      onChange={(x) => set({ threshold: Math.round(Math.max(0.02, Math.min(0.98, x)) * 50) / 50 })}
      min={0.02}
      max={0.98}
      step={0.02}
      label="threshold"
    />
  )
  const pair = (m: number) => {
    const a = logistic?.curves[m][at]
    const b = knn?.curves[m][at]
    const winner = a === undefined || b === undefined ? '' : a > b ? ' (logistic)' : b > a ? ' (neighbours)' : ''
    return `${fmt(a)} / ${fmt(b)}${winner}`
  }

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="One threshold, five metrics, two classifiers"
      caption={`Four labels on four standard-normal features, with prevalences 0.5, 0.3, 0.15 and ${formatNumber(rare)}. Label 1 has a curved boundary ($x_1^2 + x_2^2$ above a cut); labels 2 to 4 have straight ones. Binary relevance with logistic regression (left) and with ${neighbours}-nearest neighbours (right) is trained on ${n} rows; every label probability is cut at one shared threshold and the predicted sets are scored on 2000 held-out rows. Ink diamonds mark each metric's best threshold. Drag the vertical line, or type a value, to move the threshold; the readouts compare the classifiers there. The neighbour rule follows the curved, frequent label 1 and wins on Hamming loss, subset accuracy and micro F1. Logistic regression is better on the rare, straight label 4, and macro F1, which weighs label 4 as much as label 1, ranks it first when label 4 is rare; raise the rare label's frequency and the ranking flips back. The best threshold differs by metric and by classifier, and every F1 score peaks at a cut well below 0.5.${stale ? ` (Fitting: ${Math.round(100 * job.progress)}%.)` : ''}${job.phase === 'error' ? ` (Failed: ${String(job.error)}.)` : ''}`}
      controls={
        <>
          <NumberField
            label="threshold"
            value={threshold}
            onChange={(v) => set({ threshold: v })}
            min={0.02}
            max={0.98}
            step={0.02}
            ladder={[0.2, 0.34, 0.5]}
          />
          <NumberField
            label="rarest label's prevalence"
            value={rare}
            onChange={(v) => set({ rare: v })}
            min={0.01}
            max={0.3}
            step={0.01}
            ladder={[0.02, 0.05, 0.2]}
          />
          <NumberField
            label="training rows"
            value={n}
            onChange={(v) => set({ n: v })}
            min={100}
            max={2000}
            integer
            ladder={[200, 400, 1600]}
          />
          <NumberField
            label="neighbours k"
            value={neighbours}
            onChange={(v) => set({ neighbours: v })}
            min={1}
            max={50}
            integer
            ladder={[5, 15, 30]}
          />
          <NumberField label="seed" value={seed} onChange={(v) => set({ seed: v })} min={1} max={999} integer />
        </>
      }
      readouts={[
        ...METRIC_NAMES.map((name, m) => ({ label: `${name}: logistic / neighbours`, value: pair(m) })),
        {
          label: 'ranking loss: logistic / neighbours',
          value: `${fmt(logistic?.rankingLoss)} / ${fmt(knn?.rankingLoss)}`,
        },
        {
          label: 'coverage error: logistic / neighbours',
          value: `${fmt(logistic?.coverage)} / ${fmt(knn?.coverage)}`,
        },
      ]}
    >
      <div className="grid w-full gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" aspect={1.25} build={buildLogistic} overlay={handle} />
        <ResponsiveChart className="min-w-0" aspect={1.25} build={buildKnn} overlay={handle} />
      </div>
    </FigureFrame>
  )
}
