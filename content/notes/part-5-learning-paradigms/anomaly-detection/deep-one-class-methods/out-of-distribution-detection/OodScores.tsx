import { useCallback, useMemo, useState } from 'react'
import palette from '@design/palette.json'
import { cartesian, contours, heatmap, type Layer, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggablePoints,
  FigureFrame,
  inBox,
  NumberField,
  ResponsiveChart,
  useJob,
  useParams,
  useTokens,
  Choice,
} from 'omai-render/react'
import { rocAucScore, rocCurve } from 'omai-engine/metrics'
import { toFlat } from 'omai-engine/tensor'
import { contentStage } from '@/workers/stage'
import {
  BOX,
  MAP_AXIS,
  oodCluster,
  oodScores,
  percentiles,
  restore,
  SCORE_NAMES,
  type ScoreName,
  type TrainInput,
} from '../_shared/outOfDistribution'
import type { OodResult } from './ood.stage'

const SCORES: { value: ScoreName; label: string }[] = [
  { value: 'msp', label: 'max softmax' },
  { value: 'energy', label: 'energy' },
  { value: 'mahalanobis', label: 'Mahalanobis' },
  { value: 'knn', label: 'k-NN' },
]
const LABEL: Record<ScoreName, string> = {
  msp: 'maximum softmax probability',
  energy: 'energy',
  mahalanobis: 'Mahalanobis (features)',
  knn: 'k-NN distance (features)',
}
/** Out-of-distribution points in the dragged cluster, and their spread. */
const CLUSTER = 60
const SPREAD = 0.5
const EDGE = BOX - 0.5
const snap = (v: number) => Math.round(Math.min(EDGE, Math.max(-EDGE, v)) * 10) / 10

/** The latest finished result of a `useJob`, kept on screen while the next job runs. */
function useLastResult<R>(result: R | undefined): R | undefined {
  const [held, setHeld] = useState<R | undefined>(undefined)
  if (result !== undefined && result !== held) setHeld(result)
  return result ?? held
}

/**
 * A small ReLU classifier trained on three Gaussian classes, and four out-of-distribution scores computed from it: the
 * maximum softmax probability, the energy of the logits, and the Mahalanobis and k-nearest-neighbour distances of the
 * last hidden layer's features. A draggable cluster of out-of-distribution points is scored against held-out
 * in-distribution points, with an ROC curve per score.
 */
export function OodScores() {
  const t = useTokens()
  const { values, set } = useParams({
    score: 'msp' as ScoreName,
    hidden: 32,
    epochs: 300,
    rate: 0.01,
    exposure: 0,
    cx: 4.5,
    cy: 4.5,
  })
  const { hidden, epochs, rate, exposure } = values
  const colour = useMemo<Record<ScoreName, string>>(
    () => ({ msp: t.tab3, energy: t.tab4, mahalanobis: t.tab5, knn: t.tab6 }),
    [t],
  )

  const stages = useMemo(() => {
    const input: TrainInput = { hidden, epochs, rate, exposure, seed: 1 }
    return [
      contentStage<undefined, OodResult>({
        name: 'training the classifier',
        module: 'out-of-distribution-detection/ood',
        fn: 'oodRun',
        input: () => input,
      }),
    ]
  }, [hidden, epochs, rate, exposure])
  const job = useJob<OodResult>({ stages, inputs: [hidden, epochs, rate, exposure] })
  const result = useLastResult(job.phase === 'done' ? job.result : undefined)
  const stale = job.phase === 'running'

  const net = useMemo(() => (result ? restore(result.input.hidden, result.state) : null), [result])
  const cluster = useMemo(() => oodCluster(7, [values.cx, values.cy], CLUSTER, SPREAD), [values.cx, values.cy])

  const evaluation = useMemo(() => {
    if (!result || !net) return null
    const s = oodScores(net.logits(cluster), net.features(cluster), result.ref)
    const labels = [...result.held.msp.map(() => 0), ...cluster.map(() => 1)]
    const per = Object.fromEntries(
      SCORE_NAMES.map((name) => {
        const all = [...result.held[name], ...s[name]]
        const roc = rocCurve(labels, all)
        // Share of the cluster above the 95th percentile of the in-distribution scores: the TPR at 5 % false alarms.
        const caught = percentiles(s[name], result.held[name]).filter((p) => p > 0.95).length / CLUSTER
        return [
          name,
          {
            fpr: Array.from(toFlat(roc.fpr)),
            tpr: Array.from(toFlat(roc.tpr)),
            auroc: rocAucScore(labels, all).estimate.value,
            caught,
          },
        ]
      }),
    ) as Record<ScoreName, { fpr: number[]; tpr: number[]; auroc: number; caught: number }>
    return per
  }, [result, net, cluster])

  const surface = useMemo(() => {
    if (!result) return [] as Layer[]
    const z = result.maps[values.score]
    return [
      heatmap(z, {
        x: MAP_AXIS,
        y: MAP_AXIS,
        ramp: palette.sequential,
        range: [0, 1],
        label: 'percentile among in-distribution scores',
        opacity: stale ? 0.35 : 0.85,
      }),
      contours(z, { x: MAP_AXIS, y: MAP_AXIS, levels: [0.95], colour: t.fg, labels: false }),
    ]
  }, [result, values.score, stale, t])

  const buildMap = useCallback(
    (fig: Figure) => {
      const sets = result
        ? [0, 1, 2].map((k) => {
            const rows = result.train.x.filter((_, i) => result.train.y[i] === k)
            return {
              name: `class ${k + 1}`,
              x: rows.map((p) => p[0]),
              y: rows.map((p) => p[1]),
              colour: [t.tab0, t.tab1, t.tab2][k],
              size: 4,
            }
          })
        : []
      const aux =
        result && result.auxiliary.length
          ? [
              {
                name: 'auxiliary outliers',
                x: result.auxiliary.map((p) => p[0]),
                y: result.auxiliary.map((p) => p[1]),
                colour: t.muted,
                size: 3,
              },
            ]
          : []
      return cartesian(
        [
          ...surface,
          points([
            ...aux,
            ...sets,
            {
              name: 'out-of-distribution cluster',
              x: cluster.map((p) => p[0]),
              y: cluster.map((p) => p[1]),
              colour: t.fg,
              symbol: 'diamond',
              size: 6,
            },
          ]),
        ],
        {
          figure: fig,
          aspect: 'equal',
          x: { label: 'x₁', limits: [-BOX, BOX] },
          y: { label: 'x₂', limits: [-BOX, BOX] },
        },
      )
    },
    [surface, result, cluster, t],
  )

  const buildRoc = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'chance', x: [0, 1], y: [0, 1], colour: t.muted, dash: 'dashed' },
            ...(evaluation
              ? SCORE_NAMES.map((name) => ({
                  name: LABEL[name],
                  x: evaluation[name].fpr,
                  y: evaluation[name].tpr,
                  colour: colour[name],
                  width: name === values.score ? 3 : 1.5,
                }))
              : []),
          ]),
        ],
        {
          figure: fig,
          aspect: 'equal',
          x: { label: 'false positive rate (in-distribution flagged)', limits: [0, 1] },
          y: { label: 'true positive rate (cluster flagged)', limits: [0, 1] },
        },
      ),
    [evaluation, values.score, colour, t],
  )

  const fmt = (v: number | undefined) => (v === undefined ? '—' : v.toFixed(3))
  const status = stale
    ? ` (Training: ${Math.round(100 * job.progress)}%.)`
    : job.phase === 'error'
      ? ` (Failed: ${String(job.error)}.)`
      : ''

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Four out-of-distribution scores from one classifier"
      caption={`A ReLU network 2 → H → H → 3 is trained by Adam on 300 points from three Gaussian classes (coloured). Left: the chosen score at every input, shown as its percentile among the scores of 300 held-out in-distribution points; the ink contour is the 95th percentile, the threshold that flags 5 % of in-distribution inputs. Drag the cluster of 60 out-of-distribution points (ink diamonds). Right: the ROC curve of each score for telling the cluster from the held-out in-distribution points. Far from the classes, the network's logits grow along every ray, so the softmax saturates and the energy falls: the maximum softmax probability and the energy rank the far cluster as more typical than the training data. The feature distances grow with the features and flag it. Between two classes the softmax is uncertain and every score works. Raise λ to train with outlier exposure on 300 uniform points away from the data (grey): the softmax learns to be uniform where they lie.${status}`}
      controls={
        <>
          <Choice label="score on the map" value={values.score} options={SCORES} onChange={(v) => set({ score: v })} />
          <NumberField
            label="outlier exposure λ"
            value={exposure}
            onChange={(v) => set({ exposure: v })}
            min={0}
            max={2}
            step={0.1}
            ladder={[0, 0.5, 1]}
          />
          <NumberField
            label="epochs"
            value={epochs}
            onChange={(v) => set({ epochs: v })}
            min={10}
            max={2000}
            step={10}
            integer
            ladder={[100, 300, 1000]}
          />
          <NumberField
            label="learning rate"
            value={rate}
            onChange={(v) => set({ rate: v })}
            min={0.0005}
            max={0.1}
            step={0.0005}
            ladder={[0.003, 0.01, 0.03]}
          />
          <NumberField
            label="hidden units H"
            value={hidden}
            onChange={(v) => set({ hidden: v })}
            min={4}
            max={64}
            step={1}
            integer
            ladder={[8, 32, 64]}
          />
        </>
      }
      readouts={[
        ...SCORE_NAMES.map((name) => ({ label: `AUROC, ${LABEL[name]}`, value: fmt(evaluation?.[name].auroc) })),
        { label: 'cluster flagged at 5 % false alarms', value: fmt(evaluation?.[values.score].caught) },
        { label: 'training accuracy', value: fmt(result?.accuracy) },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart
          square
          build={buildMap}
          overlay={
            <DraggablePoints
              points={[[values.cx, values.cy]]}
              constrain={inBox([-EDGE, EDGE], [-EDGE, EDGE])}
              onChange={(pts) => {
                const p = pts[0]
                if (p) set({ cx: snap(p[0]), cy: snap(p[1]) })
              }}
              colour={t.fg}
              labels={['centre of the out-of-distribution cluster']}
            />
          }
        />
        <ResponsiveChart square build={buildRoc} />
      </div>
    </FigureFrame>
  )
}
