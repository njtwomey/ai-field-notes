import { useCallback, useMemo } from 'react'
import palette from '@design/palette.json'
import { cartesian, contours, heatmap, histogram, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  useParams,
  useTokens,
  Select,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { linspace, toFlat } from 'omai-engine/tensor'
import {
  DATA,
  DETECTORS,
  GRID_AXIS,
  LIM,
  operatingPoint,
  thresholdStudy,
  type DetectorKind,
} from '../_shared/scoreThreshold'

const BINS = 40
const pct = (v: number) => `${(100 * v).toFixed(1)} %`
const xs = (p: readonly (readonly number[])[]) => p.map((q) => q[0])
const ys = (p: readonly (readonly number[])[]) => p.map((q) => q[1])

/** One detector's score, the threshold that turns it into alarms, and what the alarms are worth at a given anomaly rate. */
export function ScoreThreshold() {
  const t = useTokens()
  const { values, set } = useParams({
    kind: 'knn' as DetectorKind,
    tau: thresholdStudy('knn').tau,
    pi: 0.01,
  })
  const study = thresholdStudy(values.kind)
  const op = operatingPoint(study, values.tau, values.pi)

  const map = useMemo(
    () =>
      heatmap(study.percentile, {
        x: GRID_AXIS,
        y: GRID_AXIS,
        ramp: palette.sequential,
        range: [0, 1],
        label: 'percentile',
      }),
    [study],
  )

  const buildMap = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          map,
          contours(study.grid, {
            x: GRID_AXIS,
            y: GRID_AXIS,
            levels: [values.tau],
            colour: t.fg,
            width: 2,
            labels: false,
            name: '$s(x) = \\tau$',
          }),
          points([
            { name: 'held-out normal points', x: xs(DATA.normal), y: ys(DATA.normal), colour: t.tab0, size: 3 },
            { name: 'anomalies', x: xs(DATA.anomalies), y: ys(DATA.anomalies), colour: t.tab1, size: 5 },
          ]),
        ],
        {
          figure: fig,
          aspect: 'equal',
          adjustable: 'box',
          x: { label: '$x_1$', limits: [-LIM, LIM] },
          y: { label: '$x_2$', limits: [-LIM, LIM] },
        },
      ),
    [map, study, values.tau, t],
  )

  const bins = useMemo(() => Array.from(toFlat(linspace(study.lo, study.hi, BINS + 1))), [study])
  // Scores above the axis end are drawn in the last bar, so no mass is lost.
  const clip = useCallback((v: number[]) => v.map((s) => Math.min(s, study.hi)), [study])

  const buildScores = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          histogram(clip(study.normal), {
            bins,
            density: true,
            name: 'held-out normal points',
            colour: t.tab0,
            opacity: 0.6,
          }),
          histogram(clip(study.anomalies), { bins, density: true, name: 'anomalies', colour: t.tab1, opacity: 0.6 }),
        ],
        { figure: fig, x: { label: 'anomaly score s(x)', limits: [study.lo, study.hi] }, y: { label: 'density' } },
      ),
    [study, bins, clip, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Score, then threshold"
      caption="Each detector is fitted to 400 normal points from two Gaussian clusters of different spread, then scores 1,000 held-out normal points and 100 anomalies drawn uniformly over the square. Left: the score at each place, coloured by its percentile among the training scores, with the ink threshold contour $s(x) = \tau$; everything outside it is flagged. Right: the distributions of the held-out scores (each scaled to unit area; the last bar collects every larger score). Drag the threshold line on the right. It opens at the 95th percentile of the training scores, a 5 % false-alarm rate. The three scores live on different scales (a distance from 0.1 to about 4, a density ratio near 1 for normal points, an isolation score between 0.4 and 0.7), yet at their opening thresholds all three flag about 5 % of normal points and about two thirds of the anomalies. The anomaly rate $\pi$ changes no score and no rate: it changes the share of alarms that are real. Anomalies that fall inside the clusters cannot be told from normal points by any of the three."
      controls={
        <>
          <Select
            label="detector"
            value={values.kind}
            options={DETECTORS}
            onChange={(v) => set({ kind: v, tau: thresholdStudy(v).tau })}
          />
          <NumberField
            label="anomaly rate π"
            value={values.pi}
            onChange={(v) => set({ pi: v })}
            min={1e-4}
            max={0.5}
            log
            ladder={[0.1, 0.01, 0.001, 0.0001]}
            format={(v) => formatNumber(v)}
          />
        </>
      }
      readouts={[
        { label: 'threshold τ', value: formatNumber(values.tau) },
        { label: 'false-alarm rate', value: pct(op.falseAlarmRate) },
        { label: 'detection rate', value: pct(op.detectionRate) },
        { label: 'share of alarms that are anomalies', value: pct(op.precision) },
        {
          label: 'per million events: true / false alarms',
          value: `${Math.round(op.trueAlarms).toLocaleString('en-GB')} / ${Math.round(op.falseAlarms).toLocaleString('en-GB')}`,
        },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" square build={buildMap} />
        <ResponsiveChart
          className="min-w-0"
          square
          build={buildScores}
          overlay={
            <DraggableLine
              colour={t.tab2}
              axis="x"
              value={values.tau}
              onChange={(v) => set({ tau: v })}
              min={study.lo}
              max={study.hi}
              label="τ"
            />
          }
        />
      </div>
    </FigureFrame>
  )
}
