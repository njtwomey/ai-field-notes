import { useCallback, useDeferredValue, useMemo, useState } from 'react'
import palette from '@design/palette.json'
import { cartesian, heatmap, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggablePoints,
  FigureFrame,
  inBox,
  NumberField,
  ResponsiveChart,
  useParams,
  useTokens,
} from 'omai-render/react'
import { Generator, keyFromPath } from 'omai-engine/random'
import { item, linspace, toFlat } from 'omai-engine/tensor'
import {
  auc,
  initNet,
  initialCentre,
  normalData,
  scoreGrid,
  scores,
  train,
  uniformAnomalies,
  type Point,
} from '../_shared/deepOneClass'

/** Uniform and normal draws from one seeded omai Generator, in the shape the shared helpers take. */
const rand = (seed: number) => {
  const s = new Generator(keyFromPath(0, seed))
  return { uniform: () => item(s.uniform([])), normal: () => item(s.normal([])) }
}

const LIM = 4
const AXIS = toFlat(linspace(-LIM, LIM, 41))
const LOG_RANGE: [number, number] = [-3, 1]
const log10 = (v: number) => Math.log10(Math.max(v, 1e-12))

/** Normal data, an unseen anomaly class between the two blobs, and uniform anomalies for testing. */
const DATA = (() => {
  const r = rand(1)
  const x = normalData('blobs', 150, r)
  const testNormal = normalData('blobs', 100, r)
  const uniform = uniformAnomalies(100, LIM, x, 0.5, r)
  const cluster: Point[] = Array.from({ length: 50 }, () => [0.25 * r.normal(), 1.3 + 0.25 * r.normal()])
  return { x, testNormal, uniform, cluster }
})()
const START: Point[] = DATA.cluster.slice(0, 3)
const IN_BOX = inBox([-LIM, LIM], [-LIM, LIM])

/** Deep SAD: Deep SVDD plus an inverse-distance term that pushes a few labelled anomalies away from c. */
export function DeepSadFigure() {
  const tk = useTokens()
  const [labelled, setLabelled] = useState<Point[]>(START)
  const { values: state, set } = useParams({ eta: 1 })
  const deferred = useDeferredValue({ labelled, eta: state.eta })

  const r = useMemo(() => {
    const net = initNet([2, 16, 16, 2], false, 7)
    const c = initialCentre(net, DATA.x)
    const snaps = train(net, DATA.x, c, {
      objective: { kind: 'semi-supervised', eta: deferred.eta, labelled: deferred.labelled },
      learnCentre: false,
      epochs: 200,
      lr: 0.01,
      weightDecay: 0.03,
      every: 200,
    })
    const s = snaps[snaps.length - 1]
    const score = (pts: Point[]) => scores(s.net, s.c, pts)
    const trainScores = score(DATA.x).sort((a, b) => a - b)
    // Threshold: the 95th percentile of the training scores, a 5 % false-alarm rate on normal data.
    const tau = trainScores[Math.floor(0.95 * trainScores.length)]
    const sn = score(DATA.testNormal)
    const sc = score(DATA.cluster.slice(3))
    return {
      z: scoreGrid(s.net, s.c, AXIS).map((row) => row.map(log10)),
      flagged: sc.filter((v) => v > tau).length / sc.length,
      aucCluster: auc(sn, sc),
      aucUniform: auc(sn, score(DATA.uniform)),
    }
  }, [deferred])

  const surface = useMemo(
    () => heatmap(r.z, { x: AXIS, y: AXIS, ramp: palette.sequential, range: LOG_RANGE, label: 'log₁₀ s(x)' }),
    [r.z],
  )

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          surface,
          points([
            {
              name: 'unlabelled normal data',
              x: DATA.x.map((p) => p[0]),
              y: DATA.x.map((p) => p[1]),
              colour: tk.tab0,
            },
            {
              name: 'unseen anomalies (test)',
              x: DATA.cluster.slice(3).map((p) => p[0]),
              y: DATA.cluster.slice(3).map((p) => p[1]),
              colour: tk.tab1,
            },
          ]),
        ],
        { figure: fig, x: { label: 'x₁', limits: [-LIM, LIM] }, y: { label: 'x₂', limits: [-LIM, LIM] } },
      ),
    [surface, tk],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Deep SAD: a few labelled anomalies reshape the score"
      caption="The network and centre of the Deep SVDD figure, trained for 200 epochs on 150 unlabelled normal points plus the three labelled anomalies, drawn as large green handles; the unlabelled normal points are blue. The colour is $\log_{10} \norm{\phi(x) - c}^2$. A cluster of unseen anomalies (orange) sits between the two normal blobs, where a network trained on the blobs alone interpolates between them and gives about a quarter of the anomalies scores below the threshold. At $\eta = 0$ the labels are ignored and the model is Deep SVDD. Raise $\eta$, or drag the labelled anomalies, and watch the high-score region follow them. The readout counts how many of the unseen cluster exceed the 95th percentile of the training scores."
      controls={
        <NumberField
          label="η (weight of labelled anomalies)"
          value={state.eta}
          onChange={(v) => set({ eta: v })}
          min={0}
          max={5}
          step={0.1}
          format={(v) => v.toFixed(1)}
        />
      }
      readouts={[
        { label: 'unseen cluster flagged', value: `${Math.round(100 * r.flagged)} %` },
        { label: 'AUC, cluster', value: r.aucCluster.toFixed(3) },
        { label: 'AUC, uniform anomalies', value: r.aucUniform.toFixed(3) },
      ]}
    >
      <div className="mx-auto w-full max-w-lg">
        <ResponsiveChart
          aspect={512 / 420}
          build={build}
          overlay={
            <DraggablePoints
              points={labelled}
              labels={labelled.map((_, i) => `labelled anomaly ${i + 1}`)}
              colour={tk.tab2}
              radius={8}
              constrain={IN_BOX}
              onChange={(pts) => setLabelled(pts.map((p): Point => [p[0], p[1]]))}
            />
          }
        />
      </div>
    </FigureFrame>
  )
}
