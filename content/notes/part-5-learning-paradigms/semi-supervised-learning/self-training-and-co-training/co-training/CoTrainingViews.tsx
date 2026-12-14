import { useCallback, useEffect, useMemo } from 'react'
import palette from '@design/palette.json'
import { cartesian, contours, heatmap, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, Player, ResponsiveChart, useParams, usePlayback, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { keyFromPath } from 'omai-engine/random'
import { centredField, logisticRegression, predictionGrid } from '../_shared/models'
import { coTraining, labelPerClass, selfTraining, twoViewData } from '../_shared/wrappers'

const N = 200
const NG = 31
const BOX: [number, number] = [-1, 1]
const GRID = predictionGrid(BOX, BOX, NG, NG)
const BASE = logisticRegression({ l2: 1 })
const AXES = [
  { x: '$a_1$ (class coordinate)', y: '$a_2$' },
  { x: '$b_1$', y: '$b_2$ (class coordinate)' },
] as const
const VIEW_NAMES = ['view a', 'view b'] as const

/**
 * Co-training on two views whose marginals are uniform: each view's classifier labels its most confident pool points
 * for the shared labelled set, round by round, with a knob for how dependent the views are given the class.
 */
export function CoTrainingViews() {
  const { values: fig, set } = useParams({ dependence: 0, perClass: 2, perRound: 2, rounds: 30, seed: 2 })
  const { dependence, perClass, perRound, rounds, seed } = fig
  const t = useTokens()

  const data = useMemo(() => {
    const d = twoViewData(keyFromPath(0, seed), { n: N, dependence })
    const test = twoViewData(keyFromPath(0, seed, 'test'), { n: 1000, dependence })
    const split = labelPerClass(d.y, perClass, keyFromPath(0, seed, 'split'))
    return { d, test, y: d.y, testY: test.y, split }
  }, [seed, dependence, perClass])

  const run = useMemo(() => {
    const { d, test, y, testY, split } = data
    const co = coTraining(
      {
        views: [d.a, d.b],
        labels: split.labels,
        classes: 2,
        truth: y,
        test: { views: [test.a, test.b], truth: testY },
        evaluate: [GRID.points, GRID.points],
      },
      { base: BASE, perRound: [perRound, perRound], pool: 50 },
      rounds,
      keyFromPath(0, seed, 'co-training'),
    )
    // Self-training of view b alone with the same budget: it labels 2 × perRound points per class per round.
    const self = selfTraining(
      { x: d.b, labels: split.labels, classes: 2, truth: y, evaluate: test.b, evaluateTruth: testY },
      { base: BASE, threshold: 0, perClass: 2 * perRound, keep: 'accumulate' },
      rounds,
      keyFromPath(0, seed, 'self-training'),
    ).map((s) => s.evaluateAccuracy)
    return { co, self }
  }, [data, perRound, rounds, seed])

  const { co, self } = run
  const walk = usePlayback(co.length, { fps: 60 })
  const { pause, seek } = walk
  useEffect(() => {
    pause()
    seek(0)
  }, [seed, dependence, perClass, perRound, rounds, pause, seek])
  const at = Math.min(walk.frame, co.length - 1)
  const s = co[at]

  const ramp = useMemo(
    () => [...palette.diverging.negative, palette.diverging.midpoint[t.mode], ...palette.diverging.positive],
    [t.mode],
  )
  const panel = useCallback(
    (v: 0 | 1) => (f: Figure) => {
      const c = v === 0 ? data.d.a : data.d.b
      const idx = data.y.map((_, i) => i)
      const at = (rows: number[]) => ({ x: rows.map((i) => c[i][0]), y: rows.map((i) => c[i][1]) })
      const own = v === 0 ? 2 : 3
      const other = v === 0 ? 3 : 2
      const field = centredField(s.evaluateProbs[v], NG, NG)
      const unl = idx.filter((i) => s.source[i] === 0)
      const original = idx.filter((i) => s.source[i] === 1)
      const wrong = idx.filter((i) => s.source[i] >= 2 && s.assigned[i] !== data.y[i])
      const slot = (k: number) => (k === 0 ? t.tab0 : t.tab1)
      return cartesian(
        [
          heatmap(field, {
            x: GRID.gx,
            y: GRID.gy,
            ramp,
            centre: 0,
            range: [-0.5, 0.5],
            label: `$P(\\text{class } 1 \\mid \\text{${VIEW_NAMES[v]}}) - \\tfrac{1}{2}$`,
            opacity: 0.45,
            colourBar: v === 1,
          }),
          contours(field, { x: GRID.gx, y: GRID.gy, levels: [0], colour: t.fg, labels: false, width: 1.5 }),
          points(
            [
              { name: 'unlabelled', ...at(unl), colour: t.muted, size: 4, opacity: 0.6 },
              ...[0, 1].flatMap((k) => [
                {
                  name: `class ${k}, from the other view`,
                  ...at(idx.filter((i) => s.source[i] === other && s.assigned[i] === k)),
                  colour: slot(k),
                  size: 7,
                },
                {
                  name: `class ${k}, own pick`,
                  ...at(idx.filter((i) => s.source[i] === own && s.assigned[i] === k)),
                  colour: slot(k),
                  size: 4,
                  opacity: 0.6,
                },
              ]),
              { name: 'wrong label', ...at(wrong), colour: t.tab7, size: 6 },
              { name: 'original labels', ...at(original), colour: t.fg, size: 9 },
            ].filter((p) => p.x.length > 0),
          ),
        ],
        {
          figure: f,
          aspect: 'equal',
          x: { label: AXES[v].x, limits: [-1.05, 1.05] },
          y: { label: AXES[v].y, limits: [-1.05, 1.05] },
        },
      )
    },
    [data, s, ramp, t],
  )
  const buildA = useMemo(() => panel(0), [panel])
  const buildB = useMemo(() => panel(1), [panel])

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Co-training on two views"
      caption="Each point has two views: view a (left), whose class depends on $a_1$, and view b (right), whose class depends on $b_2$. Each view's density is uniform on the square, so the unlabelled points of one view alone say nothing about its boundary. The shading is each view's logistic classifier, $P(\text{class } 1) - \tfrac{1}{2}$, with its boundary in ink. In every round each classifier labels its most confident pool points of each class, and those labels join the shared set: large coloured points in a panel came from the other view's classifier, small ones from the panel's own; red marks a wrong label. Step through the rounds with the player. With dependence 0 the views are independent given the class, and the points one classifier receives lie anywhere in its square, including near its boundary. With dependence 1 view b is a rotated copy of view a, co-training reduces to self-training, and more of the added labels are wrong."
      controls={
        <>
          <NumberField
            label="dependence of the views"
            value={dependence}
            onChange={(v) => set({ dependence: v })}
            min={0}
            max={1}
            step={0.05}
          />
          <NumberField
            label="labels per class"
            value={perClass}
            onChange={(v) => set({ perClass: v })}
            min={1}
            max={20}
            step={1}
            integer
            ladder={[1, 2, 5, 10]}
          />
          <NumberField
            label="labels added per class per round"
            value={perRound}
            onChange={(v) => set({ perRound: v })}
            min={1}
            max={10}
            step={1}
            integer
            ladder={[1, 2, 5]}
          />
          <NumberField
            label="rounds"
            value={rounds}
            onChange={(v) => set({ rounds: v })}
            min={1}
            max={45}
            step={1}
            integer
            ladder={[10, 30, 45]}
          />
          <NumberField
            label="data seed"
            value={seed}
            onChange={(v) => set({ seed: v })}
            min={1}
            max={999}
            step={1}
            integer
          />
          <div className="w-full">
            <Player controller={walk} stamp={(k) => `round ${k}`} />
          </div>
        </>
      }
      readouts={[
        { label: 'round', value: s.t },
        { label: 'test accuracy, view a', value: formatNumber(s.testAccuracy[0]) },
        { label: 'test accuracy, view b', value: formatNumber(s.testAccuracy[1]) },
        { label: 'both views (product)', value: formatNumber(s.testAccuracy[2]) },
        { label: 'view b self-trained alone', value: formatNumber(self[Math.min(at, self.length - 1)]) },
        { label: 'wrong labels added', value: `${s.addedWrong} of ${s.added}` },
        { label: 'best one view can do', value: formatNumber(1 - data.d.viewBayesError) },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" square build={buildA} />
        <ResponsiveChart className="min-w-0" square build={buildB} />
      </div>
    </FigureFrame>
  )
}
