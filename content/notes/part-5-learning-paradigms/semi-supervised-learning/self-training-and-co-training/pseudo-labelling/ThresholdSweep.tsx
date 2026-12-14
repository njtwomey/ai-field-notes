import { useCallback, useEffect, useMemo, useState } from 'react'
import palette from '@design/palette.json'
import { cartesian, contours, heatmap, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  Player,
  ResponsiveChart,
  useJob,
  useParams,
  usePlayback,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { generate } from 'omai-engine/data'
import { moons } from 'omai-engine/datasets'
import { keyFromPath } from 'omai-engine/random'
import { toArray, toFlat } from 'omai-engine/tensor'
import { centredField, predictionGrid, randomFeatureLogistic } from '../_shared/models'
import { labelPerClass, selfTraining } from '../_shared/wrappers'

const N = 300
const NX = 41
const NY = 31
const X_RANGE: [number, number] = [-1.5, 2.5]
const Y_RANGE: [number, number] = [-1, 1.5]
const GRID = predictionGrid(X_RANGE, Y_RANGE, NX, NY)
const SWEEP = [0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.925, 0.95, 0.975, 0.99]
// A smooth nonlinear classifier: logistic regression on 40 fixed random Fourier features (lengthscale 0.6).
const BASE = randomFeatureLogistic({ components: 40, lengthscale: 0.6, l2: 0.01, seed: 1 })

type SweepPoint = { share: number; error: number; accuracy: number; baseline: number }
const NO_SWEEP: SweepPoint[] = []

/** The last value that was defined, kept while a new one is computed. */
function useLastResult<R>(result: R | undefined, initial: R): R {
  const [held, setHeld] = useState(initial)
  if (result !== undefined && result !== held) setHeld(result)
  return result ?? held
}

/**
 * Pseudo-labelling on two moons with a few labels per class: the confidence threshold against the number and the
 * error rate of the pseudo-labels, and the accuracy the run reaches.
 */
export function ThresholdSweep() {
  const { values: fig, set } = useParams({ tau: 0.9, perClass: 4, rounds: 10, seed: 3 })
  const { tau, perClass, rounds, seed } = fig
  const t = useTokens()

  const data = useMemo(() => {
    const d = generate(moons, { knobs: { n: N, noise: 0.12, spacing: 'random' }, key: keyFromPath(0, seed) }).data
    const x = toArray(d.x) as number[][]
    const y = toFlat(d.y)
    const split = labelPerClass(y, perClass, keyFromPath(0, seed, 'split'))
    return { x, y, split, px: x.map((r) => r[0]), py: x.map((r) => r[1]) }
  }, [seed, perClass])

  const problem = useMemo(() => ({ x: data.x, labels: data.split.labels, classes: 2, truth: data.y }), [data])
  const runKey = useMemo(() => keyFromPath(0, seed, 'self-training'), [seed])

  // The run at the chosen threshold, with the grid probabilities of every round.
  const states = useMemo(
    () => selfTraining({ ...problem, evaluate: GRID.points }, { base: BASE, threshold: tau }, rounds, runKey),
    [problem, tau, rounds, runKey],
  )

  // The sweep: round-0 pseudo-labels and the accuracy after the full run, for each threshold (in slices).
  const stages = useMemo(
    () => [
      {
        name: 'sweeping thresholds',
        run: function* () {
          const out: SweepPoint[] = []
          for (const [k, th] of SWEEP.entries()) {
            const tr = selfTraining(problem, { base: BASE, threshold: th }, rounds, runKey)
            const first = tr[0]
            out.push({
              share: first.proposedCount / data.split.unlabelled.length,
              error: first.proposedCount > 0 ? first.pseudoLabelError : 0,
              accuracy: tr[tr.length - 1].unlabelledAccuracy,
              baseline: first.unlabelledAccuracy,
            })
            yield (k + 1) / SWEEP.length
          }
          return out
        },
      },
    ],
    [problem, rounds, runKey, data],
  )
  const job = useJob<SweepPoint[]>({ stages, inputs: [stages] })
  const sw = useLastResult(job.phase === 'done' ? job.result : undefined, NO_SWEEP)
  const stale = job.phase === 'running'

  const walk = usePlayback(states.length, { fps: 60 })
  const { pause, seek } = walk
  useEffect(() => {
    pause()
    seek(0)
  }, [seed, perClass, rounds, tau, pause, seek])
  const s = states[Math.min(walk.frame, states.length - 1)]
  const baseline = sw[0]?.baseline ?? NaN

  const field = useMemo(() => centredField(s.evaluateProbs, NX, NY), [s])
  const surface = useMemo(
    () => [
      heatmap(field, {
        x: GRID.gx,
        y: GRID.gy,
        ramp: [...palette.diverging.negative, palette.diverging.midpoint[t.mode], ...palette.diverging.positive],
        centre: 0,
        range: [-0.5, 0.5],
        label: '$P(\\text{class } 1) - \\tfrac{1}{2}$',
        opacity: 0.5,
      }),
      contours(field, { x: GRID.gx, y: GRID.gy, levels: [0], colour: t.fg, labels: false, width: 1.5 }),
    ],
    [field, t.mode, t.fg],
  )
  const buildData = useCallback(
    (f: Figure) => {
      const U = data.split.unlabelled
      const at = (rows: number[]) => ({ x: rows.map((i) => data.px[i]), y: rows.map((i) => data.py[i]) })
      const right = [0, 1].map((k) => U.filter((i) => s.proposed[i] === k && data.y[i] === k))
      const wrong = U.filter((i) => s.proposed[i] >= 0 && s.proposed[i] !== data.y[i])
      const rest = U.filter((i) => s.proposed[i] < 0)
      return cartesian(
        [
          ...surface,
          points(
            [
              { name: 'below threshold', ...at(rest), colour: t.muted, size: 4, opacity: 0.6 },
              ...right.map((rows, k) => ({
                name: `pseudo-label ${k}`,
                ...at(rows),
                colour: k === 0 ? t.tab0 : t.tab1,
                size: 4,
                opacity: 0.6,
              })),
              { name: 'wrong pseudo-label', ...at(wrong), colour: t.tab7, size: 6 },
              { name: 'labelled', ...at(data.split.labelled), colour: t.fg, size: 9 },
            ].filter((p) => p.x.length > 0),
          ),
        ],
        { figure: f, aspect: 'equal', x: { label: '$x_1$', limits: X_RANGE }, y: { label: '$x_2$', limits: Y_RANGE } },
      )
    },
    [surface, data, s, t],
  )
  const buildSweep = useCallback(
    (f: Figure) =>
      cartesian(
        [
          lines([
            ...(sw.length
              ? [
                  { name: 'share pseudo-labelled, round 0', y: sw.map((v) => v.share), colour: t.tab0 },
                  { name: 'wrong among them, round 0', y: sw.map((v) => v.error), colour: t.tab1 },
                  { name: 'accuracy after the last round', y: sw.map((v) => v.accuracy), colour: t.tab2 },
                ].map((c) => ({ ...c, x: SWEEP, width: 2, markers: true, opacity: stale ? 0.4 : 1 }))
              : []),
            ...(Number.isFinite(baseline)
              ? [
                  {
                    name: 'labels alone',
                    x: [0.5, 1],
                    y: [baseline, baseline],
                    colour: t.muted,
                    width: 1,
                    opacity: 0.7,
                    dash: 'dashed' as const,
                  },
                ]
              : []),
          ]),
        ],
        { figure: f, x: { label: 'threshold $\\tau$', limits: [0.5, 1] }, y: { label: 'fraction', limits: [0, 1.02] } },
      ),
    [sw, baseline, stale, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="The confidence threshold of pseudo-labelling"
      caption="Left: two moons with a few labelled points per class (ink). The shading is the model's $P(\text{class } 1) - \tfrac{1}{2}$ in the current round, with its boundary in ink. Coloured points carry a pseudo-label for the next round, red ones a wrong pseudo-label; grey points are below the threshold. Right: for each threshold, the share of unlabelled points pseudo-labelled in round 0, the share of those that are wrong, and the accuracy on the unlabelled points after the last round; the dashed line is the model fitted to the labels alone. Drag the vertical line to set $\tau$ and step through the rounds with the player. At $\tau = 0.5$ every point is pseudo-labelled at once, mistakes included, and the refit reproduces them; a threshold near 0.9 admits only correct labels at first and lets the boundary move in later rounds; near 0.99 almost nothing qualifies."
      controls={
        <>
          <NumberField
            label="labels per class"
            value={perClass}
            onChange={(v) => set({ perClass: v })}
            min={1}
            max={30}
            step={1}
            integer
            ladder={[1, 2, 4, 8, 16]}
          />
          <NumberField
            label="rounds"
            value={rounds}
            onChange={(v) => set({ rounds: v })}
            min={1}
            max={40}
            step={1}
            integer
            ladder={[1, 5, 10, 20]}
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
        { label: 'pseudo-labels', value: s.proposedCount },
        { label: 'wrong pseudo-labels', value: formatNumber(s.pseudoLabelError) },
        { label: 'accuracy on unlabelled', value: formatNumber(s.unlabelledAccuracy) },
        { label: 'labels alone', value: formatNumber(baseline) },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" aspect={360 / 280} build={buildData} />
        <ResponsiveChart
          className="min-w-0"
          aspect={360 / 280}
          build={buildSweep}
          overlay={
            <DraggableLine
              colour={t.tab3}
              axis="x"
              value={tau}
              onChange={(v) => set({ tau: Math.round(Math.min(0.995, Math.max(0.5, v)) * 200) / 200 })}
              min={0.5}
              max={0.995}
              step={0.005}
              label="τ"
            />
          }
        />
      </div>
    </FigureFrame>
  )
}
