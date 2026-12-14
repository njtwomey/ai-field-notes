import { useCallback, useEffect, useMemo } from 'react'
import palette from '@design/palette.json'
import { cartesian, contours, heatmap, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, Player, ResponsiveChart, useParams, usePlayback, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { generate } from 'omai-engine/data'
import { moons } from 'omai-engine/datasets'
import { keyFromPath } from 'omai-engine/random'
import { toArray, toFlat } from 'omai-engine/tensor'
import { predictionGrid, randomFeatureLogistic } from '../_shared/models'
import { labelPerClass, triTraining } from '../_shared/wrappers'

const N = 300
const NX = 41
const NY = 31
const X_RANGE: [number, number] = [-1.5, 2.5]
const Y_RANGE: [number, number] = [-1, 1.5]
const GRID = predictionGrid(X_RANGE, Y_RANGE, NX, NY)
// Each learner: logistic regression on 40 fixed random Fourier features; diversity comes from the bootstrap samples.
const BASE = randomFeatureLogistic({ components: 40, lengthscale: 0.6, l2: 0.01, seed: 1 })

/**
 * Tri-training on two moons: three learners fitted on bootstrap samples of the labels; each round, a learner is
 * refitted on the points the other two agree on, when the other two's estimated error has fallen enough.
 */
export function TriTrainingVotes() {
  const { values: fig, set } = useParams({ perClass: 4, rounds: 10, seed: 4 })
  const { perClass, rounds, seed } = fig
  const t = useTokens()

  const data = useMemo(() => {
    const d = generate(moons, { knobs: { n: N, noise: 0.15, spacing: 'random' }, key: keyFromPath(0, seed) }).data
    const x = toArray(d.x) as number[][]
    const y = toFlat(d.y)
    const split = labelPerClass(y, perClass, keyFromPath(0, seed, 'split'))
    return { x, y, split, px: x.map((r) => r[0]), py: x.map((r) => r[1]) }
  }, [seed, perClass])

  const states = useMemo(
    () =>
      triTraining(
        { x: data.x, labels: data.split.labels, classes: 2, truth: data.y, evaluate: GRID.points },
        { base: BASE },
        rounds,
        keyFromPath(0, seed, 'tri-training'),
      ),
    [data, rounds, seed],
  )

  const walk = usePlayback(states.length, { fps: 60 })
  const { pause, seek } = walk
  useEffect(() => {
    pause()
    seek(0)
  }, [seed, perClass, rounds, pause, seek])
  const s = states[Math.min(walk.frame, states.length - 1)]

  const U = data.split.unlabelled
  const L = data.split.labelled
  // Votes for class 1 on the grid, centred: −1.5 (all three say 0) to +1.5 (all three say 1).
  const votes = useMemo(
    () =>
      Array.from({ length: NY }, (_, r) =>
        Array.from({ length: NX }, (_, c) => s.evaluateDecisions.reduce((a, d) => a + d[r * NX + c], 0) - 1.5),
      ),
    [s],
  )
  const surface = useMemo(
    () => [
      heatmap(votes, {
        x: GRID.gx,
        y: GRID.gy,
        ramp: [...palette.diverging.negative, palette.diverging.midpoint[t.mode], ...palette.diverging.positive],
        centre: 0,
        range: [-1.5, 1.5],
        label: 'votes for class 1 − 1.5',
        opacity: 0.5,
      }),
      contours(votes, { x: GRID.gx, y: GRID.gy, levels: [0], colour: t.fg, labels: false, width: 1.5 }),
    ],
    [votes, t.mode, t.fg],
  )
  const buildData = useCallback(
    (f: Figure) => {
      const at = (rows: number[]) => ({ x: rows.map((i) => data.px[i]), y: rows.map((i) => data.py[i]) })
      // A point used as a pseudo-label by at least one learner in its last refit.
      const used = U.filter((i) => s.pseudo.some((p) => p[i] >= 0))
      const label = (i: number) => s.pseudo.map((p) => p[i]).find((v) => v >= 0) ?? -1
      const right = [0, 1].map((k) => used.filter((i) => label(i) === k && data.y[i] === k))
      const wrong = used.filter((i) => label(i) !== data.y[i])
      const unused = U.filter((i) => !s.pseudo.some((p) => p[i] >= 0))
      return cartesian(
        [
          ...surface,
          points(
            [
              { name: 'not used', ...at(unused), colour: t.muted, size: 4, opacity: 0.6 },
              ...right.map((rows, k) => ({
                name: `pseudo-label ${k}`,
                ...at(rows),
                colour: k === 0 ? t.tab0 : t.tab1,
                size: 4,
                opacity: 0.6,
              })),
              { name: 'wrong pseudo-label', ...at(wrong), colour: t.tab7, size: 6 },
              { name: 'labelled', ...at(L), colour: t.fg, size: 9 },
            ].filter((p) => p.x.length > 0),
          ),
        ],
        { figure: f, aspect: 'equal', x: { label: '$x_1$', limits: X_RANGE }, y: { label: '$x_2$', limits: Y_RANGE } },
      )
    },
    [surface, data, U, L, s, t],
  )
  const buildCurves = useCallback(
    (f: Figure) => {
      const accuracyOf = (d: Int32Array) => U.filter((i) => d[i] === data.y[i]).length / U.length
      const rx = states.map((st) => st.t)
      return cartesian(
        [
          lines([
            ...[0, 1, 2].map((j) => ({
              name: `learner $h_${j + 1}$`,
              x: rx,
              y: states.map((st) => accuracyOf(st.decisions[j])),
              colour: [t.tab0, t.tab1, t.tab2][j],
              width: 1,
              opacity: 0.45,
              markers: true,
            })),
            {
              name: 'majority vote',
              x: rx,
              y: states.map((st) => st.unlabelledAccuracy),
              colour: t.fg,
              width: 2,
              markers: true,
            },
          ]),
        ],
        {
          figure: f,
          x: { label: 'round', limits: [0, Math.max(1, states.length - 1)] },
          y: { label: 'accuracy on unlabelled' },
        },
      )
    },
    [states, U, data, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Tri-training round by round"
      caption="Left: the shading counts the three learners voting for class 1, from all three for class 0 (one end) to all three for class 1 (the other); the ink line is the majority boundary. Ink points are the labels; coloured points were given to some learner as pseudo-labels because the other two agreed on them, red ones wrongly; grey points were not used. Right: accuracy on the unlabelled points of each learner and of the majority vote. Step through the rounds with the player. With few labels the estimated error of a pair is often 0 on the labelled set; a learner whose pair has error 0 takes every point the pair agrees on, and once every estimate is 0 none can fall further and the loop stops. A pair with a non-zero error, such as $h_2$'s in round 1 with data seed 4, admits only a small random subsample."
      controls={
        <>
          <NumberField
            label="labels per class"
            value={perClass}
            onChange={(v) => set({ perClass: v })}
            min={1}
            max={20}
            step={1}
            integer
            ladder={[2, 4, 8]}
          />
          <NumberField
            label="most rounds"
            value={rounds}
            onChange={(v) => set({ rounds: v })}
            min={1}
            max={30}
            step={1}
            integer
            ladder={[5, 10, 30]}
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
        { label: 'majority vote accuracy', value: formatNumber(s.unlabelledAccuracy) },
        {
          label: 'refitted this round',
          value:
            s.updated
              .map((u, j) => (u ? `h${j + 1}` : ''))
              .filter(Boolean)
              .join(', ') || 'none',
        },
        { label: "$e'$ of $h_1$, $h_2$, $h_3$", value: s.errorBound.map((e) => formatNumber(e)).join(', ') },
        { label: "$l'$ of $h_1$, $h_2$, $h_3$", value: s.lastSize.join(', ') },
        { label: 'wrong pseudo-labels', value: formatNumber(s.pseudoLabelError) },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" aspect={360 / 280} build={buildData} />
        <ResponsiveChart className="min-w-0" aspect={360 / 280} build={buildCurves} />
      </div>
    </FigureFrame>
  )
}
