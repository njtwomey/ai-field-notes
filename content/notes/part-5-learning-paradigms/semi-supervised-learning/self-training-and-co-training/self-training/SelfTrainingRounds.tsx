import { useCallback, useEffect, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  Player,
  ResponsiveChart,
  useParams,
  usePlayback,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { makeBlobs } from 'omai-engine/datasets'
import { keyFromPath } from 'omai-engine/random'
import { linspace, toFlat } from 'omai-engine/tensor'
import { logisticRegression } from '../_shared/models'
import { selfTraining } from '../_shared/wrappers'

const X_RANGE: [number, number] = [-5.5, 5.5]
const GRID = toFlat(linspace(X_RANGE[0], X_RANGE[1], 221))
const BASE = logisticRegression({ l2: 1 })
const MAX_ROUNDS = 40
const LABELLED = [
  [-0.5, 0],
  [2.5, 1],
] as const

/** Where a curve of P(y = 1 | x) on the grid crosses ½ (linear interpolation; NaN if it never does). */
function crossing(p1: number[]): number {
  for (let i = 1; i < p1.length; i++)
    if ((p1[i - 1] - 0.5) * (p1[i] - 0.5) <= 0 && p1[i] !== p1[i - 1])
      return GRID[i - 1] + ((0.5 - p1[i - 1]) / (p1[i] - p1[i - 1])) * (GRID[i] - GRID[i - 1])
  return NaN
}

/**
 * Self-training of a logistic regression in one dimension, round by round: 1000 unlabelled points from two unit
 * Gaussians at ∓2 and two labelled points, as in the note's worked example.
 */
export function SelfTrainingRounds() {
  const { values: fig, set } = useParams({ tau: 0.9, seed: 4 })
  const { tau, seed } = fig
  const t = useTokens()

  const data = useMemo(() => {
    const d = makeBlobs(keyFromPath(0, seed), { centers: [[-2], [2]], counts: [500, 500], sd: 1 }).data
    const xs = [...LABELLED.map(([v]) => v), ...toFlat(d.x)]
    const truth = [...LABELLED.map(([, y]) => y), ...toFlat(d.y)]
    return { xs, truth, labels: truth.map((v, i) => (i < LABELLED.length ? v : -1)) }
  }, [seed])

  // Every round until the pseudo-labels stop changing (at most MAX_ROUNDS), with the curve on the grid.
  const rounds = useMemo(
    () =>
      selfTraining(
        {
          x: data.xs.map((v) => [v]),
          labels: data.labels,
          classes: 2,
          truth: data.truth,
          evaluate: GRID.map((v) => [v]),
        },
        { base: BASE, threshold: tau },
        MAX_ROUNDS,
        keyFromPath(0, seed, 'self-training'),
      ).map((s) => {
        const p1 = GRID.map((_, i) => s.evaluateProbs[2 * i + 1])
        return { state: s, p1, boundary: crossing(p1) }
      }),
    [data, tau, seed],
  )

  const walk = usePlayback(rounds.length, { fps: 60 })
  const { pause, seek } = walk
  useEffect(() => {
    pause()
    seek(0)
  }, [seed, tau, pause, seek])
  const r = rounds[Math.min(walk.frame, rounds.length - 1)]
  const s = r.state

  const build = useCallback(
    (f: Figure) => {
      const p1At = (i: number) => s.probs[2 * i + 1]
      const ids = data.xs.map((_, i) => i).filter((i) => i >= LABELLED.length)
      const groups = [0, 1].map((k) => ids.filter((i) => s.proposed[i] === k))
      const rest = ids.filter((i) => s.proposed[i] < 0)
      return cartesian(
        [
          lines([
            { name: 'Bayes boundary', x: [0, 0], y: [-0.05, 1.05], colour: t.muted, width: 1, opacity: 0.7 },
            {
              name: 'threshold $1 - \\tau$',
              x: [X_RANGE[0], X_RANGE[1]],
              y: [1 - tau, 1 - tau],
              colour: t.fg,
              width: 1,
            },
            ...(Number.isFinite(r.boundary)
              ? [{ name: 'model boundary', x: [r.boundary, r.boundary], y: [-0.05, 1.05], colour: t.fg, width: 2 }]
              : []),
            { name: 'fitted $P(y = 1 \\mid x)$', x: GRID, y: r.p1, colour: t.tab2, width: 2 },
          ]),
          points(
            [
              {
                name: 'not pseudo-labelled',
                x: rest.map((i) => data.xs[i]),
                y: rest.map(p1At),
                colour: t.muted,
                size: 4,
                opacity: 0.6,
              },
              ...groups.map((rows, k) => ({
                name: `pseudo-label ${k}`,
                x: rows.map((i) => data.xs[i]),
                y: rows.map(p1At),
                colour: k === 0 ? t.tab0 : t.tab1,
                size: 4,
                opacity: 0.6,
              })),
              { name: 'labelled', x: LABELLED.map(([v]) => v), y: LABELLED.map(([, y]) => y), colour: t.fg, size: 10 },
            ].filter((p) => p.x.length > 0),
          ),
        ],
        { figure: f, x: { label: 'x', limits: X_RANGE }, y: { label: 'P(y = 1 | x)', limits: [-0.05, 1.05] } },
      )
    },
    [r, s, data, tau, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Self-training round by round"
      caption="Each point is an unlabelled $x$ placed at the current model's $P(y = 1 \mid x)$, so the points lie on the fitted curve. Points above the threshold $\tau$ or below $1 - \tau$ (the two horizontal lines) are pseudo-labelled for the next round; the rest stay unlabelled. The two ink points are the labelled points. Drag the upper line to change $\tau$, and step through the rounds with the player. With $\tau = 0.9$ the boundary first moves away from the Bayes boundary $x = 0$ (grey line) and then settles near it. With $\tau$ close to 1 no point qualifies and the model never changes; with $\tau$ near 0.5 nearly every point is pseudo-labelled at once."
      controls={
        <>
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
        { label: 'boundary', value: formatNumber(r.boundary) },
        { label: 'accuracy on unlabelled', value: formatNumber(s.unlabelledAccuracy) },
        { label: 'pseudo-labels (class 0 / 1)', value: s.proposedPerClass.join(' / ') },
        { label: 'wrong pseudo-labels', value: formatNumber(s.pseudoLabelError) },
      ]}
    >
      <ResponsiveChart
        aspect={720 / 360}
        narrowAspect={1.3}
        build={build}
        overlay={
          <DraggableLine
            colour={t.tab3}
            axis="y"
            value={tau}
            onChange={(v) => set({ tau: Math.round(Math.min(0.999, Math.max(0.5, v)) * 1000) / 1000 })}
            min={0.5}
            max={0.999}
            step={0.001}
            label="threshold τ"
          />
        }
      />
    </FigureFrame>
  )
}
