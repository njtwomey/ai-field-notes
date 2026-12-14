import { useCallback, useEffect, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, Player, ResponsiveChart, usePlayback, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { perceptronAlgorithm } from 'omai-engine/linear'
import { Generator, keyFromPath } from 'omai-engine/random'
import { item } from 'omai-engine/tensor'
import { iterate } from 'omai-engine/trace'

type Vec3 = [number, number, number]
const BOX = 1.2
const N = 40
const MAX_EPOCHS = 200

/** Points uniform in [-1, 1]², labelled by a fixed line, with those closer than `gap` to the line removed. */
function makeData(seed: number, gap: number) {
  const r = new Generator(keyFromPath(0, seed))
  const angle = 2 * Math.PI * item(r.uniform([]))
  const truth: Vec3 = [Math.cos(angle), Math.sin(angle), 0.4 * item(r.uniform([])) - 0.2]
  const xs: Vec3[] = []
  const ys: number[] = []
  while (xs.length < N) {
    const x: Vec3 = [2 * item(r.uniform([])) - 1, 2 * item(r.uniform([])) - 1, 1]
    const s = truth[0] * x[0] + truth[1] * x[1] + truth[2]
    if (Math.abs(s) < gap) continue
    xs.push(x)
    ys.push(s > 0 ? 1 : -1)
  }
  return { xs, ys, truth }
}

const dot = (a: Vec3, b: Vec3) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2]

/**
 * The cyclic perceptron from w = 0 (the engine's plain perceptron over the data in order, with the intercept as w₃).
 * Returns every weight vector after each update, ending at the first pass without a mistake.
 */
function train(xs: Vec3[], ys: number[]): Vec3[] {
  const alg = perceptronAlgorithm(
    { x: xs.map((x) => [x[0], x[1]]), y: ys.map((y) => (y > 0 ? 1 : 0)) },
    { variant: 'plain', maxEpochs: MAX_EPOCHS, shuffle: false, fitIntercept: true },
    keyFromPath(0, 'perceptron'),
  )
  const history: Vec3[] = [[0, 0, 0]]
  let mistakes = 0
  for (const { state: s } of iterate(alg, { maxSteps: N * MAX_EPOCHS })) {
    if (s.mistakes > mistakes) {
      mistakes = s.mistakes
      history.push([s.w[0] ?? 0, s.w[1] ?? 0, s.b])
    }
    if (s.lastEpochMistakes === 0) break
  }
  return history
}

/** The part of the line w1·x + w2·y + w3 = 0 inside the plotted box, as two endpoints. */
function lineInBox([a, b, c]: Vec3): { x: number[]; y: number[] } {
  if (Math.abs(a) < 1e-12 && Math.abs(b) < 1e-12) return { x: [], y: [] }
  if (Math.abs(b) > Math.abs(a)) return { x: [-BOX, BOX], y: [-BOX, BOX].map((x) => -(a * x + c) / b) }
  return { x: [-BOX, BOX].map((y) => -(b * y + c) / a), y: [-BOX, BOX] }
}

export function PerceptronTraining() {
  const tk = useTokens()
  const { values, set } = useParams({ gap: 0.1, seed: 3 })
  const { seed, gap } = values

  const { xs, ys, truth, history, bound, gamma } = useMemo(() => {
    const d = makeData(seed, gap)
    const norm = Math.hypot(...d.truth)
    const u: Vec3 = [d.truth[0] / norm, d.truth[1] / norm, d.truth[2] / norm]
    const g = Math.min(...d.xs.map((x, i) => d.ys[i] * dot(u, x)))
    const R = Math.max(...d.xs.map((x) => Math.hypot(...x)))
    return { ...d, history: train(d.xs, d.ys), gamma: g, bound: (R / g) ** 2 }
  }, [seed, gap])

  const updates = history.length - 1
  // The walk-through restarts at update 0 for new data.
  const pb = usePlayback(updates + 1, { fps: 60 })
  const { pause, seek } = pb
  useEffect(() => {
    pause()
    seek(0)
  }, [history, pause, seek])
  const step = Math.min(pb.frame, updates)
  const w = history[step]
  const mistakes = xs.filter((x, i) => ys[i] * dot(w, x) <= 0).length

  const build = useCallback(
    (fig: Figure) => {
      const current = lineInBox(w)
      const reference = lineInBox(truth)
      const sets = [0, 1].flatMap((g) => {
        const idx = ys.flatMap((y, i) => ((y > 0 ? 1 : 0) === g ? [i] : []))
        if (idx.length === 0) return []
        return [
          {
            name: g === 1 ? '$y = +1$' : '$y = -1$',
            x: idx.map((i) => xs[i][0]),
            y: idx.map((i) => xs[i][1]),
            colour: g === 1 ? tk.tab1 : tk.tab0,
            symbol: g === 1 ? ('rect' as const) : ('circle' as const),
          },
        ]
      })
      return cartesian(
        [
          points(sets),
          lines([
            { name: 'labelling line', ...reference, colour: tk.muted, width: 1, opacity: 0.7, dash: 'dashed' },
            ...(current.x.length > 0 ? [{ name: `boundary after ${step} updates`, ...current, colour: tk.fg }] : []),
          ]),
        ],
        {
          figure: fig,
          aspect: 'equal',
          x: { label: '$x_1$', limits: [-BOX, BOX] },
          y: { label: '$x_2$', limits: [-BOX, BOX] },
        },
      )
    },
    [xs, ys, truth, w, step, tk],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Perceptron updates until every point is on the right side"
      caption="Forty points are labelled by the dashed line; points closer to it than the gap are removed. The perceptron starts from $\mathbf{w} = \mathbf{0}$ and cycles through the data, adding $y \mathbf{x}$ to $\mathbf{w}$ at each mistake. Play or scrub through the updates to watch the boundary move; the seed's + button draws new data. Shrinking the gap shrinks the margin $\gamma$, and the number of updates grows, always below the bound $(R/\gamma)^2$."
      playback={pb}
      controls={
        <div className="flex w-full flex-col gap-3">
          <div className="flex flex-wrap gap-3">
            <NumberField
              label="gap around the labelling line"
              value={gap}
              onChange={(v) => set({ gap: v })}
              min={0.01}
              max={0.4}
              step={0.01}
            />
            <NumberField
              label="seed"
              value={seed}
              onChange={(v) => set({ seed: v })}
              min={0}
              step={1}
              integer
              slider={false}
            />
          </div>
          <Player controller={pb} stamp={(k) => `update ${k} of ${updates}`} />
        </div>
      }
      readouts={[
        { label: 'updates to converge', value: `${updates}` },
        { label: 'mistakes at this update', value: `${mistakes}` },
        { label: 'margin $\\gamma$ of the labelling line', value: formatNumber(gamma) },
        { label: 'bound $(R/\\gamma)^2$', value: formatNumber(bound) },
      ]}
    >
      <div className="mx-auto w-full max-w-md">
        <ResponsiveChart square build={build} />
      </div>
    </FigureFrame>
  )
}
