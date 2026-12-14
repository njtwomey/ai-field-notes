import { useCallback, useEffect, useMemo, useState } from 'react'
import { cartesian, lines, points, type Curve, type PointSet } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  alongAxis,
  chain,
  DraggableLine,
  DraggablePoints,
  FigureFrame,
  inBox,
  NumberField,
  Player,
  ResponsiveChart,
  usePlayback,
  useParams,
  useTokens,
  useHeldRange,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { Generator, keyFromPath } from 'omai-engine/random'
import { item } from 'omai-engine/tensor'
import { slotColour, zeroRange } from '../../_shared/figure-helpers'

const HORIZON = 400
/** The first round shown: every arm has been pulled once, so every interval is finite. */
const FIRST = 3
const START_MEANS = [0.6, 0.45, 0.3]

type Trajectory = {
  /** Pull counts after t rounds, t = 0 … HORIZON. */
  n: number[][]
  /** Reward sums after t rounds. */
  s: number[][]
}

/** One run of the index policy μ̂ + √(c ln t / n) on Bernoulli arms; every arm is pulled once first. */
function runUcb(means: number[], c: number, seed: number): Trajectory {
  const k = means.length
  const r = new Generator(keyFromPath(0, seed))
  const n = new Array<number>(k).fill(0)
  const s = new Array<number>(k).fill(0)
  const out: Trajectory = { n: [n.slice()], s: [s.slice()] }
  for (let t = 1; t <= HORIZON; t++) {
    let arm = n.findIndex((v) => v === 0)
    if (arm < 0) {
      let best = -Infinity
      for (let i = 0; i < k; i++) {
        const index = s[i] / n[i] + Math.sqrt((c * Math.log(t)) / n[i])
        if (index > best) [best, arm] = [index, i]
      }
    }
    // Draw a reward for every arm each round and keep the pulled one, so moving one arm's mean leaves the others' draws.
    const draws = means.map((m) => (item(r.uniform([])) < m ? 1 : 0))
    n[arm] += 1
    s[arm] += draws[arm]
    out.n.push(n.slice())
    out.s.push(s.slice())
  }
  return out
}

/**
 * UCB1 round by round: each arm's empirical mean and confidence interval, whose top is the index; the pull counts over
 * time against c ln t / Δ². The true means and the round are draggable.
 */
export function UcbStepper() {
  const tk = useTokens()
  const [means, setMeans] = useState(START_MEANS)
  const { values, set } = useParams({ c: 2, seed: 3 })
  const { c, seed } = values

  const meansKey = means.join(',')
  const traj = useMemo(() => runUcb(meansKey.split(',').map(Number), c, seed), [meansKey, c, seed])
  // One frame per round from FIRST to HORIZON; a new problem restarts the walk-through at its first round.
  const playback = usePlayback(HORIZON - FIRST + 1, { fps: 60 })
  const { pause, seek } = playback
  const problem = `${meansKey}/${c}/${seed}`
  useEffect(() => {
    pause()
    seek(0)
  }, [problem, pause, seek])
  const t = FIRST + Math.min(playback.frame, HORIZON - FIRST)
  const next = t + 1
  const { n, radius, est, index } = useMemo(() => {
    const counts = traj.n[t]
    const sums = traj.s[t]
    const r = counts.map((v) => Math.sqrt((c * Math.log(t + 1)) / v))
    const e = counts.map((v, i) => sums[i] / v)
    return { n: counts, radius: r, est: e, index: e.map((m, i) => m + r[i]) }
  }, [traj, t, c])
  const chosen = index.indexOf(Math.max(...index))
  const best = Math.max(...means)

  const buildArms = useCallback(
    (fig: Figure) => {
      const intervals: Curve[] = means.map((_, i) => ({
        name: `arm ${i + 1}: interval`,
        x: [i + 1, i + 1],
        y: [est[i] - radius[i], index[i]],
        colour: slotColour(tk, i),
        width: 2,
      }))
      const dots: PointSet[] = means.map((_, i) => ({
        name: `arm ${i + 1}: index and mean`,
        x: [i + 1, i + 1],
        y: [est[i], index[i]],
        colour: slotColour(tk, i),
        size: 8,
      }))
      dots.push({
        name: 'true mean (drag)',
        x: means.map((_, i) => i + 1),
        y: means,
        colour: tk.fg,
        symbol: 'diamond',
        size: 12,
      })
      return cartesian([lines(intervals), points(dots)], {
        figure: fig,
        x: { label: 'arm', limits: [0.5, 3.5], ticks: { interval: 1 } },
        y: { label: 'reward', limits: [0, 1.6] },
      })
    },
    [means, est, radius, index, tk],
  )

  const ts = useMemo(() => Array.from({ length: HORIZON }, (_, i) => i + 1), [])
  const counts = useMemo(() => {
    const curves = means.map((_, i) => ts.map((v) => traj.n[v][i]))
    const guides = means.map((m) => (m < best ? ts.map((v) => (c * Math.log(v)) / (best - m) ** 2) : null))
    return { curves, guides }
  }, [means, ts, traj, best, c])
  const countY = useHeldRange(zeroRange(counts.curves.flat()))
  const buildCounts = useCallback(
    (fig: Figure) => {
      const curves: Curve[] = means.map((_, i) => ({
        name: `$N_{${i + 1}}(t)$`,
        x: ts,
        y: counts.curves[i],
        colour: slotColour(tk, i),
        width: 2,
      }))
      means.forEach((_, i) => {
        const g = counts.guides[i]
        if (g)
          curves.push({
            name: `$c \\ln t / \\Delta^2$ for arm ${i + 1}`,
            x: ts,
            y: g,
            colour: slotColour(tk, i),
            dash: 'dashed',
            width: 2,
          })
      })
      return cartesian([lines(curves)], {
        figure: fig,
        x: { label: 'round $t$', limits: [0, HORIZON] },
        y: { label: 'pulls', limits: countY },
      })
    },
    [means, ts, counts, countY, tk],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="UCB1 round by round"
      caption="Three Bernoulli arms whose true means are the diamonds, dragged by their amber handles. Left: after $t$ rounds, each arm's empirical mean (lower dot) and index (upper dot), the top of a confidence interval of half-width $\sqrt{c \ln t / N}$, with $N$ the arm's pull count. The arm with the highest index is pulled next. Right: pull counts. Play to watch the intervals shrink and the pulls concentrate on the best arm, or drag the amber vertical line to move through the rounds. A suboptimal arm's count tracks the dashed curve $c \ln t / \Delta^2$, with $\Delta$ its gap to the best mean, the count at which its index falls below the best mean. With $c$ near 0 the policy is greedy and can lock onto a wrong arm; with large $c$ it explores for longer."
      controls={
        <>
          <NumberField
            label="exploration constant $c$ (UCB1: 2)"
            value={c}
            onChange={(v) => set({ c: v })}
            min={0.05}
            max={6}
            step={0.05}
          />
          <NumberField
            label="seed"
            value={seed}
            onChange={(v) => set({ seed: v })}
            min={1}
            max={40}
            step={1}
            integer
            format={(v) => String(v)}
          />
          <Player controller={playback} stamp={(k) => `round $t$ = ${FIRST + k}`} />
        </>
      }
      playback={playback}
      readouts={[
        ...index.map((v, i) => ({
          label: `arm ${i + 1}: N, mean, index`,
          value: `${n[i]}, ${formatNumber(est[i])}, ${formatNumber(v)}`,
        })),
        { label: `pulled in round ${next}`, value: `arm ${chosen + 1}` },
      ]}
    >
      {/* min-w-0: a chart's fixed-width canvas would otherwise set its column's minimum and push the grid past the frame. */}
      <div className="grid gap-4 md:grid-cols-[1fr_2fr]">
        <ResponsiveChart
          className="min-w-0"
          aspect={240 / 280}
          build={buildArms}
          overlay={
            <DraggablePoints
              points={means.map((m, i): [number, number] => [i + 1, m])}
              constrainEach={(i) => chain(alongAxis('y', i + 1), inBox([i + 1, i + 1], [0.05, 0.95]))}
              colour={tk.tab3}
              labels={means.map((_, i) => `arm ${i + 1}`)}
              onChange={(pts) =>
                setMeans((prev) =>
                  prev.map((v, j) => {
                    const p = pts[j]
                    return p ? Math.min(0.95, Math.max(0.05, Math.round(p[1] * 100) / 100)) : v
                  }),
                )
              }
            />
          }
        />
        <ResponsiveChart
          className="min-w-0"
          aspect={480 / 280}
          build={buildCounts}
          overlay={
            <DraggableLine
              colour={tk.tab3}
              axis="x"
              value={t}
              onChange={(x) => seek(Math.min(HORIZON, Math.max(FIRST, Math.round(x))) - FIRST)}
              min={FIRST}
              max={HORIZON}
              step={1}
              label="round"
            />
          }
        />
      </div>
    </FigureFrame>
  )
}
