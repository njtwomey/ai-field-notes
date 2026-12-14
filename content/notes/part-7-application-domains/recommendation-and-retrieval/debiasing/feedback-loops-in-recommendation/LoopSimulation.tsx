import { useCallback, useEffect, useMemo } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, Player, ResponsiveChart, useParams, usePlayback, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { Generator, keyFromPath } from 'omai-engine/random'
import { toFlat } from 'omai-engine/tensor'

const ITEMS = 40
const SLATE = 5
const USERS = 100
const ROUNDS = 40
const ROUND_AXIS = Array.from({ length: ROUNDS }, (_, t) => t + 1)
/** Player frames per round: the curves grow smoothly between rounds. */
const SUB = 6
const FRAMES = (ROUNDS - 1) * SUB + 1

/** The first ⌊pos⌋ values of a per-round series, then its linear interpolation at the fractional round pos. */
function upTo(y: number[], pos: number): { x: number[]; y: number[] } {
  const t = Math.floor(pos)
  const frac = pos - t
  if (frac === 0) return { x: ROUND_AXIS.slice(0, t), y: y.slice(0, t) }
  return { x: [...ROUND_AXIS.slice(0, t), pos], y: [...y.slice(0, t), y[t - 1] + frac * (y[t] - y[t - 1])] }
}

type Policy = 'clicks' | 'ctr' | 'explore'
type Trace = { gini: number[]; regret: number[]; distinct: number[] }

/** Uniform draws from a generator, taken in blocks of 4096 so a long run is not one tensor per draw. */
function uniforms(r: Generator): () => number {
  let block: number[] = []
  let at = 0
  return () => {
    if (at === block.length) {
      block = toFlat(r.uniform([4096]))
      at = 0
    }
    return block[at++]
  }
}

/** Gini coefficient of a non-negative vector: 0 when all equal, near 1 when one entry holds everything. */
function gini(x: number[]): number {
  const s = [...x].sort((a, b) => a - b)
  const n = s.length
  const total = s.reduce((a, b) => a + b, 0)
  if (total === 0) return 0
  const weighted = s.reduce((acc, v, i) => acc + (i + 1) * v, 0)
  return (2 * weighted) / (n * total) - (n + 1) / n
}

/**
 * Each round, USERS users see a slate of SLATE items ranked by the policy's score and click item i at rank k with
 * probability π(k)·a_i, π(k) = 1/k. Scores use only logged data. 'clicks' ranks by total clicks (popularity); 'ctr'
 * ranks by smoothed click rate per impression, ignoring position; 'explore' is 'ctr' with a share ε of slots filled at
 * random. Items start with a small random head start in clicks, as if from an earlier system.
 */
function simulate(policy: Policy, eps: number, seed: number): Trace {
  const u01 = uniforms(new Generator(keyFromPath(0, seed)))
  const appeal = Array.from({ length: ITEMS }, () => 0.05 + 0.6 * u01() ** 2)
  const best = [...appeal].sort((a, b) => b - a)
  const oracle = best.slice(0, SLATE).reduce((s, a, k) => s + a / (k + 1), 0)
  const clicks = Array.from({ length: ITEMS }, () => Math.floor(6 * u01()))
  const shown = Array.from({ length: ITEMS }, () => 10)
  const exposure = new Array(ITEMS).fill(0)
  const trace: Trace = { gini: [], regret: [], distinct: [] }
  let cumRegret = 0
  for (let t = 0; t < ROUNDS; t++) {
    const score = clicks.map((c, i) => (policy === 'clicks' ? c : (c + 1) / (shown[i] + 10)))
    const ranked = score.map((s, i) => ({ s, i })).sort((a, b) => b.s - a.s)
    let expected = 0
    for (let u = 0; u < USERS; u++) {
      const slate: number[] = []
      let next = 0
      while (slate.length < SLATE) {
        let pick: number
        if (policy === 'explore' && u01() < eps) pick = Math.floor(u01() * ITEMS)
        else {
          while (slate.includes(ranked[next].i)) next++
          pick = ranked[next].i
        }
        if (!slate.includes(pick)) slate.push(pick)
      }
      slate.forEach((i, k) => {
        const p = appeal[i] / (k + 1)
        expected += p
        exposure[i] += 1 / (k + 1)
        shown[i] += 1
        if (u01() < p) clicks[i]++
      })
    }
    cumRegret += oracle - expected / USERS
    trace.gini.push(gini(exposure))
    trace.regret.push(cumRegret)
    trace.distinct.push(exposure.filter((e) => e > 0).length)
  }
  return trace
}

/** Popularity-driven, click-rate-driven and exploring policies, round by round. */
export function LoopSimulation() {
  const tk = useTokens()
  const { values, set } = useParams({ eps: 0.2, seed: 3 })
  const { eps, seed } = values

  const traces = useMemo(
    () => ({
      clicks: simulate('clicks', 0, seed),
      ctr: simulate('ctr', 0, seed),
      explore: simulate('explore', eps, seed),
    }),
    [eps, seed],
  )
  // Frame f is round 1 + f/SUB; a new simulation restarts at round 1.
  const playback = usePlayback(FRAMES, { fps: 60 })
  const { pause, seek } = playback
  useEffect(() => {
    pause()
    seek(0)
  }, [traces, pause, seek])
  const pos = 1 + Math.min(playback.frame, FRAMES - 1) / SUB
  const t = Math.floor(pos)

  const build = useCallback(
    (fig: Figure) => {
      return cartesian(
        [
          lines([
            { name: 'rank by total clicks', ...upTo(traces.clicks.gini, pos), colour: tk.tab0 },
            { name: 'rank by click rate', ...upTo(traces.ctr.gini, pos), colour: tk.tab1 },
            {
              name: `click rate + $\\varepsilon$ = ${eps} exploration`,
              ...upTo(traces.explore.gini, pos),
              colour: tk.tab2,
            },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'round', limits: [1, ROUNDS] },
          y: { label: 'Gini of cumulative exposure', limits: [0, 1] },
        },
      )
    },
    [traces, pos, eps, tk],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="A feedback loop in simulation"
      controls={
        <>
          <NumberField
            label="exploration share $\varepsilon$"
            value={eps}
            onChange={(v) => set({ eps: v })}
            min={0.05}
            max={0.5}
            step={0.05}
          />
          <NumberField label="seed" value={seed} onChange={(v) => set({ seed: v })} min={1} max={20} step={1} integer />
          <Player controller={playback} stamp={(k) => `round ${Math.floor(1 + k / SUB)} of ${ROUNDS}`} />
        </>
      }
      playback={playback}
      readouts={[
        {
          label: 'items ever shown (clicks / rate / explore)',
          value: `${traces.clicks.distinct[t - 1]} / ${traces.ctr.distinct[t - 1]} / ${traces.explore.distinct[t - 1]} of ${ITEMS}`,
        },
        { label: 'cumulative regret per user, total clicks', value: formatNumber(traces.clicks.regret[t - 1]) },
        { label: 'click rate', value: formatNumber(traces.ctr.regret[t - 1]) },
        { label: 'with exploration', value: formatNumber(traces.explore.regret[t - 1]) },
      ]}
      caption="Forty items with hidden appeal; each round a hundred users see a five-item slate with position bias $\pi(k) = 1/k$ at slot $k$, and the system re-ranks from the clicks it has logged. Ranking by total clicks locks in at once: the items with a head start are the only ones ever shown, they collect all the clicks, and exposure stays concentrated (Gini near 0.9). Ranking by click rate lets a shown item whose rate falls be replaced by an untried one, so more items get a chance. Random exploration shows every item; it lowers concentration and, depending on the seed, costs or saves reward. Regret is the expected clicks lost per user against always showing the five best items. Play to watch the exposure concentrate round by round, or step through the rounds with the player's step buttons; change the seed to redraw the items."
    >
      <ResponsiveChart aspect={720 / 280} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}
