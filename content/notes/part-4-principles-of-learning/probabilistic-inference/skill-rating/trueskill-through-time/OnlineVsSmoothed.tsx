import { useCallback, useEffect, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, Player, ResponsiveChart, useParams, usePlayback, useTokens, Choice } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { trueskillThroughTimeAlgorithm, type SkillEstimate } from 'omai-engine/message-passing'
import { iterate } from 'omai-engine/trace'
import { TS_DEFAULTS } from '../_shared/skill'

const NAMES = ['A', 'B', 'C', 'D', 'E', 'F']
/** Winner, loser. A beats B, C beats D, E beats F, then B beats C and D beats E. */
const PLAYED: [number, number][] = [
  [0, 1],
  [2, 3],
  [4, 5],
  [1, 2],
  [3, 4],
]
const MAX_SWEEPS = 8
/** Player frames per sweep; means and standard deviations are interpolated in between. */
const PER = 25
const sweepsAt = (f: number) => Math.min(MAX_SWEEPS, 1 + Math.round(f / PER))

type Order = 'played' | 'reversed'
const ORDERS: { value: Order; label: string }[] = [
  { value: 'played', label: 'as played' },
  { value: 'reversed', label: 'reversed' },
]

type Rating = { mu: number; sigma: number }

/**
 * Expectation propagation over all games with static skills (one period, no drift), on the engine's TrueSkill Through
 * Time schedule: each sweep is a forward pass over the games, which visits each game, removes its old messages (the
 * cavity) and redoes the two-player update, then a backward pass. The first forward pass is the online pass (Gaussian
 * density filtering). Returns the beliefs at the end of the forward pass of every sweep, so entry k − 1 is after k
 * forward passes.
 */
function forwardPasses(order: [number, number][]): Rating[][] {
  const alg = trueskillThroughTimeAlgorithm(
    order.map(([w, l]) => ({ teams: [w, l], time: 0 })),
    {
      players: NAMES.length,
      prior: { mean: TS_DEFAULTS.mu, sd: TS_DEFAULTS.sigma },
      beta: TS_DEFAULTS.beta,
      gamma: 0,
      tol: 0,
      maxSweeps: MAX_SWEEPS,
    },
  )
  const ends: Rating[][] = []
  let last: readonly SkillEstimate[] | undefined
  let sweep = 0
  // The engine lists skills in order of first appearance; place each by its player.
  const toRatings = (skills: readonly SkillEstimate[]) => {
    const out: Rating[] = NAMES.map(() => ({ mu: NaN, sigma: NaN }))
    for (const k of skills) out[k.player] = { mu: k.mean, sigma: k.sd }
    return out
  }
  for (const { state } of iterate(alg, { maxSteps: 50 * MAX_SWEEPS })) {
    // The forward pass of a sweep ends at its last match update, where the backward pass begins.
    if (state.direction === 'backward' && state.match >= 0 && state.sweep === sweep && last !== undefined) {
      ends.push(toRatings(last))
      sweep += 1
      if (ends.length === MAX_SWEEPS) break
    }
    if (state.direction === 'forward' && state.match >= 0) last = state.skills
  }
  return ends
}

const ranking = (r: Rating[]) =>
  r
    .map((x, i) => ({ x, i }))
    .sort((a, b) => b.x.mu - a.x.mu)
    .map(({ x, i }, k, all) => (k > 0 && Math.abs(all[k - 1].x.mu - x.mu) < 1e-6 ? '= ' : k > 0 ? '> ' : '') + NAMES[i])
    .join(' ')

export function OnlineVsSmoothed() {
  const tk = useTokens()
  const { values: state, set } = useParams({ order: 'played' as Order })

  const passes = useMemo(() => forwardPasses(state.order === 'played' ? PLAYED : [...PLAYED].reverse()), [state.order])
  // The player runs from one sweep (the online pass) to MAX_SWEEPS; a new order restarts it.
  const playback = usePlayback((MAX_SWEEPS - 1) * PER + 1, { fps: 60 })
  const { pause, seek } = playback
  useEffect(() => {
    pause()
    seek(0)
  }, [passes, pause, seek])
  const u = Math.min(passes.length - 1, playback.frame / PER)
  const k = Math.floor(u)
  const sweeps = sweepsAt(playback.frame)
  const res = useMemo(() => {
    const [a, b] = [passes[k], passes[Math.min(passes.length - 1, k + 1)]]
    const ep = a.map((x, i) => ({
      mu: x.mu + (u - k) * (b[i].mu - x.mu),
      sigma: x.sigma + (u - k) * (b[i].sigma - x.sigma),
    }))
    return { online: passes[0], ep }
  }, [passes, u, k])

  const build = useCallback(
    (fig: Figure) => {
      const xs = NAMES.map((_, i) => i + 1)
      const mk = (name: string, r: Rating[], dx: number, colour: string) => ({
        name,
        x: xs.map((x) => x + dx),
        y: r.map((v) => v.mu),
        colour,
      })
      const bars = (r: Rating[], dx: number) => ({
        x: r.flatMap((_, i) => [i + 1 + dx, i + 1 + dx, NaN]),
        y: r.flatMap((v) => [v.mu - v.sigma, v.mu + v.sigma, NaN]),
      })
      const on = bars(res.online, -0.12)
      const ep = bars(res.ep, 0.12)
      return cartesian(
        [
          lines([{ x: [...on.x, ...ep.x], y: [...on.y, ...ep.y], colour: tk.muted, width: 1 }]),
          points([
            mk('online, one pass', res.online, -0.12, tk.tab0),
            mk(`EP, ${sweeps} sweep${sweeps > 1 ? 's' : ''}`, res.ep, 0.12, tk.tab1),
          ]),
        ],
        {
          figure: fig,
          x: { label: 'player (A = 1, …, F = 6)', limits: [0.5, 6.5] },
          y: { label: 'skill μ ± σ', limits: [10, 40] },
        },
      )
    },
    [res, sweeps, tk],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Filtering against smoothing on five games"
      playback={playback}
      caption="Six players start with the same belief. The games are A beats B, C beats D, E beats F, then B beats C and D beats E. One online pass ranks A first and F last and leaves B and D tied, and C and E tied, because each update sees only the past. Play to add EP sweeps: the later games revise the earlier ones: B's win over C shows that A's win was against a good player. Skills are held fixed here, as within one year of TrueSkill Through Time. Blue points are the online pass, orange points the EP fit, and the grey bars span $\mu \pm \sigma$."
      controls={
        <>
          <Choice label="game order" value={state.order} options={ORDERS} onChange={(v) => set({ order: v })} />
          <div className="w-full">
            <Player controller={playback} stamp={(f) => `EP sweep ${sweepsAt(f)} of ${MAX_SWEEPS}`} />
          </div>
        </>
      }
      readouts={[
        { label: 'online order', value: ranking(res.online) },
        { label: 'EP order', value: ranking(res.ep) },
        { label: 'μ of A, online / EP', value: `${formatNumber(res.online[0].mu)} / ${formatNumber(res.ep[0].mu)}` },
      ]}
    >
      <ResponsiveChart aspect={720 / 300} build={build} />
    </FigureFrame>
  )
}
