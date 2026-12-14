import { useCallback, useMemo } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  Player,
  ResponsiveChart,
  usePlayback,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { trueskillThroughTimeAlgorithm, type SkillHistoryState } from 'omai-engine/message-passing'
import { iterate } from 'omai-engine/trace'

const PLAYERS = ['Ann', 'Bo', 'Cy', 'Di']
const MATCHES = [
  { winner: 0, loser: 1 },
  { winner: 1, loser: 2 },
  { winner: 2, loser: 3 },
  { winner: 3, loser: 0 },
  { winner: 0, loser: 2 },
  { winner: 1, loser: 3, draw: true },
]

/**
 * Expectation propagation over the six matches with skills held fixed (one period, no drift): the engine's TrueSkill
 * Through Time schedule, a forward pass over the matches (online TrueSkill) and a backward pass, sweep after sweep.
 * The frames are the prior ratings and then one frame per match update.
 */
function epFrames(): { frames: SkillHistoryState[]; converged: boolean; sweeps: number } {
  const alg = trueskillThroughTimeAlgorithm(
    MATCHES.map((m) => ({ teams: [m.winner, m.loser], scores: m.draw ? [0, 0] : [1, 0], time: 0 })),
    {
      players: PLAYERS.length,
      prior: { mean: 25, sd: 25 / 3 },
      beta: 25 / 6,
      gamma: 0,
      drawProbability: 0.1,
      tol: 1e-8,
    },
  )
  const states = Array.from(iterate(alg, { maxSteps: 5000 }), (s) => s.state)
  const prior = states.find((s) => s.skills.every((k) => Number.isFinite(k.mean)))
  const updates = states.filter((s) => s.match >= 0)
  const last = states[states.length - 1]
  return {
    frames: prior ? [prior, ...updates] : updates,
    converged: last?.converged ?? false,
    sweeps: last?.sweep ?? 0,
  }
}

export function TournamentEpExplorer() {
  const tk = useTokens()
  const run = useMemo(() => epFrames(), [])
  const n = run.frames.length
  const pb = usePlayback(n, { fps: 60 })
  const { seek } = pb
  const step = Math.min(pb.frame, n - 1)
  const t = useMemo(() => run.frames.map((_, k) => k), [run])
  const curves = useMemo(() => PLAYERS.map((_, p) => run.frames.map((s) => s.skills[p]?.mean ?? NaN)), [run])
  // Headroom above the highest mean, so the step handle at the top of the plot sits clear of the opening spike.
  const yRange = useMemo((): [number, number] => {
    const all = curves.flat().filter(Number.isFinite)
    const lo = Math.min(...all)
    const hi = Math.max(...all)
    return [Math.floor(lo - 0.05 * (hi - lo)), Math.ceil(hi + 0.2 * (hi - lo))]
  }, [curves])

  const build = useCallback(
    (fig: Figure) => {
      const slots = [tk.tab0, tk.tab1, tk.tab2, tk.tab3]
      return cartesian(
        [lines(PLAYERS.map((name, p) => ({ name, x: t, y: curves[p], colour: slots[p], markers: true })))],
        {
          figure: fig,
          x: { label: 'match update step', limits: [0, n - 1] },
          y: { label: 'mean skill rating μ', limits: yRange },
        },
      )
    },
    [t, curves, n, tk, yRange],
  )

  const s = run.frames[step]
  const m = s && s.match >= 0 ? MATCHES[s.match] : null
  const done = step === n - 1 && run.converged

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Expectation propagation over historical matches"
      purpose="Treating skills as fixed across games, EP iteratively revisits each match, removing its cavity contribution and recalculating Gaussian beliefs until all ratings reach a consistent fixed point."
      playback={pb}
      controls={
        <>
          <NumberField
            label="Match step"
            value={step}
            onChange={(v) => seek(Math.max(0, Math.min(n - 1, Math.round(v))))}
            min={0}
            max={n - 1}
            step={1}
            integer
            ladder={[0, 6, 12, n - 1]}
          />
          <div className="w-full">
            <Player controller={pb} stamp={(f) => `step ${f} of ${n - 1}`} />
          </div>
        </>
      }
      readouts={[
        {
          label: 'Current update',
          value:
            m && s
              ? `${PLAYERS[m.winner]} ${m.draw ? 'draws with' : 'beats'} ${PLAYERS[m.loser]} (sweep ${s.sweep + 1}, ${s.direction} pass)`
              : 'Prior ratings',
        },
        ...PLAYERS.map((name, p) => ({
          label: name,
          value: `${formatNumber(s?.skills[p]?.mean ?? NaN)} ± ${formatNumber(s?.skills[p]?.sd ?? NaN)}`,
        })),
        { label: 'Convergence', value: done ? `Converged after ${run.sweeps} sweeps` : 'Iterating…' },
      ]}
      caption="Six matches among four players: Ann beats Bo, Bo beats Cy, Cy beats Di, Di beats Ann, Ann beats Cy, Bo draws with Di. Step 0 is the prior. Steps 1 to 6 are the first forward pass, which is single-pass online TrueSkill and depends on the match order. Later steps run backward and forward passes over the matches; each update removes the match's old message (the cavity) and re-estimates the marginals, until the messages converge. Play the trace, or drag the vertical line to a step."
    >
      <ResponsiveChart
        aspect={720 / 280}
        build={build}
        overlay={
          <DraggableLine
            colour={tk.tab4}
            axis="x"
            value={step}
            min={0}
            max={n - 1}
            step={1}
            label="step"
            onChange={(v) => seek(Math.max(0, Math.min(n - 1, Math.round(v))))}
          />
        }
      />
    </FigureFrame>
  )
}
