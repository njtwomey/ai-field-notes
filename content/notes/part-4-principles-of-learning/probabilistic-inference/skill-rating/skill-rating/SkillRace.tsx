import { useCallback, useEffect, useMemo, useState } from 'react'
import { cartesian, lines, MARKERS, points, type Curve } from 'omai-render/charts'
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
import { trueskillUpdate } from 'omai-engine/pgm'
import { TS_DEFAULTS, eloExpectedGaussian, simulateGames, type Rating } from '../_shared/skill'

const NAMES = ['A', 'B', 'C', 'D']
const N_GAMES = 200
/** Performance noise that generates the games. The β slider sets what TrueSkill and Elo assume. */
const TRUE_BETA = TS_DEFAULTS.beta
const MARKER_X = N_GAMES + 8
const X_RANGE: [number, number] = [0, N_GAMES + 14]
const Y_RANGE: [number, number] = [5, 45]
const SKILL_MIN = 8
const SKILL_MAX = 42

/** First game after which the estimated order matches the true order for every later game, or null. */
function settledAt(estimates: number[][], truth: number[]): number | null {
  const order = (xs: number[]) => xs.map((_, i) => i).sort((a, b) => xs[b] - xs[a])
  const want = order(truth).join()
  let settled: number | null = null
  for (let g = 0; g < estimates[0].length; g++) {
    const ok = order(estimates.map((e) => e[g])).join() === want
    if (ok && settled === null) settled = g
    if (!ok) settled = null
  }
  return settled
}

/** Pairs of players whose estimates are in the wrong order. */
function misordered(est: number[], truth: number[]): number {
  let n = 0
  for (let i = 0; i < est.length; i++)
    for (let j = i + 1; j < est.length; j++) if ((est[i] - est[j]) * (truth[i] - truth[j]) < 0) n++
  return n
}

export function SkillRace() {
  const tk = useTokens()
  const [skills, setSkills] = useState([33, 28, 24, 19])
  const { values: state, set } = useParams({
    K: 1.5,
    beta: TS_DEFAULTS.beta,
    tau: TS_DEFAULTS.tau,
    seed: 3,
  })

  const run = useMemo(() => {
    const games = simulateGames(skills, N_GAMES, TRUE_BETA, state.seed)
    const m = skills.length
    const elo = Array.from({ length: m }, () => [TS_DEFAULTS.mu])
    const mu = Array.from({ length: m }, () => [TS_DEFAULTS.mu])
    const sd = Array.from({ length: m }, () => [TS_DEFAULTS.sigma])
    const r = Array(m).fill(TS_DEFAULTS.mu)
    const ts: Rating[] = Array.from({ length: m }, () => ({ mu: TS_DEFAULTS.mu, sigma: TS_DEFAULTS.sigma }))
    const env = { beta: state.beta, tau: state.tau, drawProbability: 0 }
    for (const { i, j, y } of games) {
      const step = state.K * (y - eloExpectedGaussian(r[i], r[j], state.beta))
      r[i] += step
      r[j] -= step
      const [win, lose] = y ? [i, j] : [j, i]
      const [[pw], [pl]] = trueskillUpdate([ts[win]], [ts[lose]], false, env)
      ts[win] = pw
      ts[lose] = pl
      for (let p = 0; p < m; p++) {
        elo[p].push(r[p])
        mu[p].push(ts[p].mu)
        sd[p].push(ts[p].sigma)
      }
    }
    return { elo, mu, sd, eloSettled: settledAt(elo, skills), tsSettled: settledAt(mu, skills) }
  }, [skills, state.K, state.beta, state.tau, state.seed])

  // One frame per game. A new stream or new settings restart at game 0; dragging a true skill keeps the frame.
  const playback = usePlayback(N_GAMES + 1, { fps: 60 })
  const { pause, seek } = playback
  useEffect(() => {
    pause()
    seek(0)
  }, [state.seed, state.K, state.beta, state.tau, pause, seek])
  const g = playback.frame
  const xs = useMemo(() => Array.from({ length: g + 1 }, (_, k) => k), [g])
  const slots = useMemo(() => [tk.tab0, tk.tab1, tk.tab2, tk.tab3], [tk])

  const buildElo = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            ...NAMES.map((name, p): Curve => ({ name, x: xs, y: run.elo[p].slice(0, g + 1), colour: slots[p] })),
            // True skills as dashed levels across the whole chart; each is also a drag handle.
            ...NAMES.map((name, p): Curve => ({
              name,
              x: [0, N_GAMES],
              y: [skills[p], skills[p]],
              colour: slots[p],
              dash: 'dashed',
            })),
          ]),
        ],
        { figure: fig, x: { label: 'game', limits: X_RANGE }, y: { label: 'rating', limits: Y_RANGE } },
      ),
    [run, xs, g, skills, slots],
  )

  const buildTs = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines(
            NAMES.flatMap((name, p): Curve[] => {
              const m = run.mu[p].slice(0, g + 1)
              const s = run.sd[p].slice(0, g + 1)
              return [
                { name, x: xs, y: m, colour: slots[p] },
                { name, x: xs, y: m.map((v, k) => v + s[k]), colour: slots[p], dash: 'dashed' },
                { name, x: xs, y: m.map((v, k) => v - s[k]), colour: slots[p], dash: 'dashed' },
              ]
            }),
          ),
          // Each true skill takes its player's colour and a distinct marker shape.
          points(
            NAMES.map((name, p) => ({
              name: `true skill ${name}`,
              x: [MARKER_X],
              y: [skills[p]],
              colour: slots[p],
              symbol: MARKERS[p],
              size: 9,
            })),
          ),
        ],
        { figure: fig, x: { label: 'game', limits: X_RANGE }, y: { label: 'skill', limits: Y_RANGE } },
      ),
    [run, xs, g, skills, slots],
  )

  const setSkill = (p: number, y: number) => {
    pause()
    setSkills((prev) => prev.map((v, q) => (q === p ? Math.round(Math.min(SKILL_MAX, Math.max(SKILL_MIN, y))) : v)))
  }

  const eloNow = run.elo.map((e) => e[g])
  const muNow = run.mu.map((e) => e[g])
  const games = (s: number | null) => (s === null ? `not within ${N_GAMES}` : String(s))
  // One unit of skill in logistic Elo points: Φ(x/(√2β)) ≈ σ(1.702 x/(√2β)) and Elo's logistic scale is 400/ln 10.
  const eloPoints = (state.K * (400 / Math.LN10) * 1.702) / (Math.SQRT2 * state.beta)

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Elo against TrueSkill on the same match stream"
      playback={playback}
      caption="Four players with fixed true skills (the dashed levels in the top chart, which you can drag up and down, and the markers on the right of the bottom chart) play random pairings. Each game is decided by the Thurstone model with performance noise $25/6$. Elo (top) keeps one number per player and moves it by $K$ times the surprise. TrueSkill (bottom) keeps a mean and a standard deviation; the dashed lines are $\mu \pm \sigma$. Early on, TrueSkill's large $\sigma$ makes big steps, and the steps shrink as $\sigma$ narrows. A large $K$ makes Elo fast but noisy; a small $K$ makes it smooth but slow. The dynamics $\tau$ stops $\sigma$ from shrinking to zero. Play to watch the games arrive one at a time."
      controls={
        <>
          <NumberField
            label="Elo K (skill units per game)"
            value={state.K}
            onChange={(v) => set({ K: v })}
            min={0.1}
            max={6}
            step={0.1}
          />
          <NumberField
            label="assumed performance noise β"
            value={state.beta}
            onChange={(v) => set({ beta: v })}
            min={1}
            max={12}
            step={0.1}
          />
          <NumberField
            label="TrueSkill dynamics τ"
            value={state.tau}
            onChange={(v) => set({ tau: v })}
            min={0}
            max={2}
            step={0.01}
          />
          <NumberField
            label="seed"
            value={state.seed}
            onChange={(v) => set({ seed: v })}
            min={1}
            max={30}
            step={1}
            integer
          />
          <div className="w-full">
            <Player controller={playback} stamp={(f) => `game ${f} of ${N_GAMES}`} />
          </div>
        </>
      }
      readouts={[
        { label: 'Elo: order right from game', value: games(run.eloSettled) },
        { label: 'TrueSkill: order right from game', value: games(run.tsSettled) },
        {
          label: 'misordered pairs now, Elo / TrueSkill',
          value: `${misordered(eloNow, skills)} / ${misordered(muNow, skills)}`,
        },
        { label: 'K in logistic Elo points', value: formatNumber(eloPoints) },
      ]}
    >
      <div className="space-y-2">
        <p className="text-xs text-muted-foreground">Elo rating</p>
        <ResponsiveChart
          aspect={720 / 240}
          build={buildElo}
          overlay={
            <>
              {NAMES.map((name, p) => (
                <DraggableLine
                  key={name}
                  axis="y"
                  value={skills[p]}
                  // The handle and its label sit past the last game, clear of the rating curves.
                  span={[0, N_GAMES + 12]}
                  min={SKILL_MIN}
                  max={SKILL_MAX}
                  step={1}
                  label={name}
                  colour={slots[p]}
                  onChange={(y) => setSkill(p, y)}
                />
              ))}
            </>
          }
        />
        <p className="text-xs text-muted-foreground">TrueSkill mean μ with μ ± σ</p>
        <ResponsiveChart aspect={720 / 280} build={buildTs} />
      </div>
    </FigureFrame>
  )
}
