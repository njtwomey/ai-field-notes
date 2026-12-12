/**
 * Tracking a change in skill: one focal player whose true skill steps (or drifts, or wanders) plays opponents of known
 * skill; Elo, Glicko, Glicko-2 and TrueSkill follow it online and TrueSkill Through Time smooths over all the games.
 * The stream, the raters (omai-engine pgm updates and message-passing `trueskillThroughTime`) and the scores are
 * composed in ./rating-streams.
 */
import { useCallback, useMemo, type ReactNode } from 'react'
import { band, cartesian, lines, type Band, type Curve } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  Choice,
  DraggablePoints,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  Toggle,
  useParams,
  useTokens,
  useHeldRange,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { slot } from '@lab/kit/plot/data'
import {
  THURSTONE_BETA,
  focalPlayerStream,
  rateStream,
  trackingMetrics,
  trueSkillThroughTime,
  type RaterSpec,
  type RatingTrace,
  type SkillPath,
  type TrackingMetrics,
} from './rating-streams'

const fmt = (v: number, digits = 3) => (Number.isFinite(v) ? formatNumber(Number(v.toPrecision(digits))) : '—')

type PathKind = 'step' | 'drift' | 'random-walk' | 'constant'
const PATHS: { value: PathKind; label: string }[] = [
  { value: 'step', label: 'step' },
  { value: 'drift', label: 'linear drift' },
  { value: 'random-walk', label: 'random walk' },
  { value: 'constant', label: 'constant' },
]
type Opponents = 'close' | 'field'
const OPPONENTS: { value: Opponents; label: string }[] = [
  { value: 'close', label: 'matched to true skill' },
  { value: 'field', label: 'a fixed field' },
]

const NAMES = ['Elo', 'Glicko', 'Glicko-2', 'TrueSkill', 'TrueSkill Through Time'] as const

type Run = { name: string; mean: Float64Array; sd: Float64Array | null; metrics: TrackingMetrics }

function Row({ label, children }: { label: string; children: ReactNode }) {
  return (
    <div className="flex flex-wrap items-end gap-3">
      <span className="text-xs font-medium text-muted-foreground">{label}</span>
      {children}
    </div>
  )
}

export function SkillTrackingSpecimen() {
  const t = useTokens()
  const { values: v, set } = useParams({
    path: 'step' as PathKind,
    games: 300,
    at: 150,
    size: 200,
    rate: 2,
    walk: 10,
    pause: 0,
    opponents: 'close' as Opponents,
    seed: 2,
    k: 32,
    c: 15,
    tau2: 0.5,
    tauTs: 20,
    beta: Math.round(THURSTONE_BETA),
    smoother: true as boolean,
  })
  const { path, games, at, size, rate, walk, pause, opponents, seed, k, c, tau2, tauTs, beta, smoother } = v
  const start = 1500
  const change = Math.min(at, games - 1)
  const changes = path === 'step' || path === 'drift'
  const { truth, runs } = useMemo(() => {
    const skillPath: SkillPath =
      path === 'step'
        ? { kind: 'step', at: change, size }
        : path === 'drift'
          ? { kind: 'drift', from: change, perRound: rate }
          : path === 'random-walk'
            ? { kind: 'random-walk', sd: walk }
            : { kind: 'constant' }
    const f = focalPlayerStream(seed, {
      games,
      start,
      path: skillPath,
      opponents,
      pause: pause > 0 && (path === 'step' || path === 'drift') ? { at: change, rounds: pause } : undefined,
    })
    // Every system starts at the true starting skill with its usual starting uncertainty.
    const specs: RaterSpec[] = [
      { kind: 'elo', k, initial: start },
      { kind: 'glicko', c, initial: start },
      { kind: 'glicko2', tau: tau2, initial: start },
      { kind: 'trueskill', tau: tauTs, beta, initial: start, drawProbability: 0 },
    ]
    const traces: RatingTrace[] = specs.map((s) => rateStream(f, s, { fixed: f.fixed }))
    if (smoother)
      traces.push(trueSkillThroughTime(f, { tau: tauTs, beta, initial: start, drawProbability: 0, fixed: f.fixed }))
    const P = f.players
    const burnIn = Math.min(30, Math.floor(games / 5))
    const out: Run[] = traces.map((tr, i) => {
      // The estimate after game g, against the skill during game g.
      const row = (g: number) => ((f.gameRound[g] ?? 0) + 1) * P
      const mean = Float64Array.from({ length: games }, (_, g) => tr.mean[row(g)] ?? Number.NaN)
      const sdRaw = Float64Array.from({ length: games }, (_, g) => tr.sd[row(g)] ?? Number.NaN)
      const sd = Number.isNaN(sdRaw[0]) ? null : sdRaw
      return {
        name: NAMES[i] ?? '',
        mean,
        sd,
        metrics: trackingMetrics(mean, f.truth, sd, { change: path === 'step' ? change : undefined, burnIn }),
      }
    })
    return { truth: f.truth, runs: out }
  }, [games, path, change, size, rate, walk, pause, opponents, seed, k, c, tau2, tauTs, beta, smoother])
  const xs = useMemo(() => Array.from({ length: truth.length }, (_, g) => g + 1), [truth])
  const lo = Math.min(start, start + (path === 'step' ? size : 0)) - 400
  const hi = Math.max(start, start + (path === 'step' ? size : 0)) + 400
  const ratingRange = useHeldRange([lo, hi], `${path}/${games}/${seed}`)
  const errors = useMemo(() => runs.map((r) => Array.from(r.mean, (m, g) => m - (truth[g] ?? 0))), [runs, truth])
  const buildEstimates = useCallback(
    (fig: Figure) => {
      const bands: Band[] = runs.flatMap((r, i) =>
        r.sd
          ? [
              {
                name: `${r.name} ± 2 sd`,
                x: xs,
                lower: Array.from(r.mean, (m, g) => m - 2 * (r.sd?.[g] ?? 0)),
                upper: Array.from(r.mean, (m, g) => m + 2 * (r.sd?.[g] ?? 0)),
                colour: slot(t, i),
                opacity: 0.07,
              },
            ]
          : [],
      )
      const curves: Curve[] = [
        ...runs.map((r, i): Curve => ({ name: r.name, x: xs, y: Array.from(r.mean), colour: slot(t, i) })),
        { name: 'true skill', x: xs, y: Array.from(truth), colour: t.fg, width: 2 },
      ]
      return cartesian([...(bands.length ? [band(bands)] : []), lines(curves)], {
        figure: fig,
        title: 'estimates over the true skill',
        x: { label: 'game', limits: [0, games] },
        y: { label: 'rating (Elo scale)', limits: ratingRange },
      })
    },
    [runs, xs, truth, t, games, ratingRange],
  )
  const buildErrors = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'no error', x: [0, games], y: [0, 0], colour: t.fg, dash: 'dashed', width: 1 },
            ...errors.map((e, i): Curve => ({ name: runs[i]?.name ?? '', x: xs, y: e, colour: slot(t, i), width: 1 })),
          ]),
        ],
        {
          figure: fig,
          title: 'errors',
          x: { label: 'game', limits: [0, games] },
          y: { label: 'estimate − true skill', limits: [-400, 400] },
        },
      ),
    [errors, runs, xs, t, games],
  )
  const groups = runs.map((r) => ({
    title: r.name,
    items: [
      ...(path === 'step'
        ? [
            { label: 'lag (games to 90 %)', value: fmt(r.metrics.lag) },
            { label: 'overshoot', value: fmt(r.metrics.overshoot) },
            { label: 'noise once settled', value: fmt(r.metrics.noise) },
          ]
        : []),
      { label: path === 'step' ? 'RMSE before' : 'RMSE', value: fmt(r.metrics.rmseBefore) },
      ...(path === 'step' ? [{ label: 'RMSE after', value: fmt(r.metrics.rmseAfter) }] : []),
      { label: '±2 sd coverage', value: r.sd ? `${fmt(100 * r.metrics.coverage)} %` : 'no sd' },
    ],
  }))
  const stepHandle =
    path === 'step' ? (
      <DraggablePoints
        points={[[change + 1, start + size]]}
        labels={[`step at game ${change + 1}, ${size > 0 ? '+' : ''}${size}`]}
        colour={t.fg}
        onChange={(p) => {
          const q = p[0]
          if (!q) return
          set({
            at: Math.max(1, Math.min(games - 1, Math.round(q[0] - 1))),
            size: Math.max(-500, Math.min(500, Math.round((q[1] - start) / 10) * 10)),
          })
        }}
      />
    ) : undefined
  return (
    <FigureFrame
      readouts={[...groups.flatMap((g) => g.items.map((r) => ({ ...r, group: g.title })))]}
      width="fill"
      height="auto"
      title="Tracking a change in skill"
      purpose="A player's skill jumps; each rating system follows at a speed set by how much it trusts new games: Elo by its fixed K, Glicko, Glicko-2 and TrueSkill by an uncertainty that the drift parameter keeps from shrinking to zero; the smoother, using later games too, places the jump where it happened."
      controls={
        <div className="flex w-full flex-col gap-3">
          <Row label="1 · true skill">
            <Choice label="change" value={path} onChange={(p) => set({ path: p })} options={PATHS} />
            <NumberField
              label="games"
              value={games}
              onChange={(x) => set({ games: x })}
              min={20}
              max={5000}
              integer
              ladder={[100, 300, 1000]}
            />
            {changes && (
              <NumberField
                label="change at game"
                value={at}
                onChange={(x) => set({ at: x })}
                min={1}
                max={5000}
                integer
                slider={false}
              />
            )}
            {path === 'step' && (
              <NumberField
                label="step size (points)"
                value={size}
                onChange={(x) => set({ size: x })}
                min={-500}
                max={500}
                step={10}
                slider
              />
            )}
            {path === 'drift' && (
              <NumberField
                label="drift per game"
                value={rate}
                onChange={(x) => set({ rate: x })}
                ladder={[0.5, 1, 2, 5]}
              />
            )}
            {path === 'random-walk' && (
              <NumberField
                label="walk sd per game"
                value={walk}
                onChange={(x) => set({ walk: x })}
                min={0.01}
                ladder={[2, 5, 10, 20]}
              />
            )}
            {changes && (
              <NumberField
                label="break before the change (days)"
                value={pause}
                onChange={(x) => set({ pause: x })}
                min={0}
                integer
                ladder={[0, 30, 100, 365]}
              />
            )}
            <Choice label="opponents" value={opponents} onChange={(o) => set({ opponents: o })} options={OPPONENTS} />
            <NumberField label="seed" value={seed} onChange={(x) => set({ seed: x })} min={0} max={9999} integer />
          </Row>
          <Row label="2 · algorithms">
            <NumberField
              label="Elo K"
              value={k}
              onChange={(x) => set({ k: x })}
              min={0.1}
              max={400}
              ladder={[8, 16, 32, 64]}
            />
            <NumberField
              label="Glicko c per day"
              value={c}
              onChange={(x) => set({ c: x })}
              min={0}
              ladder={[0, 5, 15, 30]}
            />
            <NumberField
              label="Glicko-2 τ"
              value={tau2}
              onChange={(x) => set({ tau2: x })}
              min={0.01}
              max={2}
              ladder={[0.3, 0.5, 1.2]}
            />
            <NumberField
              label="TrueSkill τ per day"
              value={tauTs}
              onChange={(x) => set({ tauTs: x })}
              min={0.01}
              ladder={[5, 10, 20, 40]}
            />
            <NumberField
              label="TrueSkill β"
              value={beta}
              onChange={(x) => set({ beta: x })}
              min={1}
              ladder={[100, 196, 300]}
            />
            <Toggle label="TrueSkill Through Time" value={smoother} onChange={(s) => set({ smoother: s })} />
          </Row>
          {path === 'step' && (
            <span className="text-xs text-muted-foreground">
              Drag the step on the left chart: across to move when it happens, up or down to change its size.
            </span>
          )}
        </div>
      }
      caption="focalPlayerStream (composed in ./rating-streams on omai-engine draws): one player starting at 1500 whose true skill steps, drifts linearly or follows a random walk, each game against a new opponent of known skill (the player's true skill plus N(0, 150²), or a fixed field around 1500); outcomes from the Bradley–Terry model. One game a day, with an optional break of some days just before the change (the skill changes during the break). rateStream runs Elo (pgm eloUpdate), Glicko-1 (glickoUpdate; RD grows by c per day, starting 350), Glicko-2 (glicko2Update; volatility 0.06, τ, one rating period a day) and TrueSkill (trueskillUpdate; σ₀ 350, β, dynamics τ per day, on Elo's scale) on the same games; TrueSkill Through Time (omai message-passing trueskillThroughTime) smooths them with the same τ and β. Scores from trackingMetrics after a 30-game burn-in: the lag is the games after the change until the estimate covers 90 % of the step, the noise is the RMSE once there, coverage is the share of games whose true skill lies inside the ±2 sd band (a calibrated band covers about 95 %). Left: estimates (bands ±2 sd) over the true skill (ink); right: the errors. Bias against variance: a large K (or c, or τ) reacts in a few games but stays noisy; a small one is smooth but lags. Set a break: Glicko, Glicko-2 and TrueSkill then react faster than in steady play, because their uncertainty grows by c√t (or τ√t) over t idle days, while Elo's K is the same after a year away as after a day. The online systems only see the step after it (they lag); the smoother sees it from both sides and centres it."
    >
      <div className="flex w-full flex-col gap-3">
        <div className="grid w-full grid-cols-1 gap-3 md:grid-cols-2">
          <ResponsiveChart className="min-w-0" aspect={360 / 280} build={buildEstimates} overlay={stepHandle} />
          <ResponsiveChart className="min-w-0" aspect={360 / 280} build={buildErrors} />
        </div>
      </div>
    </FigureFrame>
  )
}
