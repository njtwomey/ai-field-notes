import { useCallback, useMemo, useState } from 'react'
import { band, cartesian, lines, points, type Band, type Curve } from 'omai-render/charts'
import { extentOf, niceRange, padRange, type Figure, type Range } from 'omai-render/figure'
import {
  ControlPanel,
  DraggablePoints,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  useTokens,
  useHeldRange,
  Select,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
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
} from '../_shared/ratingStreams'

const fmt = (v: number, digits = 3) => (Number.isFinite(v) ? formatNumber(Number(v.toPrecision(digits))) : '—')

type PathKind = 'step' | 'drift' | 'random-walk' | 'constant'
const PATH_OPTIONS: { value: PathKind; label: string }[] = [
  { value: 'step', label: 'abrupt step jump' },
  { value: 'drift', label: 'continuous linear drift' },
  { value: 'random-walk', label: 'Brownian random walk' },
  { value: 'constant', label: 'constant latent skill' },
]

type Opponents = 'close' | 'field'
const OPPONENT_OPTIONS: { value: Opponents; label: string }[] = [
  { value: 'close', label: 'matched opponents (close in skill)' },
  { value: 'field', label: 'fixed pool of opponents (~1500)' },
]

type Smoother = 'yes' | 'no'
const SMOOTHER_OPTIONS: { value: Smoother; label: string }[] = [
  { value: 'yes', label: 'Include TrueSkill Through Time' },
  { value: 'no', label: 'Online raters only' },
]

const NAMES = ['Elo', 'Glicko', 'Glicko-2', 'TrueSkill', 'TrueSkill Through Time'] as const

type Run = {
  name: string
  mean: Float64Array
  sd: Float64Array | null
  metrics: TrackingMetrics
}

export function SkillTrackingExplorer() {
  const tk = useTokens()
  const [path, setPath] = useState<PathKind>('step')
  const [games, setGames] = useState(300)
  const [changeAt, setChangeAt] = useState(150)
  const [stepSize, setStepSize] = useState(200)
  const [driftRate, setDriftRate] = useState(2)
  const [walkSd, setWalkSd] = useState(10)
  const [pauseDays, setPauseDays] = useState(0)
  const [opponents, setOpponents] = useState<Opponents>('close')
  const [kElo, setKElo] = useState(32)
  const [cDrift, setCDrift] = useState(15)
  const [tau2, setTau2] = useState(0.5)
  const [tauTs, setTauTs] = useState(20)
  const [smoother, setSmoother] = useState(true)

  const start = 1500
  const change = Math.min(changeAt, games - 1)

  const skillPathSpec: SkillPath = useMemo(() => {
    if (path === 'step') return { kind: 'step', at: change, size: stepSize }
    if (path === 'drift') return { kind: 'drift', from: change, perRound: driftRate }
    if (path === 'random-walk') return { kind: 'random-walk', sd: walkSd }
    return { kind: 'constant' }
  }, [path, change, stepSize, driftRate, walkSd])

  const sim = useMemo(() => {
    const seed = 2
    const f = focalPlayerStream(seed, {
      games,
      start,
      path: skillPathSpec,
      opponents,
      pause: pauseDays > 0 && (path === 'step' || path === 'drift') ? { at: change, rounds: pauseDays } : undefined,
    })

    const beta = Math.round(THURSTONE_BETA)
    const specs: RaterSpec[] = [
      { kind: 'elo', k: kElo, initial: start },
      { kind: 'glicko', c: cDrift, initial: start },
      { kind: 'glicko2', tau: tau2, initial: start },
      { kind: 'trueskill', tau: tauTs, beta, initial: start, drawProbability: 0 },
    ]

    const traces: RatingTrace[] = specs.map((s) => rateStream(f, s, { fixed: f.fixed }))
    if (smoother) {
      traces.push(trueSkillThroughTime(f, { tau: tauTs, beta, initial: start, drawProbability: 0, fixed: f.fixed }))
    }

    const P = f.players
    const burnIn = Math.min(30, Math.floor(games / 5))
    const runs: Run[] = traces.map((t, i) => {
      const row = (g: number) => (f.gameRound[g] + 1) * P
      const mean = Float64Array.from({ length: games }, (_, g) => t.mean[row(g)])
      const sdRaw = Float64Array.from({ length: games }, (_, g) => t.sd[row(g)])
      const sd = Number.isNaN(sdRaw[0]) ? null : sdRaw
      return {
        name: NAMES[i],
        mean,
        sd,
        metrics: trackingMetrics(mean, f.truth, sd, { change: path === 'step' ? change : undefined, burnIn }),
      }
    })

    return { truth: f.truth, runs }
  }, [games, path, change, skillPathSpec, opponents, pauseDays, kElo, cDrift, tau2, tauTs, smoother])

  const { truth, runs } = sim
  const xs = useMemo(() => Array.from({ length: truth.length }, (_, g) => g + 1), [truth])
  const slots = useMemo(() => [tk.tab0, tk.tab1, tk.tab2, tk.tab3, tk.tab4], [tk])

  const lo = Math.min(start, start + (path === 'step' ? stepSize : 0)) - 400
  const hi = Math.max(start, start + (path === 'step' ? stepSize : 0)) + 400
  const fit: Range = niceRange(
    padRange(extentOf([lo, hi, ...truth, ...runs.flatMap((r) => Array.from(r.mean))]) ?? [lo, hi], 0.02),
  )
  const ratingRange = useHeldRange(fit, `${path}/${games}/${stepSize}`)

  const errors = useMemo(() => runs.map((r) => Array.from(r.mean, (v, g) => v - truth[g])), [runs, truth])

  const buildRatings = useCallback(
    (fig: Figure) => {
      const bands: Band[] = runs.flatMap((r, i) =>
        r.sd
          ? [
              {
                x: xs,
                lower: Array.from(r.mean, (v, g) => v - 2 * r.sd![g]),
                upper: Array.from(r.mean, (v, g) => v + 2 * r.sd![g]),
                colour: slots[i],
                opacity: 0.08,
              },
            ]
          : [],
      )
      const curves: Curve[] = [
        ...runs.map((r, i): Curve => ({ name: r.name, x: xs, y: r.mean, colour: slots[i] })),
        { name: 'true latent skill', x: xs, y: truth, colour: tk.fg, width: 2 },
      ]
      return cartesian(
        [
          ...(bands.length ? [band(bands)] : []),
          lines(curves),
          ...(path === 'step'
            ? [
                points([
                  {
                    x: [change + 1],
                    y: [start + stepSize],
                    labels: [`jump at #${change + 1}, ${stepSize > 0 ? '+' : ''}${stepSize}`],
                    symbol: 'none',
                    labelOffset: [8, -12] as const,
                    labelColour: tk.fg,
                  },
                ]),
              ]
            : []),
        ],
        {
          figure: fig,
          title: 'skill estimates over true trajectory',
          x: { label: 'games played', limits: [0, games] },
          y: { label: 'rating (Elo scale)', limits: ratingRange },
        },
      )
    },
    [runs, xs, slots, truth, tk, path, change, stepSize, games, ratingRange],
  )

  const buildErrors = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'zero error', x: [0, games], y: [0, 0], colour: tk.muted, dash: 'dashed', width: 1 },
            ...errors.map((e, i): Curve => ({ name: runs[i].name, x: xs, y: e, colour: slots[i], width: 1 })),
          ]),
        ],
        {
          figure: fig,
          title: 'estimation error (estimate − true skill)',
          x: { label: 'games played', limits: [0, games] },
          y: { label: 'estimate − true skill (error)', limits: [-400, 400] },
        },
      ),
    [errors, runs, xs, slots, games, tk],
  )

  return (
    <FigureFrame
      readouts={[
        ...runs
          .map((r) => ({
            title: r.name,
            items: [
              ...(path === 'step'
                ? [
                    { label: 'lag (games to 90%)', value: fmt(r.metrics.lag) },
                    { label: 'overshoot', value: fmt(r.metrics.overshoot) },
                    { label: 'noise once settled', value: fmt(r.metrics.noise) },
                  ]
                : []),
              { label: path === 'step' ? 'RMSE before' : 'RMSE', value: fmt(r.metrics.rmseBefore) },
              ...(path === 'step' ? [{ label: 'RMSE after', value: fmt(r.metrics.rmseAfter) }] : []),
              {
                label: '±2 SD coverage',
                value: r.sd ? `${fmt(100 * r.metrics.coverage)}%` : 'point estimate',
              },
            ],
          }))
          .flatMap((g) => g.items.map((r) => ({ ...r, group: g.title }))),
      ]}
      width="fill"
      height="auto"
      title="Tracking non-stationary skill: Elo, Glicko, TrueSkill, and smoothing"
      purpose="Compares how online rating algorithms adapt when a competitor's true skill changes over time, contrasting causal online filters (which inevitably lag behind abrupt shifts) with acausal smoothers (which incorporate subsequent match evidence)."
      controls={
        <div className="flex w-full flex-col gap-3">
          <ControlPanel title="Skill trajectory dynamics" columns={3} collapsible={false}>
            <Select label="Skill evolution" value={path} onChange={setPath} options={PATH_OPTIONS} />
            <Select label="Matchmaking" value={opponents} onChange={setOpponents} options={OPPONENT_OPTIONS} />
            <NumberField label="Total games" value={games} onChange={setGames} min={100} max={500} step={50} integer />
          </ControlPanel>
          <ControlPanel title="Change parameters" columns={3} collapsible={false}>
            {(path === 'step' || path === 'drift') && (
              <NumberField
                label="Change point (game)"
                value={changeAt}
                onChange={setChangeAt}
                min={20}
                max={games - 20}
                step={10}
                integer
              />
            )}
            {path === 'step' && (
              <NumberField
                label="Step size (points)"
                value={stepSize}
                onChange={setStepSize}
                min={-400}
                max={400}
                step={20}
                integer
              />
            )}
            {path === 'drift' && (
              <NumberField
                label="Drift rate (points/game)"
                value={driftRate}
                onChange={setDriftRate}
                min={0.5}
                max={5}
                step={0.5}
              />
            )}
            {path === 'random-walk' && (
              <NumberField
                label="Walk innovation SD"
                value={walkSd}
                onChange={setWalkSd}
                min={2}
                max={25}
                step={1}
                integer
              />
            )}
            {(path === 'step' || path === 'drift') && (
              <NumberField
                label="Inactivity break before jump (days)"
                value={pauseDays}
                onChange={setPauseDays}
                min={0}
                max={180}
                step={15}
                integer
              />
            )}
          </ControlPanel>
          <ControlPanel title="Algorithm tuning" columns={3} collapsible={false}>
            <Select
              label="Retrospective smoother"
              value={smoother ? 'yes' : 'no'}
              onChange={(v) => setSmoother(v === 'yes')}
              options={SMOOTHER_OPTIONS}
            />
            <NumberField label="Elo K-factor" value={kElo} onChange={setKElo} min={8} max={64} step={4} integer />
            <NumberField
              label="Glicko drift c/day"
              value={cDrift}
              onChange={setCDrift}
              min={0}
              max={30}
              step={2}
              integer
            />
            <NumberField label="Glicko-2 volatility τ" value={tau2} onChange={setTau2} min={0.2} max={1.2} step={0.1} />
            <NumberField
              label="TrueSkill dynamics τ/day"
              value={tauTs}
              onChange={setTauTs}
              min={5}
              max={40}
              step={5}
              integer
            />
          </ControlPanel>
        </div>
      }
      caption="Tracking non-stationary skill under noisy Bradley–Terry outcomes. Top: the true latent skill path (thick ink curve) with the Elo, Glicko, Glicko-2, TrueSkill and TrueSkill Through Time estimates; shaded bands are $\pm 2$ standard deviations for the raters that track uncertainty. On the abrupt-step path, drag the dark green handle to move the jump in time and height. Bottom: tracking error (estimate minus true skill). When skill jumps, online filters lag because they accumulate evidence game by game; a large rate ($K$, $c$ or $\tau$) catches up faster but raises the steady-state variance. If an inactivity break precedes the jump, Glicko and TrueSkill widen their uncertainty during the break and make a large first update when play resumes, whereas Elo keeps a constant $K$. TrueSkill Through Time smooths over all the games with expectation propagation, so it places the jump without lag."
    >
      <div className="grid gap-4">
        <ResponsiveChart
          className="min-w-0"
          aspect={720 / 300}
          narrowAspect={360 / 300}
          build={buildRatings}
          overlay={
            path === 'step' ? (
              <DraggablePoints
                points={[[change + 1, start + stepSize]]}
                labels={[`jump at #${change + 1}`]}
                colour={tk.tab5}
                onChange={(p) => {
                  const q = p[0]
                  if (!q) return
                  setChangeAt(Math.max(20, Math.min(games - 20, Math.round(q[0] - 1))))
                  setStepSize(Math.max(-400, Math.min(400, Math.round((q[1] - start) / 20) * 20)))
                }}
              />
            ) : undefined
          }
        />
        <ResponsiveChart className="min-w-0" aspect={720 / 300} narrowAspect={360 / 300} build={buildErrors} />
      </div>
      <div className="mt-3"></div>
    </FigureFrame>
  )
}
