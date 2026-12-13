/**
 * Rating systems on a simulated league: Elo, Glicko and Glicko-2 ratings chasing known skills game by game; the four
 * systems (with Bradley–Terry refitted on the games so far) compared on predictive log loss and rank agreement; and
 * item response theory's curves and information. The league comes from omai-engine's `eloGames` dataset and its
 * ratings from the pgm updates (composed in ./league); the test from the `irtResponses` dataset, fitted by pgm
 * `fitIrt`.
 */
import { useCallback, useMemo, type ReactNode } from 'react'
import { band, cartesian, lines, points, type Band, type Curve } from 'omai-render/charts'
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
  type ReadoutItem,
  useHeldRange,
  Choice,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { generate } from 'omai-engine/data'
import { irtResponses } from 'omai-engine/datasets'
import { fitIrt, irtProbability, irtTestInformation, type IrtItem } from 'omai-engine/pgm'
import { keyFromPath } from 'omai-engine/random'
import { toArray } from 'omai-engine/tensor'
import { slot } from '@lab/kit/plot/data'
import {
  ELO,
  agreement,
  league,
  prequentialBradleyTerry,
  rate,
  runningLogLoss,
  type RatingRun,
  type System,
} from './league'

const fmt = (v: number, digits = 3) => (Number.isFinite(v) ? formatNumber(Number(v.toPrecision(digits))) : '—')

const SYSTEMS: { value: System; label: string }[] = [
  { value: 'elo', label: 'Elo' },
  { value: 'glicko', label: 'Glicko' },
  { value: 'glicko2', label: 'Glicko-2' },
]

/** Column p of a row-major [rows × players] array. */
const column = (a: Float64Array, players: number, p: number) =>
  Array.from({ length: a.length / players }, (_, r) => a[r * players + p] ?? Number.NaN)

/** A labelled row of controls. */
function Row({ label, children }: { label: string; children: ReactNode }) {
  return (
    <div className="flex flex-wrap items-end gap-3">
      <span className="text-xs font-medium text-muted-foreground">{label}</span>
      {children}
    </div>
  )
}

const LEAGUE = { players: 8, games: 400, spread: 1, drift: 0, seed: 1 }
type LeagueValues = typeof LEAGUE

function LeagueRow({ v, set }: { v: LeagueValues; set: (patch: Partial<LeagueValues>) => void }) {
  return (
    <Row label="1 · league">
      <NumberField
        label="players"
        value={v.players}
        onChange={(players) => set({ players })}
        min={2}
        max={10}
        integer
      />
      <NumberField
        label="games"
        value={v.games}
        onChange={(games) => set({ games })}
        min={10}
        max={5000}
        integer
        ladder={[200, 400, 1000, 2000]}
      />
      <NumberField
        label="skill spread (log-odds sd)"
        value={v.spread}
        onChange={(spread) => set({ spread })}
        min={0.2}
        max={2}
        step={0.05}
        slider
      />
      <NumberField
        label="skill drift per game"
        value={v.drift}
        onChange={(drift) => set({ drift })}
        min={0}
        max={0.1}
        step={0.005}
        slider
      />
      <NumberField label="seed" value={v.seed} onChange={(seed) => set({ seed })} min={0} max={9999} integer />
    </Row>
  )
}

/** A vertical marker on the game axis that moves the player. */
function GameMarker({ at, onMove, colour }: { at: number; onMove: (g: number) => void; colour: string }) {
  return (
    <DraggableLine
      axis="x"
      value={at}
      onChange={(v) => onMove(Math.round(v))}
      step={1}
      label={`game ${at}`}
      colour={colour}
    />
  )
}

// ── 1 · Ratings chase the true skills ────────────────────────────────────────────────────────────────────────────────

export function RatingTrajectorySpecimen() {
  const t = useTokens()
  const { values: v, set } = useParams({ ...LEAGUE, method: 'elo' as System, k: 24, period: 10, tau: 0.5 })
  const { players, games, spread, drift, seed, method, k, period, tau } = v
  const lg = useMemo(() => league(seed, { players, games, spread, drift }), [players, games, spread, drift, seed])
  const run: RatingRun = useMemo(
    () => rate(method, lg.results, { players, k, period, tau }),
    [lg, method, k, period, tau, players],
  )
  const agree = useMemo(() => agreement(run.history, lg.truth, players), [run, lg, players])
  const loss = useMemo(() => runningLogLoss(lg.results, run.predicted), [lg, run])
  const pb = usePlayback(games + 1, { fps: 60 })
  const g = Math.min(pb.frame, games)
  const span = Math.max(400, 3 * ELO * spread)
  const lim = useMemo((): [number, number] => [1500 - span, 1500 + span], [span])
  const xs = useMemo(() => Array.from({ length: games + 1 }, (_, i) => i), [games])
  const series = useMemo(
    () =>
      Array.from({ length: players }, (_, p) => ({
        rating: column(run.history, players, p),
        truth: column(lg.truth, players, p),
        sd: run.deviations ? column(run.deviations, players, p) : null,
      })),
    [run, lg, players],
  )
  const last = g > 0 ? lg.results[g - 1] : undefined
  const buildSeason = useCallback(
    (fig: Figure) => {
      const bands: Band[] = series.flatMap((s, p) =>
        s.sd
          ? [
              {
                name: `P${p + 1} ± 2 RD`,
                x: xs,
                lower: s.rating.map((r, i) => r - 2 * (s.sd?.[i] ?? 0)),
                upper: s.rating.map((r, i) => r + 2 * (s.sd?.[i] ?? 0)),
                colour: slot(t, p),
                opacity: 0.08,
              },
            ]
          : [],
      )
      const curves: Curve[] = [
        ...series.map((s, p): Curve => ({ name: `P${p + 1}`, x: xs, y: s.rating, colour: slot(t, p) })),
        ...series.map((s, p): Curve => ({
          name: `P${p + 1} true skill`,
          x: xs,
          y: s.truth,
          colour: slot(t, p),
          dash: 'dashed',
          width: 1,
        })),
      ]
      return cartesian([...(bands.length ? [band(bands)] : []), lines(curves)], {
        figure: fig,
        title: 'ratings over the season',
        x: { label: 'games played', limits: [0, games] },
        y: { label: 'rating (Elo scale)', limits: lim },
        legend: false,
      })
    },
    [series, xs, t, games, lim],
  )
  const buildNow = useCallback(
    (fig: Figure) => {
      const now = series.map((s) => ({ x: s.truth[g] ?? Number.NaN, y: s.rating[g] ?? Number.NaN, sd: s.sd?.[g] ?? 0 }))
      const bars: Curve[] = run.deviations
        ? [
            {
              name: '± 2 RD',
              x: now.flatMap((q) => [q.x, q.x, Number.NaN]),
              y: now.flatMap((q) => [q.y - 2 * q.sd, q.y + 2 * q.sd, Number.NaN]),
              colour: t.muted,
              width: 1,
            },
          ]
        : []
      return cartesian(
        [
          lines([{ name: 'rating = skill', x: lim, y: lim, colour: t.fg, dash: 'dashed', width: 1 }, ...bars]),
          points(now.map((q, p) => ({ name: `P${p + 1}`, x: [q.x], y: [q.y], colour: slot(t, p), size: 8 }))),
        ],
        {
          figure: fig,
          title: `after game ${g}`,
          x: { label: 'true skill (Elo scale)', limits: lim },
          y: { label: 'rating (Elo scale)', limits: lim },
          legend: false,
        },
      )
    },
    [series, run, g, t, lim],
  )
  const readouts: ReadoutItem[] = [
    {
      label: 'last result',
      value: last ? `P${last.a + 1} ${last.score === 1 ? 'beat' : 'lost to'} P${last.b + 1}` : '—',
    },
    { label: 'predicted P(win)', value: last ? fmt(run.predicted[g - 1] ?? Number.NaN) : '—' },
    { label: 'Spearman vs truth', value: fmt(agree[g] ?? Number.NaN) },
    { label: 'log loss so far', value: g > 0 ? fmt(loss[g - 1] ?? Number.NaN) : '—' },
  ]
  return (
    <FigureFrame
      width="fill"
      height="auto"
      playback={pb}
      title="Ratings chase the true skills"
      purpose="Each result moves the two players' ratings by the surprise, score minus expected score; Elo's step is a fixed K, while Glicko scales it by the rating deviation, which shrinks as a player's games accumulate."
      controls={
        <div className="flex w-full flex-col gap-3">
          <LeagueRow v={v} set={set} />
          <Row label="2 · rating system">
            <Choice label="system" value={method} onChange={(m) => set({ method: m })} options={SYSTEMS} />
            {method === 'elo' && (
              <NumberField
                label="K-factor"
                value={k}
                onChange={(x) => set({ k: x })}
                min={1}
                max={400}
                ladder={[8, 16, 24, 32, 64]}
              />
            )}
            {method !== 'elo' && (
              <NumberField
                label="games per rating period"
                value={period}
                onChange={(x) => set({ period: x })}
                min={1}
                max={500}
                integer
                ladder={[1, 5, 10, 50]}
              />
            )}
            {method === 'glicko2' && (
              <NumberField
                label="τ (volatility change)"
                value={tau}
                onChange={(x) => set({ tau: x })}
                min={0.05}
                max={2}
                ladder={[0.3, 0.5, 1.2]}
              />
            )}
          </Row>
          <div className="w-full">
            <Player controller={pb} stamp={(f) => `3 · game ${f}`} />
          </div>
        </div>
      }
      readouts={readouts}
      caption="omai-engine's eloGames dataset (random pairings, P(a beats b) = σ(s_a − s_b) for log-odds skills, which can drift by a random walk; no draws) rated by the pgm updates: eloUpdate with K, or Glicko (glickoInflate by c = 15 at the start of each rating period, then glickoUpdate) and Glicko-2 (glicko2Update with τ) once per period. Left: each player's rating (solid) and true skill on Elo's scale, 1500 + (400/ln 10) s (dashed, same colour); under Glicko a band of ±2 RD. Right: ratings against true skills after the current game, with ±2 RD bars, and the line rating = skill. Play the games, or drag the game marker on the left chart. A large K tracks drift but jitters; a small K settles but lags; Glicko's deviations start at 350 and shrink, so early games move ratings most."
    >
      <div className="grid w-full grid-cols-1 gap-3 md:grid-cols-2">
        <ResponsiveChart
          className="min-w-0"
          aspect={360 / 280}
          build={buildSeason}
          overlay={<GameMarker at={g} onMove={(x) => pb.seek(Math.max(0, Math.min(games, x)))} colour={t.fg} />}
        />
        <ResponsiveChart className="min-w-0" aspect={360 / 280} build={buildNow} />
      </div>
    </FigureFrame>
  )
}

// ── 2 · Which system predicts best ───────────────────────────────────────────────────────────────────────────────────

const COMPARED = ['Elo', 'Glicko', 'Glicko-2', 'Bradley–Terry (refit)'] as const

export function RatingComparisonSpecimen() {
  const t = useTokens()
  const { values: v, set } = useParams({ ...LEAGUE, k: 24, period: 10, prior: 2, refit: 20 })
  const { players, games, spread, drift, seed, k, period, prior, refit } = v
  const curves = useMemo(() => {
    const lg = league(seed, { players, games, spread, drift })
    const runs = [
      rate('elo', lg.results, { players, k }),
      rate('glicko', lg.results, { players, period }),
      rate('glicko2', lg.results, { players, period }),
      prequentialBradleyTerry(lg.results, { players, refit, priorGames: prior }),
    ]
    return runs.map((r) => ({
      loss: runningLogLoss(lg.results, r.predicted),
      agreement: agreement(r.history, lg.truth, players),
    }))
  }, [players, games, spread, drift, seed, k, period, refit, prior])
  const pb = usePlayback(games + 1, { fps: 60 })
  const g = Math.min(pb.frame, games)
  const xs = useMemo(() => Array.from({ length: games }, (_, i) => i + 1), [games])
  const xs0 = useMemo(() => Array.from({ length: games + 1 }, (_, i) => i), [games])
  const seek = (x: number) => pb.seek(Math.max(0, Math.min(games, x)))
  const buildLoss = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'coin flip', x: [0, games], y: [Math.LN2, Math.LN2], colour: t.muted, dash: 'dashed', width: 1 },
            ...curves.map((c, i): Curve => ({
              name: COMPARED[i] ?? '',
              x: xs,
              y: Array.from(c.loss),
              colour: slot(t, i),
            })),
          ]),
        ],
        {
          figure: fig,
          title: 'predictive log loss',
          x: { label: 'games played', limits: [0, games] },
          y: { label: 'mean log loss so far (nats)', limits: [0.3, 0.9] },
        },
      ),
    [curves, xs, games, t],
  )
  const buildRank = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines(
            curves.map((c, i): Curve => ({
              name: COMPARED[i] ?? '',
              x: xs0,
              y: Array.from(c.agreement),
              colour: slot(t, i),
            })),
          ),
        ],
        {
          figure: fig,
          title: 'agreement with the true order',
          x: { label: 'games played', limits: [0, games] },
          y: { label: 'Spearman ρ with true skill', limits: [-0.5, 1] },
        },
      ),
    [curves, xs0, games, t],
  )
  const readouts: ReadoutItem[] = COMPARED.map((name, i) => ({
    label: name,
    value:
      g > 0
        ? `${fmt(curves[i]?.loss[g - 1] ?? Number.NaN)} nats, ρ ${fmt(curves[i]?.agreement[g] ?? Number.NaN, 2)}`
        : '—',
  }))
  return (
    <FigureFrame
      width="fill"
      height="auto"
      playback={pb}
      title="Which system predicts the next game"
      purpose="Every system is scored prequentially: each game is predicted from the games before it, so the running log loss measures prediction, and the rank correlation measures how well the ratings order the true skills."
      controls={
        <div className="flex w-full flex-col gap-3">
          <LeagueRow v={v} set={set} />
          <Row label="2 · systems">
            <NumberField
              label="Elo K"
              value={k}
              onChange={(x) => set({ k: x })}
              min={1}
              max={400}
              ladder={[8, 16, 24, 32, 64]}
            />
            <NumberField
              label="Glicko period (games)"
              value={period}
              onChange={(x) => set({ period: x })}
              min={1}
              max={500}
              integer
              ladder={[1, 5, 10, 50]}
            />
            <NumberField
              label="Bradley–Terry prior games"
              value={prior}
              onChange={(x) => set({ prior: x })}
              min={0}
              max={50}
              integer
              ladder={[0, 1, 2, 5]}
            />
            <NumberField
              label="Bradley–Terry refit every"
              value={refit}
              onChange={(x) => set({ refit: x })}
              min={1}
              max={500}
              integer
              ladder={[5, 10, 20, 50]}
            />
          </Row>
          <div className="w-full">
            <Player controller={pb} stamp={(f) => `3 · game ${f}`} />
          </div>
        </div>
      }
      readouts={readouts}
      caption="One league from omai-engine's eloGames dataset rated by Elo (eloUpdate), Glicko and Glicko-2 (glickoUpdate, glicko2Update, once per rating period) and by Bradley–Terry refitted every few games on the games so far (pgm fitBradleyTerry, by MM; each player also gets the given number of virtual wins and losses against a reference player of average strength, a prior that keeps every strength finite) and predicting each game from the fit before it. The running log loss and Spearman's ρ (omai stats spearman) score them. A coin flip scores ln 2 ≈ 0.69 nats. Bradley–Terry weighs every past game equally: with a small prior its early fits are overconfident and its log loss starts high, and with drifting skills its old games mislead it, while the online systems forget. Play the games, or drag the marker on either chart."
    >
      <div className="grid w-full grid-cols-1 gap-3 md:grid-cols-2">
        <ResponsiveChart
          className="min-w-0"
          aspect={360 / 280}
          build={buildLoss}
          overlay={<GameMarker at={g} onMove={seek} colour={t.fg} />}
        />
        <ResponsiveChart
          className="min-w-0"
          aspect={360 / 280}
          build={buildRank}
          overlay={<GameMarker at={g} onMove={seek} colour={t.fg} />}
        />
      </div>
    </FigureFrame>
  )
}

// ── 3 · Item response theory ─────────────────────────────────────────────────────────────────────────────────────────

type IrtModel = '2pl' | '1pl'
const MODELS: { value: IrtModel; label: string }[] = [
  { value: '2pl', label: '2PL (a and b per item)' },
  { value: '1pl', label: '1PL (Rasch: a = 1)' },
]
const GRID = Array.from({ length: 161 }, (_, i) => -4 + i * 0.05)

export function ItemResponseSpecimen() {
  const t = useTokens()
  const { values: v, set } = useParams({ persons: 200, items: 8, model: '2pl' as IrtModel, seed: 2, theta: 0 })
  const { persons, items, model, seed, theta } = v
  const { truth, fit } = useMemo(() => {
    const d = generate(irtResponses, {
      knobs: { respondents: persons, items, model: '2pl' },
      key: keyFromPath(0, 'lab/irt', seed),
    })
    const responses = toArray(d.data.x) as (0 | 1)[][]
    const planted = (d.truth.extra?.['items'] ?? []) as readonly IrtItem[]
    return { truth: planted, fit: fitIrt({ responses, model }) }
  }, [persons, items, model, seed])
  const shown = Math.min(items, 10)
  const curves = useMemo(
    () => fit.items.slice(0, shown).map((it) => GRID.map((th) => irtProbability(it, th))),
    [fit, shown],
  )
  const information = useMemo(() => GRID.map((th) => irtTestInformation(fit.items, th)), [fit])
  const infoAt = irtTestInformation(fit.items, theta)
  const expected = fit.items.reduce((s, it) => s + irtProbability(it, theta), 0)
  const infoRange = useHeldRange([0, Math.max(...information) * 1.05], `${items}/${model}/${seed}`)
  const setTheta = (x: number) => set({ theta: Math.max(-4, Math.min(4, Math.round(x / 0.05) * 0.05)) })
  const marker = (
    <DraggableLine axis="x" value={theta} onChange={setTheta} min={-4} max={4} step={0.05} label="θ" colour={t.fg} />
  )
  const buildCurves = useCallback(
    (fig: Figure) =>
      cartesian([lines(curves.map((c, i): Curve => ({ name: `item ${i + 1}`, x: GRID, y: c, colour: slot(t, i) })))], {
        figure: fig,
        title: 'item response curves',
        x: { label: 'ability θ', limits: [-4, 4] },
        y: { label: 'P(correct)', limits: [0, 1] },
        legend: false,
      }),
    [curves, t],
  )
  const buildInfo = useCallback(
    (fig: Figure) =>
      cartesian([lines([{ name: 'I(θ)', x: GRID, y: information, colour: t.fg, width: 2 }])], {
        figure: fig,
        title: 'test information',
        x: { label: 'ability θ', limits: [-4, 4] },
        y: { label: 'test information I(θ)', limits: infoRange },
        legend: false,
      }),
    [information, infoRange, t],
  )
  const buildRecovered = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([{ name: 'b̂ = b', x: [-3, 3], y: [-3, 3], colour: t.fg, dash: 'dashed', width: 1 }]),
          points([
            {
              name: 'items',
              x: truth.map((it) => it.b),
              y: fit.items.map((it) => it.b),
              colour: slot(t, 0),
              size: 7,
            },
          ]),
        ],
        {
          figure: fig,
          title: 'difficulties recovered',
          x: { label: 'true difficulty b', limits: [-3, 3] },
          y: { label: 'fitted difficulty b̂', limits: [-3, 3] },
          legend: false,
        },
      ),
    [truth, fit, t],
  )
  const readouts: ReadoutItem[] = [
    { label: 'I(θ)', value: fmt(infoAt) },
    { label: 'SE(θ̂) = 1/√I', value: fmt(1 / Math.sqrt(infoAt)) },
    { label: 'expected score', value: fmt(expected) },
    { label: 'log-likelihood', value: fmt(fit.logLikelihood, 5) },
    { label: 'converged', value: fit.converged ? `yes (${fit.steps} EM steps)` : 'no' },
  ]
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Item response curves and information"
      purpose="An item's response curve P(correct | θ) = σ(a(θ − b)) rises through ½ at its difficulty b with slope set by its discrimination a; its information a²P(1 − P) peaks there, and the test's information I(θ) sets the standard error 1/√I(θ) of an ability estimate."
      controls={
        <div className="flex w-full flex-col gap-3">
          <Row label="1 · test">
            <NumberField
              label="persons"
              value={persons}
              onChange={(x) => set({ persons: x })}
              min={10}
              max={2000}
              integer
              ladder={[50, 200, 500]}
            />
            <NumberField
              label="items"
              value={items}
              onChange={(x) => set({ items: x })}
              min={2}
              max={40}
              integer
              ladder={[5, 8, 15, 30]}
            />
            <Choice label="fitted model" value={model} onChange={(m) => set({ model: m })} options={MODELS} />
            <NumberField label="seed" value={seed} onChange={(x) => set({ seed: x })} min={0} max={9999} integer />
          </Row>
          <Row label="2 · ability">
            <NumberField label="ability θ" value={theta} onChange={setTheta} min={-4} max={4} step={0.05} slider />
          </Row>
        </div>
      }
      readouts={readouts}
      caption="omai-engine's irtResponses dataset draws answers from a 2PL model: abilities θ ~ N(0, 1), difficulties spread evenly over [−2, 2] and discriminations cycling through 0.6, 1, 1.4 and 1.8. pgm fitIrt estimates b (and a, under 2PL) by marginal maximum likelihood with θ integrated out by Gauss–Hermite quadrature (Bock–Aitkin EM). Left: the fitted response curves of the first ten items, with the probe at θ. Middle: the test information (irtTestInformation), largest where the item difficulties cluster. Right: fitted against true difficulties. Drag θ on either of the first two charts."
    >
      <div className="grid w-full grid-cols-1 gap-3 md:grid-cols-3">
        <ResponsiveChart className="min-w-0" aspect={240 / 280} build={buildCurves} overlay={marker} />
        <ResponsiveChart className="min-w-0" aspect={240 / 280} build={buildInfo} overlay={marker} />
        <ResponsiveChart className="min-w-0" aspect={240 / 280} build={buildRecovered} />
      </div>
    </FigureFrame>
  )
}
