/**
 * Chess ratings on three sites: one simulated population (the same true skills, the same games) rated by chess.com's
 * Glicko-1, Lichess's Glicko-2 and FIDE's Elo, each with its published (or assumed) settings. The population, its
 * games, the ratings, settled values, scale maps and settling counts are composed in ./rating-streams on omai-engine's
 * pgm rating updates.
 */
import { useCallback, useMemo, useState, type ReactNode } from 'react'
import { band, cartesian, histogram, lines, points, type Band, type Curve } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  Backdrop,
  DraggableLine,
  FigureFrame,
  NumberField,
  Player,
  ResponsiveChart,
  useOverlay,
  useParams,
  usePlayback,
  useTokens,
  useHeldRange,
  Choice,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { histogram as binCounts } from 'omai-engine/stats'
import { toFlat } from 'omai-engine/tensor'
import { slot } from '@lab/kit/plot/data'
import {
  LICHESS_PROVISIONAL_RD,
  chessComSpec,
  chessComStarts,
  declaredNoise,
  fideSpec,
  lichessSpec,
  rateStream,
  ratingPopulation,
  ratingScaleMap,
  settledRatings,
  settlingGames,
  type RatingTrace,
} from './rating-streams'

const fmt = (v: number, digits = 3) => (Number.isFinite(v) ? formatNumber(Number(v.toPrecision(digits))) : '—')
const SITES = ['chess.com (Glicko-1)', 'Lichess (Glicko-2)', 'FIDE (Elo)'] as const

type Start = 'declared' | '400' | '800' | '1200' | '1600'
const START_CHOICES: { value: Start; label: string }[] = [
  { value: 'declared', label: 'self-declared level' },
  { value: '400', label: 'all at 400 (new to chess)' },
  { value: '800', label: 'all at 800 (beginner)' },
  { value: '1200', label: 'all at 1200 (intermediate)' },
  { value: '1600', label: 'all at 1600 (advanced)' },
]
type Pairing = 'rating' | 'random'
const PAIRINGS: { value: Pairing; label: string }[] = [
  { value: 'rating', label: 'similar rating' },
  { value: 'random', label: 'random opponents' },
]

const DEFAULTS = {
  players: 300,
  days: 120,
  perDay: 2,
  spread: 350,
  matchmaking: 'rating' as Pairing,
  seed: 1,
  start: 'declared' as Start,
  c: 18,
}
type Settings = typeof DEFAULTS

function Row({ label, children }: { label: string; children: ReactNode }) {
  return (
    <div className="flex flex-wrap items-end gap-3">
      <span className="text-xs font-medium text-muted-foreground">{label}</span>
      {children}
    </div>
  )
}

function PopulationRows({ s, set }: { s: Settings; set: (patch: Partial<Settings>) => void }) {
  return (
    <>
      <Row label="1 · population">
        <NumberField
          label="players"
          value={s.players}
          onChange={(x) => set({ players: x })}
          min={10}
          max={2000}
          integer
          ladder={[100, 300, 1000]}
        />
        <NumberField
          label="days"
          value={s.days}
          onChange={(x) => set({ days: x })}
          min={2}
          max={1000}
          integer
          ladder={[30, 120, 365]}
        />
        <NumberField
          label="games per day"
          value={s.perDay}
          onChange={(x) => set({ perDay: x })}
          min={1}
          max={20}
          integer
          ladder={[1, 2, 5]}
        />
        <NumberField
          label="true-skill sd (points)"
          value={s.spread}
          onChange={(x) => set({ spread: x })}
          min={100}
          max={600}
          step={10}
          slider
        />
        <Choice label="pairing" value={s.matchmaking} onChange={(m) => set({ matchmaking: m })} options={PAIRINGS} />
        <NumberField label="seed" value={s.seed} onChange={(x) => set({ seed: x })} min={0} max={9999} integer />
      </Row>
      <Row label="2 · sites">
        <Choice label="chess.com start" value={s.start} onChange={(x) => set({ start: x })} options={START_CHOICES} />
        <NumberField
          label="chess.com c per day (assumed)"
          value={s.c}
          onChange={(x) => set({ c: x })}
          min={0}
          ladder={[0, 10, 18, 40]}
        />
      </Row>
    </>
  )
}

/** The population and its three ratings. */
function useSimulation(s: Settings) {
  return useMemo(() => {
    const pop = ratingPopulation(s.seed, {
      players: s.players,
      rounds: s.days,
      gamesPerRound: s.perDay,
      spread: s.spread,
      matchmaking: s.matchmaking,
    })
    const relative = pop.skills.subarray(0, s.players)
    const starts = s.start === 'declared' ? chessComStarts(relative, declaredNoise(s.seed, s.players)) : Number(s.start)
    const traces: RatingTrace[] = [
      rateStream(pop, { ...chessComSpec(starts), c: s.c }),
      rateStream(pop, lichessSpec()),
      rateStream(pop, fideSpec()),
    ]
    return { pop, relative, traces }
  }, [s.players, s.days, s.perDay, s.spread, s.matchmaking, s.seed, s.start, s.c])
}

/** Column p of a row-major [rows × players] array. */
const column = (a: ArrayLike<number>, players: number, p: number, rows: number) =>
  Array.from({ length: rows }, (_, r) => a[r * players + p] ?? Number.NaN)

const EDGES = Array.from({ length: 31 }, (_, i) => i * 100)
/** Finite ratings, with the few outside the 0–3000 bins put in the end bins. */
const inBins = (values: ArrayLike<number>) =>
  Array.from(values)
    .filter(Number.isFinite)
    .map((r) => Math.min(3000 - 1e-9, Math.max(0, r)))

/** A click on the chart, in data coordinates. */
function ClickPicker({ onPick }: { onPick: (p: [number, number]) => void }) {
  const { dataOf } = useOverlay()
  return (
    <Backdrop
      cursor="pointer"
      onPointerDown={(e) => {
        const [x, y] = dataOf(e)
        onPick([x, y])
      }}
    />
  )
}

const SOURCES =
  'Settings: chess.com uses Glicko (support.chess.com/en/articles/8566476); its sign-up levels start at 400, 800, 1200 or 1600 (as reported in chess.com forums); RD₀ 350, c, the RD floor 30 and the rating floor 100 are not public and are assumed from Glickman’s glicko.pdf (glicko.net/glicko/glicko.pdf). Lichess uses Glicko-2 from 1500 ± 1000 (RD 500), provisional while RD > 110 (lichess.org/faq), RD within [45, 500], volatility 0.09 (≤ 0.1), rating floor 400 and 0.21436 rating periods per day (lila Glicko.scala), τ = 0.75 (lila PR #4034). FIDE: K 40 for the first 30 games, then 20, 10 from 2400; the initial rating after 5 games is Ra + dp with two draws against 1800, at most 2200; ratings below 1400 are not published (handbook.fide.com/chapter/B022024). FIDE’s unrated opponents count at 1500 here, an assumption of a pool where nobody starts rated.'

// ── 1 · The same players on three scales ─────────────────────────────────────────────────────────────────────────────

export function ChessSitesSpecimen() {
  const t = useTokens()
  const { values: s, set } = useParams(DEFAULTS)
  const { pop, relative, traces } = useSimulation(s)
  const P = pop.players
  const rows = pop.rounds.length + 1
  const pb = usePlayback(rows, { fps: 60 })
  const day = Math.min(pb.frame, rows - 1)
  const [pinned, setPinned] = useState<number | null>(null)
  const median = useMemo(() => {
    const order = Array.from({ length: P }, (_, p) => p).sort((a, b) => (relative[a] ?? 0) - (relative[b] ?? 0))
    return order[Math.floor(P / 2)] ?? 0
  }, [relative, P])
  const focus = pinned !== null && pinned < P ? pinned : median
  const now = useMemo(() => traces.map((tr) => tr.mean.subarray(day * P, (day + 1) * P)), [traces, day, P])
  const [cc, li, fi] = [now[0] ?? new Float64Array(), now[1] ?? new Float64Array(), now[2] ?? new Float64Array()]
  const maps = useMemo(() => [ratingScaleMap(cc, li), ratingScaleMap(cc, fi)], [cc, li, fi])
  const truthMaps = useMemo(() => now.map((r) => ratingScaleMap(relative, r)), [now, relative])
  const series = useMemo(
    () =>
      traces.map((tr) => ({
        x: column(tr.played, P, focus, rows),
        mean: column(tr.mean, P, focus, rows),
        sd: column(tr.sd, P, focus, rows),
      })),
    [traces, P, focus, rows],
  )
  const played = traces[0]?.played[day * P + focus] ?? 0
  const maxGames = (rows - 1) * s.perDay
  const buildPlayer = useCallback(
    (fig: Figure) => {
      const bands: Band[] = series.flatMap((q, i) =>
        Number.isFinite(q.sd[0])
          ? [
              {
                name: `${SITES[i]} ± 2 RD`,
                x: q.x,
                lower: q.mean.map((m, r) => m - 2 * (q.sd[r] ?? 0)),
                upper: q.mean.map((m, r) => m + 2 * (q.sd[r] ?? 0)),
                colour: slot(t, i),
                opacity: 0.1,
              },
            ]
          : [],
      )
      return cartesian(
        [
          band(bands),
          lines(series.map((q, i): Curve => ({ name: SITES[i] ?? '', x: q.x, y: q.mean, colour: slot(t, i) }))),
        ],
        {
          figure: fig,
          title: `player ${focus}: start to settled`,
          x: { label: 'games played', limits: [0, maxGames] },
          y: { label: 'rating', limits: [0, 3000] },
        },
      )
    },
    [series, t, focus, maxGames],
  )
  const buildDays = useCallback(
    (fig: Figure) =>
      cartesian(
        now.map((r, i) => histogram(inBins(r), { bins: EDGES, name: SITES[i], colour: slot(t, i), opacity: 0.4 })),
        {
          figure: fig,
          title: `ratings on day ${day}`,
          x: { label: 'rating', limits: [0, 3000] },
          // A fifth of the pool: the day-0 spikes (everyone at a starting rating) are cut so the spread stays legible.
          y: { label: 'players', limits: [0, Math.max(5, Math.ceil(P / 5))] },
        },
      ),
    [now, t, day, P],
  )
  const buildCompare = useCallback(
    (fig: Figure) => {
      const rated = (r: Float64Array) =>
        Array.from(cc).flatMap((x, p) => (Number.isFinite(r[p]) ? [[x, r[p] ?? 0]] : []))
      const pairs = [rated(li), rated(fi)]
      const fit = (m: { intercept: number; slope: number }) => [m.intercept, m.intercept + 3000 * m.slope]
      const mine = [li[focus], fi[focus]].filter((y): y is number => y !== undefined && Number.isFinite(y))
      return cartesian(
        [
          lines([{ name: 'equal ratings', x: [0, 3000], y: [0, 3000], colour: t.muted, dash: 'dashed', width: 1 }]),
          points(
            pairs.map((ps, i) => ({
              name: SITES[i + 1] ?? '',
              x: ps.map((q) => q[0] ?? 0),
              y: ps.map((q) => q[1] ?? 0),
              colour: slot(t, i + 1),
              size: 4,
            })),
          ),
          lines([
            {
              name: 'Lichess fit',
              x: [0, 3000],
              y: fit(maps[0] ?? { intercept: NaN, slope: NaN }),
              colour: slot(t, 1),
              width: 1,
            },
            {
              name: 'FIDE fit',
              x: [0, 3000],
              y: fit(maps[1] ?? { intercept: NaN, slope: NaN }),
              colour: slot(t, 2),
              width: 1,
            },
          ]),
          points([{ name: `player ${focus}`, x: mine.map(() => cc[focus] ?? 0), y: mine, colour: t.fg, size: 10 }]),
        ],
        {
          figure: fig,
          title: 'the same player on two sites',
          x: { label: 'chess.com rating', limits: [0, 3000] },
          y: { label: 'Lichess or FIDE rating', limits: [0, 3000] },
        },
      )
    },
    [cc, li, fi, maps, focus, t],
  )
  const pickNearest = ([x, y]: [number, number]) => {
    let best = -1
    let bestD = Infinity
    for (let p = 0; p < P; p++)
      for (const other of [li, fi]) {
        const d = ((cc[p] ?? 0) - x) ** 2 + ((other[p] ?? 0) - y) ** 2
        if (d < bestD) {
          bestD = d
          best = p
        }
      }
    if (best >= 0 && bestD < 150 ** 2) setPinned((prev) => (prev === best ? null : best))
    else setPinned(null)
  }
  const sdAt = (i: number) => traces[i]?.sd[day * P + focus] ?? Number.NaN
  const groups = [
    {
      title: `player ${focus}${pinned !== null ? ' (pinned)' : ' (median skill)'}, day ${day}`,
      items: [
        { label: 'true skill − pool mean', value: fmt(relative[focus] ?? Number.NaN) },
        { label: 'games', value: played },
        ...SITES.map((name, i) => ({
          label: Number.isFinite(traces[i]?.sd[0] ?? Number.NaN) ? `${name} ± 2 RD` : name,
          value: `${fmt(now[i]?.[focus] ?? Number.NaN, 4)}${Number.isFinite(sdAt(i)) ? ` ± ${fmt(2 * sdAt(i), 2)}` : ''}`,
        })),
      ],
    },
    {
      title: `scales on day ${day}`,
      items: [
        ...SITES.map((name, i) => ({
          label: `${name.split(' ')[0]} = a + b·skill`,
          value: `a ${fmt(truthMaps[i]?.intercept ?? Number.NaN, 4)}, b ${fmt(truthMaps[i]?.slope ?? Number.NaN, 2)}`,
        })),
        {
          label: 'Lichess − chess.com',
          value: `${fmt(maps[0]?.offset ?? Number.NaN, 3)} ± ${fmt(maps[0]?.spread ?? Number.NaN, 2)}`,
        },
        {
          label: 'FIDE − chess.com',
          value: `${fmt(maps[1]?.offset ?? Number.NaN, 3)} ± ${fmt(maps[1]?.spread ?? Number.NaN, 2)}`,
        },
      ],
    },
  ]
  return (
    <FigureFrame
      readouts={[...groups.flatMap((g) => g.items.map((r) => ({ ...r, group: g.title })))]}
      width="fill"
      height="auto"
      playback={pb}
      title="The same players on three rating scales"
      purpose="One population with fixed true skills plays the same games, rated by chess.com's Glicko-1, Lichess's Glicko-2 and FIDE's Elo; the three scales end up shifted against each other by their starting ratings and update rules, while the order of the players is the same."
      controls={
        <div className="flex w-full flex-col gap-3">
          <PopulationRows s={s} set={set} />
          <div className="w-full">
            <Player controller={pb} stamp={(f) => `3 · day ${f}`} />
          </div>
        </div>
      }
      caption={`ratingPopulation (composed in ./rating-streams on omai-engine draws): ${s.players} players with true skills ~ N(0, ${s.spread}²) relative to the pool, ${s.perDay} games a day, paired by similar rating (the simulator's own Elo plus noise, so all three sites see identical games) or at random; outcomes from the Bradley–Terry model, P(win) = 1/(1 + 10^(−d/400)). rateStream rates the stream with lichessSpec, chessComSpec and fideSpec (omai pgm glickoUpdate, glicko2Update and Elo updates). Left: the pinned player's three ratings against the games played, with ±2 RD bands on the Glicko sites (FIDE's starts after five unrated games). Middle: the ratings of everyone on the chosen day, by site. Right: each player's Lichess (and FIDE) rating against their chess.com rating; the dashed line is equality. Click a point on the right to pin that player, click away to unpin; play the days or drag the day marker on the left. A closed pool keeps the level it started at: chess.com's self-declared starts (average about 1200) and Lichess's 1500 make the same players about 300 points apart, and FIDE's anchors (two draws against 1800) pull its scale up and compress it. Real conversion charts show the same kind of offset, shrinking with strength (ChessGoals' survey of about 20,000 accounts: chess.com blitz 800 ≈ Lichess blitz 1290, 2000 ≈ 2080; chessgoals.com/rating-comparison); real pools differ in who plays where, which no simulation of one population can show. ${SOURCES}`}
    >
      <div className="flex w-full flex-col gap-3">
        <div className="grid w-full grid-cols-1 gap-3 md:grid-cols-3">
          <ResponsiveChart
            className="min-w-0"
            aspect={240 / 280}
            build={buildPlayer}
            overlay={
              <DraggableLine
                axis="x"
                value={played}
                onChange={(g) => pb.seek(Math.max(0, Math.min(rows - 1, Math.round(g / s.perDay))))}
                label={`day ${day}`}
                colour={t.fg}
              />
            }
          />
          <ResponsiveChart className="min-w-0" aspect={240 / 280} build={buildDays} />
          <ResponsiveChart
            className="min-w-0"
            aspect={240 / 280}
            build={buildCompare}
            overlay={<ClickPicker onPick={pickNearest} />}
          />
        </div>
      </div>
    </FigureFrame>
  )
}

// ── 2 · How fast new players settle ─────────────────────────────────────────────────────────────────────────────────

const quantile = (sorted: number[], q: number) =>
  sorted.length ? (sorted[Math.min(sorted.length - 1, Math.floor(q * sorted.length))] ?? NaN) : NaN

export function SettlingSpecimen() {
  const t = useTokens()
  const { values: v, set } = useParams({ ...DEFAULTS, tolerance: 50, hold: 10 })
  const { tolerance, hold } = v
  const { pop, traces } = useSimulation(v)
  const P = pop.players
  const rows = pop.rounds.length + 1
  const sorted = useMemo(
    () =>
      traces.map((tr) => {
        const settled = settledRatings(tr)
        return Array.from(
          Float64Array.from({ length: P }, (_, p) => settlingGames(tr, p, { tolerance, hold, settled }))
            .filter(Number.isFinite)
            .sort(),
        )
      }),
    [traces, P, tolerance, hold],
  )
  // RD across players by day: the median and the 10–90 % band, for the two Glicko sites.
  const rd = useMemo(
    () =>
      traces.slice(0, 2).map((tr) => {
        const q = (r: number, f: number) => {
          const vals = Array.from(tr.sd.subarray(r * P, (r + 1) * P)).sort((a, b) => a - b)
          return vals[Math.min(P - 1, Math.floor(f * P))] ?? Number.NaN
        }
        return {
          x: Array.from({ length: rows }, (_, r) => r * v.perDay),
          median: Array.from({ length: rows }, (_, r) => q(r, 0.5)),
          low: Array.from({ length: rows }, (_, r) => q(r, 0.1)),
          high: Array.from({ length: rows }, (_, r) => q(r, 0.9)),
        }
      }),
    [traces, P, rows, v.perDay],
  )
  const provisional = (() => {
    const at = rd[1]?.median.findIndex((m) => m <= LICHESS_PROVISIONAL_RD) ?? -1
    return at < 0 ? NaN : at * v.perDay
  })()
  const maxGames = (rows - 1) * v.perDay
  const binWidth = Math.max(1, Math.ceil(maxGames / 30))
  const edges = useMemo(
    () => Array.from({ length: Math.ceil(maxGames / binWidth) + 2 }, (_, i) => i * binWidth),
    [maxGames, binWidth],
  )
  const top = Math.max(
    5,
    ...sorted.map((x) => (x.length ? Math.max(...toFlat(binCounts(x, { bins: edges }).counts)) : 0)),
  )
  const countRange = useHeldRange([0, top * 1.05], `${P}/${v.seed}/${tolerance}/${hold}`)
  const buildRd = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          band(
            rd.map((q, i) => ({
              name: `${SITES[i]} 10–90 %`,
              x: q.x,
              lower: q.low,
              upper: q.high,
              colour: slot(t, i),
              opacity: 0.12,
            })),
          ),
          lines([
            ...rd.map((q, i): Curve => ({ name: SITES[i] ?? '', x: q.x, y: q.median, colour: slot(t, i) })),
            {
              name: 'Lichess provisional (RD 110)',
              x: [0, maxGames],
              y: [110, 110],
              colour: t.muted,
              dash: 'dashed',
              width: 1,
            },
            {
              name: 'Lichess leaderboard (RD 75)',
              x: [0, maxGames],
              y: [75, 75],
              colour: t.muted,
              dash: 'dashed',
              width: 1,
            },
          ]),
        ],
        {
          figure: fig,
          title: 'the provisional deviation shrinking',
          x: { label: 'games played', limits: [0, maxGames] },
          y: { label: 'rating deviation (points)', limits: [0, 520] },
        },
      ),
    [rd, t, maxGames],
  )
  const buildSettle = useCallback(
    (fig: Figure) =>
      cartesian(
        sorted.flatMap((x, i) =>
          x.length ? [histogram(x, { bins: edges, name: SITES[i], colour: slot(t, i), opacity: 0.4 })] : [],
        ),
        {
          figure: fig,
          title: `games to settle within ±${tolerance}`,
          x: { label: 'games played', limits: [0, maxGames] },
          y: { label: 'players', limits: countRange },
        },
      ),
    [sorted, edges, t, tolerance, maxGames, countRange],
  )
  const groups = [
    {
      title: 'games to settle (median, 90th percentile)',
      items: SITES.map((name, i) => ({
        label: name,
        value: `${fmt(quantile(sorted[i] ?? [], 0.5))}, ${fmt(quantile(sorted[i] ?? [], 0.9))} (${sorted[i]?.length ?? 0} of ${P} settled)`,
      })),
    },
    {
      title: 'deviations',
      items: [
        { label: 'Lichess: median RD ≤ 110 (not provisional) after', value: `${fmt(provisional)} games` },
        { label: 'chess.com RD at the end (median)', value: fmt(rd[0]?.median[rows - 1] ?? Number.NaN) },
        { label: 'Lichess RD at the end (median)', value: fmt(rd[1]?.median[rows - 1] ?? Number.NaN) },
      ],
    },
  ]
  return (
    <FigureFrame
      readouts={[...groups.flatMap((g) => g.items.map((r) => ({ ...r, group: g.title })))]}
      width="fill"
      height="auto"
      title="How fast new players settle"
      purpose="A new player's rating deviation starts wide (350 on chess.com, 500 on Lichess) and shrinks with every game, so early games move the rating most; the rating settles once the deviation reaches the floor set by the drift allowed per day."
      controls={
        <div className="flex w-full flex-col gap-3">
          <PopulationRows s={v} set={set} />
          <Row label="3 · settling">
            <NumberField
              label="settled within ± (points)"
              value={tolerance}
              onChange={(x) => set({ tolerance: x })}
              min={1}
              ladder={[25, 50, 100]}
            />
            <NumberField
              label="for days"
              value={hold}
              onChange={(x) => set({ hold: x })}
              min={1}
              integer
              ladder={[1, 5, 10, 30]}
            />
          </Row>
        </div>
      }
      caption={`The same simulation as above (ratingPopulation rated by chessComSpec, lichessSpec and fideSpec, composed in ./rating-streams on omai pgm updates). Left: the median rating deviation across players against games played, with the band between the 10th and 90th percentiles, for the two Glicko sites; the dashed lines are Lichess's provisional threshold (RD 110: a "?" next to the rating) and its leaderboard threshold (RD 75). FIDE has no deviation: its K is 40 for a newcomer's first 30 rated games, then 20. Right: settlingGames, the games each player needed before their rating stayed within ±${tolerance} of its settled value (the mean over the last quarter of the days) for ${hold} days running. RD stops shrinking where a game's information balances the drift added per day: chess.com's assumed c = ${v.c} a day against Lichess's volatility of 0.09 over 0.21 rating periods a day. ${SOURCES}`}
    >
      <div className="flex w-full flex-col gap-3">
        <div className="grid w-full grid-cols-1 gap-3 md:grid-cols-2">
          <ResponsiveChart className="min-w-0" aspect={360 / 280} build={buildRd} />
          <ResponsiveChart className="min-w-0" aspect={360 / 280} build={buildSettle} />
        </div>
      </div>
    </FigureFrame>
  )
}
