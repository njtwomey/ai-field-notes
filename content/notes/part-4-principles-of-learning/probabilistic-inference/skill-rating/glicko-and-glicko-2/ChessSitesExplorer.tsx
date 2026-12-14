import { useCallback, useEffect, useMemo, useState } from 'react'
import { band, cartesian, histogram, lines, points, type Band, type Curve } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  Backdrop,
  ControlPanel,
  DraggableLine,
  FigureFrame,
  NumberField,
  Player,
  ResponsiveChart,
  useOverlay,
  usePlayback,
  useTokens,
  useHeldRange,
  Select,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { zeroRange } from '../../_shared/figure'
import { histogram as binCounts } from 'omai-engine/stats'
import { toFlat } from 'omai-engine/tensor'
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
} from '../_shared/ratingStreams'

const fmt = (v: number, digits = 3) => (Number.isFinite(v) ? formatNumber(Number(v.toPrecision(digits))) : '—')

const SITES = ['chess.com (Glicko-1)', 'Lichess (Glicko-2)', 'FIDE (Elo)'] as const
/** Legend names of the top row, whose third-width panels have no room for the systems' names. */
const SHORT = ['chess.com', 'Lichess', 'FIDE'] as const

type Start = 'declared' | '400' | '800' | '1200' | '1600'
const START_OPTIONS: { value: Start; label: string }[] = [
  { value: 'declared', label: 'self-declared tier (400, 800, 1200, 1600)' },
  { value: '400', label: 'all at 400 (newcomer)' },
  { value: '800', label: 'all at 800 (beginner)' },
  { value: '1200', label: 'all at 1200 (intermediate)' },
  { value: '1600', label: 'all at 1600 (advanced)' },
]

type Pairing = 'rating' | 'random'
const PAIRING_OPTIONS: { value: Pairing; label: string }[] = [
  { value: 'rating', label: 'similar rating' },
  { value: 'random', label: 'random opponents' },
]

type View = 'trajectories' | 'settling'
const VIEW_OPTIONS: { value: View; label: string }[] = [
  { value: 'trajectories', label: 'Rating trajectories & scale offsets' },
  { value: 'settling', label: 'Provisional RD decay & settling times' },
]

const EDGES = Array.from({ length: 31 }, (_, i) => i * 100)
/** Finite ratings, with the few outside the 0–3000 bins put in the end bins. */
const inBins = (values: ArrayLike<number>) =>
  Array.from(values)
    .filter(Number.isFinite)
    .map((v) => Math.min(EDGES[EDGES.length - 1] - 1e-9, Math.max(0, v)))

const column = (a: ArrayLike<number>, players: number, p: number, rows: number) =>
  Array.from({ length: rows }, (_, r) => a[r * players + p])

const quantile = (sorted: number[], q: number) =>
  sorted.length ? sorted[Math.min(sorted.length - 1, Math.floor(q * sorted.length))] : NaN

/** A click on the chart, in data coordinates: picks the nearest point. */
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

export function ChessSitesExplorer() {
  const tk = useTokens()
  const [view, setView] = useState<View>('trajectories')
  const players = 250
  const days = 120
  const perDay = 2
  const [spread, setSpread] = useState(350)
  const [matchmaking, setMatchmaking] = useState<Pairing>('rating')
  const [start, setStart] = useState<Start>('declared')
  const [cDrift, setCDrift] = useState(18)
  const [pinned, setPinned] = useState<number | null>(null)
  const [tolerance, setTolerance] = useState(50)
  const [hold, setHold] = useState(10)

  // Simulation: fixed seed 1 for reproducible comparison
  const sim = useMemo(() => {
    const seed = 1
    const pop = ratingPopulation(seed, { players, rounds: days, gamesPerRound: perDay, spread, matchmaking })
    const relative = pop.skills.subarray(0, players)
    const starts = start === 'declared' ? chessComStarts(relative, declaredNoise(seed, players)) : Number(start)
    const traces: RatingTrace[] = [
      rateStream(pop, { ...chessComSpec(starts), c: cDrift }),
      rateStream(pop, lichessSpec()),
      rateStream(pop, fideSpec()),
    ]
    return { pop, relative, traces }
  }, [players, days, perDay, spread, matchmaking, start, cDrift])

  const { pop, relative, traces } = sim
  const P = pop.players
  const rows = pop.rounds.length + 1

  // The simulation day is the player's frame; every new simulation opens on day 0.
  const pb = usePlayback(rows, { fps: 60 })
  const { pause, seek } = pb
  useEffect(() => {
    pause()
    seek(0)
  }, [sim, pause, seek])
  const effectiveDay = Math.min(pb.frame, rows - 1)

  const medianPlayer = useMemo(() => {
    const order = Array.from({ length: P }, (_, p) => p).sort((a, b) => relative[a] - relative[b])
    return order[Math.floor(P / 2)]
  }, [relative, P])

  const focus = pinned !== null && pinned < P ? pinned : medianPlayer

  const now = useMemo(
    () => traces.map((t: RatingTrace) => t.mean.subarray(effectiveDay * P, (effectiveDay + 1) * P)),
    [traces, effectiveDay, P],
  )
  const maps = useMemo(() => [ratingScaleMap(now[0], now[1]), ratingScaleMap(now[0], now[2])], [now])
  const truthMaps = useMemo(() => now.map((r) => ratingScaleMap(relative, r)), [now, relative])

  const series = useMemo(
    () =>
      traces.map((t) => ({
        x: column(t.played, P, focus, rows),
        mean: column(t.mean, P, focus, rows),
        sd: column(t.sd, P, focus, rows),
      })),
    [traces, P, focus, rows],
  )

  const played = traces[0].played[effectiveDay * P + focus]

  // Settling statistics
  const sortedSettle = useMemo(
    () =>
      traces.map((t) => {
        const settled = settledRatings(t)
        return Array.from(
          Float64Array.from({ length: P }, (_, p) => settlingGames(t, p, { tolerance, hold, settled }))
            .filter(Number.isFinite)
            .sort(),
        )
      }),
    [traces, P, tolerance, hold],
  )

  // Rating deviations over days
  const rd = useMemo(
    () =>
      traces.slice(0, 2).map((t) => {
        const q = (r: number, f: number) => {
          const v = Array.from(t.sd.subarray(r * P, (r + 1) * P)).sort((a, b) => a - b)
          return v[Math.min(P - 1, Math.floor(f * P))]
        }
        return {
          x: Array.from({ length: rows }, (_, r) => r * perDay),
          median: Array.from({ length: rows }, (_, r) => q(r, 0.5)),
          low: Array.from({ length: rows }, (_, r) => q(r, 0.1)),
          high: Array.from({ length: rows }, (_, r) => q(r, 0.9)),
        }
      }),
    [traces, P, rows, perDay],
  )

  const provisionalReached = useMemo(() => {
    const atIdx = rd[1].median.findIndex((v) => v <= LICHESS_PROVISIONAL_RD)
    return atIdx < 0 ? NaN : atIdx * perDay
  }, [rd, perDay])

  const maxGames = (rows - 1) * perDay
  const binWidth = Math.max(1, Math.ceil(maxGames / 25))
  const settleEdges = useMemo(
    () => Array.from({ length: Math.ceil(maxGames / binWidth) + 2 }, (_, i) => i * binWidth),
    [maxGames, binWidth],
  )
  const settleTop = useMemo(
    () =>
      Math.max(
        0,
        ...sortedSettle.map((s) => (s.length ? Math.max(...toFlat(binCounts(s, { bins: settleEdges }).counts)) : 0)),
      ),
    [sortedSettle, settleEdges],
  )
  const settleRange = useHeldRange(zeroRange([0, settleTop]), `${P}/${tolerance}/${hold}`)

  const slots = useMemo(() => [tk.tab0, tk.tab1, tk.tab2], [tk])

  const buildTrajectory = useCallback(
    (fig: Figure) => {
      const bands: Band[] = series.flatMap((s, i) =>
        Number.isFinite(s.sd[0])
          ? [
              {
                // The band shares its curve's name, so the two make one legend entry.
                name: SHORT[i],
                x: s.x,
                lower: s.mean.map((v, r) => v - 2 * s.sd[r]),
                upper: s.mean.map((v, r) => v + 2 * s.sd[r]),
                colour: slots[i],
                opacity: 0.12,
              },
            ]
          : [],
      )
      return cartesian(
        [band(bands), lines(series.map((s, i): Curve => ({ name: SHORT[i], x: s.x, y: s.mean, colour: slots[i] })))],
        {
          figure: fig,
          title: `player ${focus}, $\\pm 2$ RD`,
          x: { label: 'games played', limits: [0, maxGames] },
          y: { label: 'rating', limits: [200, 2800] },
        },
      )
    },
    [series, slots, focus, maxGames],
  )

  /** The tallest bar on this day: on day 0 every Lichess newcomer sits at 1500, one bar of the whole pool. */
  const peak = useMemo(() => {
    let top = 0
    for (const r of now) {
      const counts = new Array<number>(EDGES.length - 1).fill(0)
      for (const v of inBins(r)) {
        const j = Math.floor(v / 100)
        if (j >= 0 && j < counts.length) counts[j] += 1
      }
      top = Math.max(top, ...counts)
    }
    return Math.ceil(top * 1.05)
  }, [now])

  const buildDistribution = useCallback(
    (fig: Figure) =>
      cartesian(
        now.map((r, i) => histogram(inBins(r), { bins: EDGES, name: SHORT[i], colour: slots[i], opacity: 0.4 })),
        {
          figure: fig,
          title: `ratings on day ${effectiveDay}`,
          x: { label: 'rating', limits: [200, 2800] },
          y: { label: 'players', limits: [0, Math.max(5, Math.ceil(P / 4.5), peak)] },
        },
      ),
    [now, slots, effectiveDay, P, peak],
  )

  const buildCompare = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name: '$y = x$',
              x: [200, 2800],
              y: [200, 2800],
              colour: tk.muted,
              dash: 'dashed',
              width: 1,
            },
          ]),
          points(
            [
              { name: SHORT[1], x: Array.from(now[0]), y: Array.from(now[1]), colour: tk.tab1, size: 4 },
              {
                name: SHORT[2],
                x: Array.from(now[0]).filter((_, p) => Number.isFinite(now[2][p])),
                y: Array.from(now[2]).filter(Number.isFinite),
                colour: tk.tab2,
                size: 4,
              },
            ].filter((set) => set.x.length > 0),
          ),
          lines(
            [
              {
                name: SHORT[1],
                x: [200, 2800],
                y: [maps[0].intercept + 200 * maps[0].slope, maps[0].intercept + 2800 * maps[0].slope],
                colour: tk.tab1,
                width: 1,
              },
              {
                name: SHORT[2],
                x: [200, 2800],
                y: [maps[1].intercept + 200 * maps[1].slope, maps[1].intercept + 2800 * maps[1].slope],
                colour: tk.tab2,
                width: 1,
              },
            ].filter((line) => line.y.every(Number.isFinite)),
          ),
          points([
            {
              name: `player ${focus}`,
              x: [now[1][focus], now[2][focus]].flatMap((v) => (Number.isFinite(v) ? [now[0][focus]] : [])),
              y: [now[1][focus], now[2][focus]].filter(Number.isFinite),
              colour: tk.fg,
              symbol: 'diamond',
              size: 10,
            },
          ]),
        ],
        {
          figure: fig,
          title: 'against chess.com',
          x: { label: 'chess.com rating (Glicko-1)', limits: [200, 2800] },
          y: { label: 'Lichess / FIDE rating', limits: [200, 2800] },
        },
      ),
    [now, maps, focus, tk],
  )

  const buildRd = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          band(
            rd.map((s, i) => ({
              name: `${SITES[i]} (10th–90th %)`,
              x: s.x,
              lower: s.low,
              upper: s.high,
              colour: slots[i],
              opacity: 0.14,
            })),
          ),
          lines([
            ...rd.map((s, i): Curve => ({ name: `${SITES[i]} median`, x: s.x, y: s.median, colour: slots[i] })),
            {
              name: 'Lichess provisional (RD 110)',
              x: [0, maxGames],
              y: [110, 110],
              colour: tk.muted,
              dash: 'dashed',
              width: 1,
            },
            {
              name: 'Lichess established (RD 75)',
              x: [0, maxGames],
              y: [75, 75],
              colour: tk.muted,
              dash: 'dashed',
              width: 1,
            },
          ]),
        ],
        {
          figure: fig,
          title: 'rating deviation RD shrinking over games',
          x: { label: 'games played', limits: [0, maxGames] },
          y: { label: 'rating deviation RD (points)', limits: [0, 520] },
        },
      ),
    [rd, slots, maxGames, tk],
  )

  const buildSettle = useCallback(
    (fig: Figure) =>
      cartesian(
        sortedSettle.flatMap((s, i) =>
          s.length ? [histogram(s, { bins: settleEdges, name: SITES[i], colour: slots[i], opacity: 0.4 })] : [],
        ),
        {
          figure: fig,
          title: `games to settle within $\\pm ${tolerance}$ points`,
          x: { label: 'games played', limits: [0, maxGames] },
          y: { label: 'players', limits: settleRange },
        },
      ),
    [sortedSettle, settleEdges, slots, tolerance, maxGames, settleRange],
  )

  const pickNearest = ([x, y]: [number, number]) => {
    let best = -1
    let bestD = Infinity
    for (let p = 0; p < P; p++) {
      for (const other of [now[1], now[2]]) {
        const d = (now[0][p] - x) ** 2 + (other[p] - y) ** 2
        if (d < bestD) {
          bestD = d
          best = p
        }
      }
    }
    if (best >= 0 && bestD < 180 ** 2) {
      setPinned((prev) => (prev === best ? null : best))
    } else {
      setPinned(null)
    }
  }

  const readoutGroups =
    view === 'trajectories'
      ? [
          {
            title: `player ${focus}${pinned !== null ? ' (pinned)' : ' (median skill)'}, day ${effectiveDay}`,
            items: [
              { label: 'true skill − pool mean', value: fmt(relative[focus]) },
              { label: 'games played', value: String(played) },
              ...SITES.map((name, i) => ({
                label: Number.isFinite(traces[i].sd[0]) ? `${name} ± 2 RD` : name,
                value: `${fmt(now[i][focus], 4)}${
                  Number.isFinite(traces[i].sd[effectiveDay * P + focus])
                    ? ` ± ${fmt(2 * traces[i].sd[effectiveDay * P + focus], 2)}`
                    : ''
                }`,
              })),
            ],
          },
          {
            title: `pool conversion on day ${effectiveDay}`,
            items: [
              { label: 'Lichess − chess.com', value: `${fmt(maps[0].offset, 3)} ± ${fmt(maps[0].spread, 2)}` },
              { label: 'FIDE − chess.com', value: `${fmt(maps[1].offset, 3)} ± ${fmt(maps[1].spread, 2)}` },
              {
                label: 'chess.com fit',
                value: `a ${fmt(truthMaps[0].intercept, 4)}, b ${fmt(Math.abs(truthMaps[0].slope) < 1e-9 ? 0 : truthMaps[0].slope, 2)}`,
              },
              {
                label: 'Lichess fit',
                value: `a ${fmt(truthMaps[1].intercept, 4)}, b ${fmt(Math.abs(truthMaps[1].slope) < 1e-9 ? 0 : truthMaps[1].slope, 2)}`,
              },
            ],
          },
        ]
      : [
          {
            title: 'games to settle (median, 90th percentile)',
            items: SITES.map((name, i) => ({
              label: name,
              value: `${fmt(quantile(sortedSettle[i], 0.5))}, ${fmt(quantile(sortedSettle[i], 0.9))} (${
                sortedSettle[i].length
              }/${P} settled)`,
            })),
          },
          {
            title: 'uncertainty decay & thresholds',
            items: [
              { label: 'Lichess: median RD ≤ 110 at', value: `${fmt(provisionalReached)} games` },
              { label: 'chess.com median RD at end', value: fmt(rd[0].median[rows - 1]) },
              { label: 'Lichess median RD at end', value: fmt(rd[1].median[rows - 1]) },
            ],
          },
        ]

  return (
    <FigureFrame
      readouts={[...readoutGroups.flatMap((g) => g.items.map((r) => ({ ...r, group: g.title })))]}
      width="fill"
      height="auto"
      title="Chess ratings on three systems: Glicko-1, Glicko-2, and FIDE Elo"
      purpose="Compares how chess.com (Glicko-1), Lichess (Glicko-2), and FIDE (Elo) rate the same pool of players playing identical games, highlighting how initial uncertainty, volatility, and drift scale and offset the resulting ratings."
      playback={view === 'trajectories' ? pb : undefined}
      controls={
        <div className="flex w-full flex-col gap-3">
          <ControlPanel title="Mode & view" columns={3} collapsible={false}>
            <Select label="Explorer perspective" value={view} onChange={setView} options={VIEW_OPTIONS} />
            <Select label="chess.com initial rating" value={start} onChange={setStart} options={START_OPTIONS} />
            <Select label="Matchmaking" value={matchmaking} onChange={setMatchmaking} options={PAIRING_OPTIONS} />
          </ControlPanel>
          <ControlPanel title="Simulation parameters" columns={3} collapsible={false}>
            <NumberField
              label="True skill spread (points)"
              value={spread}
              onChange={setSpread}
              min={150}
              max={550}
              step={25}
              integer
            />
            <NumberField
              label="chess.com drift $c$ per day"
              value={cDrift}
              onChange={setCDrift}
              min={0}
              max={40}
              step={2}
              integer
            />
            {view === 'settling' && (
              <>
                <NumberField
                  label="Settling tolerance ± (points)"
                  value={tolerance}
                  onChange={setTolerance}
                  min={25}
                  max={100}
                  step={5}
                  integer
                />
                <NumberField
                  label="Stability hold (days)"
                  value={hold}
                  onChange={setHold}
                  min={2}
                  max={30}
                  step={2}
                  integer
                />
              </>
            )}
          </ControlPanel>
          {view === 'trajectories' && (
            <div className="w-full">
              <Player controller={pb} stamp={(d) => `day ${d}`} />
            </div>
          )}
        </div>
      }
      caption={
        view === 'trajectories'
          ? `One population of ${players} players with latent skills $\\sim \\mathcal{N}(0, ${spread}^2)$ plays ${perDay} games daily under Bradley–Terry probabilities; chess.com rates them with Glicko-1, Lichess with Glicko-2 and FIDE with Elo. Left: the focal player's rating trajectory with $\\pm 2$ RD credible intervals for Glicko-1 and Glicko-2; FIDE Elo enters after 5 unrated games. Middle: rating distributions across the pool on day ${effectiveDay}. Right: player ratings on Lichess and FIDE plotted against chess.com, with linear calibration lines. Because Lichess anchors newcomers at $1500 \\pm 500$ whereas chess.com uses self-declared starting tiers (average about 1200), ratings remain shifted by about 250–300 points while ranking order is preserved.`
          : `Uncertainty dynamics: Left: rating deviation (RD) decay as games accumulate. Chess.com starts at RD 350 and drifts by $c = ${cDrift}$ per day; Lichess starts at RD 500 and updates volatility $\\tau = 0.75$ across rating periods. The grey dashed lines at RD 110 and RD 75 mark Lichess's provisional and established cutoffs. Right: histogram of games required before each player's rating settles within $\\pm ${tolerance}$ points of its true asymptote for ${hold} consecutive days.`
      }
    >
      {view === 'trajectories' ? (
        <div className="grid gap-4 md:grid-cols-3">
          <ResponsiveChart
            className="min-w-0"
            aspect={240 / 280}
            build={buildTrajectory}
            overlay={
              <DraggableLine
                colour={tk.tab3}
                axis="x"
                value={played}
                min={0}
                max={maxGames}
                label={`day ${effectiveDay}`}
                onChange={(v) => seek(Math.max(0, Math.min(rows - 1, Math.round(v / perDay))))}
              />
            }
          />
          <ResponsiveChart className="min-w-0" aspect={240 / 280} build={buildDistribution} />
          <ResponsiveChart
            className="min-w-0"
            aspect={240 / 280}
            build={buildCompare}
            overlay={<ClickPicker onPick={pickNearest} />}
          />
        </div>
      ) : (
        <div className="grid gap-4 md:grid-cols-2">
          <ResponsiveChart className="min-w-0" aspect={360 / 280} build={buildRd} />
          <ResponsiveChart className="min-w-0" aspect={360 / 280} build={buildSettle} />
        </div>
      )}
      <div className="mt-3"></div>
    </FigureFrame>
  )
}
