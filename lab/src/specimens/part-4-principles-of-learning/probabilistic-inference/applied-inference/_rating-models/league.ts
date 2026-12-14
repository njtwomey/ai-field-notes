/**
 * A simulated league and the rating systems run over it, composed from omai-engine: games from the `eloGames`
 * dataset (random pairings, Bradley–Terry outcomes on Elo's scale, skills optionally drifting); Elo, Glicko and
 * Glicko-2 from the pgm updates (`eloUpdate`, `glickoInflate` + `glickoUpdate`, `glicko2Update`), with rating
 * periods of a given number of games; Bradley–Terry refitted on the games so far (`fitBradleyTerry`); and the scores
 * (Spearman's ρ from omai stats, the running log loss).
 */
import { generate } from 'omai-engine/data'
import { eloGames } from 'omai-engine/datasets'
import { eloExpected, eloUpdate, fitBradleyTerry, glicko2Update, glickoInflate, glickoUpdate } from 'omai-engine/pgm'
import type { GlickoResult } from 'omai-engine/pgm'
import { keyFromPath } from 'omai-engine/random'
import { spearman } from 'omai-engine/stats'
import { toFlat } from 'omai-engine/tensor'

/** Elo points per unit of log-odds skill. */
export const ELO = 400 / Math.LN10

export interface Result {
  readonly a: number
  readonly b: number
  /** 1 when a won, 0 when b won. */
  readonly score: number
}

export interface League {
  readonly players: number
  readonly results: readonly Result[]
  /** True skills on Elo's scale (1500 + skill), row-major [(games + 1) × players]: row g holds them after g games. */
  readonly truth: Float64Array
}

/**
 * `games` games between `players` players with log-odds skills N(0, spread²), each a random pair, won with the
 * Bradley–Terry probability; with `drift`, every skill takes a Gaussian step of that sd after each game.
 */
export function league(
  seed: number,
  o: { readonly players: number; readonly games: number; readonly spread: number; readonly drift: number },
): League {
  const { data, truth } = generate(eloGames, {
    knobs: { players: o.players, games: o.games, spread: ELO * o.spread, drift: ELO * o.drift, drawWeight: 0 },
    key: keyFromPath(0, 'lab/league', seed),
  })
  const pairs = toFlat(data.participants)
  const ranks = toFlat(data.ranks)
  const results: Result[] = Array.from({ length: o.games }, (_, g) => ({
    a: pairs[2 * g] ?? 0,
    b: pairs[2 * g + 1] ?? 0,
    score: (ranks[2 * g] ?? 0) < (ranks[2 * g + 1] ?? 0) ? 1 : 0,
  }))
  // The skills before each game; after the last game they are those of the last game.
  const paths = (truth.latents?.['skillPaths'] ?? []) as readonly Float64Array[]
  const skills = new Float64Array((o.games + 1) * o.players)
  for (let g = 0; g <= o.games; g++) {
    const row = paths[Math.min(g, o.games - 1)]
    for (let p = 0; p < o.players; p++) skills[g * o.players + p] = 1500 + (row?.[p] ?? 0)
  }
  return { players: o.players, results, truth: skills }
}

export type System = 'elo' | 'glicko' | 'glicko2'

export interface RatingRun {
  /** Ratings, row-major [(games + 1) × players]; inside a rating period a row repeats the period's start. */
  readonly history: Float64Array
  /** Rating deviations in the same layout (null for Elo). */
  readonly deviations: Float64Array | null
  /** The probability each game's first player wins, predicted before the game. */
  readonly predicted: Float64Array
}

/** Glickman's expected score of a against b, with the two deviations combined (Glicko, 1999). */
const Q = Math.LN10 / 400
function glickoExpected(ra: number, rb: number, rd: number): number {
  const g = 1 / Math.sqrt(1 + (3 * Q * Q * rd * rd) / (Math.PI * Math.PI))
  return 1 / (1 + 10 ** ((-g * (ra - rb)) / 400))
}

/**
 * One rating system over the league. Elo updates after every game with its K; Glicko and Glicko-2 update every
 * player once per rating period of `period` games, from the opponents' ratings at the period's start (Glicko-1 first
 * inflates each deviation by c, capped at 350; Glicko-2 grows it by the volatility inside its update, with τ).
 */
export function rate(
  system: System,
  results: readonly Result[],
  o: {
    readonly players: number
    readonly k?: number
    readonly period?: number
    readonly tau?: number
    readonly c?: number
  },
): RatingRun {
  const P = o.players
  const G = results.length
  const history = new Float64Array((G + 1) * P)
  const predicted = new Float64Array(G)
  if (system === 'elo') {
    const r = new Array<number>(P).fill(1500)
    history.fill(1500, 0, P)
    results.forEach(({ a, b, score }, g) => {
      predicted[g] = eloExpected(r[a] ?? 1500, r[b] ?? 1500)
      const [na, nb] = eloUpdate(r[a] ?? 1500, r[b] ?? 1500, score, o.k ?? 24)
      r[a] = na
      r[b] = nb
      history.set(r, (g + 1) * P)
    })
    return { history, deviations: null, predicted }
  }
  const period = Math.max(1, o.period ?? 1)
  const c = o.c ?? 15
  let r = new Array<number>(P).fill(1500)
  let rd = new Array<number>(P).fill(350)
  let sigma = new Array<number>(P).fill(0.06)
  const deviations = new Float64Array((G + 1) * P)
  const write = (row: number) => {
    history.set(r, row * P)
    deviations.set(rd, row * P)
  }
  write(0)
  for (let start = 0; start < G; start += period) {
    const end = Math.min(G, start + period)
    if (system === 'glicko') rd = rd.map((d) => glickoInflate(d, c, 1, 350))
    const games: GlickoResult[][] = Array.from({ length: P }, () => [])
    for (let g = start; g < end; g++) {
      const { a, b, score } = results[g] ?? { a: 0, b: 0, score: 0 }
      const [ra, rb, da, db] = [r[a] ?? 1500, r[b] ?? 1500, rd[a] ?? 350, rd[b] ?? 350]
      predicted[g] = glickoExpected(ra, rb, Math.hypot(da, db))
      games[a]?.push({ opponent: { r: rb, rd: db }, score })
      games[b]?.push({ opponent: { r: ra, rd: da }, score: 1 - score })
      if (g < end - 1) write(g + 1)
    }
    const next = r.map((ri, p) =>
      system === 'glicko'
        ? { ...glickoUpdate({ r: ri, rd: rd[p] ?? 350 }, games[p] ?? []), sigma: sigma[p] ?? 0.06 }
        : glicko2Update({ r: ri, rd: rd[p] ?? 350, sigma: sigma[p] ?? 0.06 }, games[p] ?? [], o.tau ?? 0.5),
    )
    r = next.map((n) => n.r)
    rd = next.map((n) => n.rd)
    sigma = next.map((n) => n.sigma)
    write(end)
  }
  return { history, deviations, predicted }
}

/**
 * Bradley–Terry scored prequentially: refitted (`fitBradleyTerry`) on the games before every `refit`-th game and
 * used to predict the games until the next refit (½ before the first fit). The prior is `priorGames` virtual wins
 * and losses of every player against a reference player of strength 1, which keeps every strength finite; with no
 * prior, a fit in which some player has not both won and lost has no finite maximum and the previous fit is kept.
 * The history holds the strengths on Elo's scale, 1500 + (400 / ln 10) log γ (relative to the reference).
 */
export function prequentialBradleyTerry(
  results: readonly Result[],
  o: { readonly players: number; readonly refit: number; readonly priorGames: number },
): RatingRun {
  const P = o.players
  const G = results.length
  const ref = P
  const prior: [number, number][] = []
  for (let p = 0; p < P; p++) for (let j = 0; j < o.priorGames; j++) prior.push([p, ref], [ref, p])
  let s = new Array<number>(P).fill(0)
  const predicted = new Float64Array(G)
  const history = new Float64Array((G + 1) * P).fill(1500)
  for (let g = 0; g < G; g++) {
    if (g > 0 && g % Math.max(1, o.refit) === 0) {
      const games = results.slice(0, g).map((x): [number, number] => (x.score === 1 ? [x.a, x.b] : [x.b, x.a]))
      try {
        const withPrior = o.priorGames > 0
        const fit = fitBradleyTerry(withPrior ? P + 1 : P, [...games, ...prior], { tol: 1e-6, maxSteps: 500 })
        const base = withPrior ? (fit.theta[ref] ?? 0) : 0
        s = Array.from({ length: P }, (_, p) => (fit.theta[p] ?? 0) - base)
      } catch {
        // No finite maximum yet (a player without a win or a loss): keep the last fit.
      }
    }
    const { a, b } = results[g] ?? { a: 0, b: 0 }
    predicted[g] = 1 / (1 + Math.exp((s[b] ?? 0) - (s[a] ?? 0)))
    for (let p = 0; p < P; p++) history[(g + 1) * P + p] = 1500 + ELO * (s[p] ?? 0)
  }
  return { history, deviations: null, predicted }
}

/** Spearman's ρ between the ratings and the true skills after every game (0 while all ratings are equal). */
export function agreement(history: Float64Array, truth: Float64Array, players: number): Float64Array {
  const rows = Math.min(history.length, truth.length) / players
  return Float64Array.from({ length: rows }, (_, r) => {
    const h = history.subarray(r * players, (r + 1) * players)
    const t = truth.subarray(r * players, (r + 1) * players)
    return h.some((v) => v !== h[0]) ? spearman(h, t).statistic : 0
  })
}

/** The mean log loss of the predictions of games 0 to g, for every g (probabilities clipped to [1e-12, 1 − 1e-12]). */
export function runningLogLoss(results: readonly Result[], predicted: Float64Array): Float64Array {
  let sum = 0
  return Float64Array.from(results, ({ score }, g) => {
    const p = Math.min(1 - 1e-12, Math.max(1e-12, predicted[g] ?? 0.5))
    sum -= score === 1 ? Math.log(p) : Math.log(1 - p)
    return sum / (g + 1)
  })
}
