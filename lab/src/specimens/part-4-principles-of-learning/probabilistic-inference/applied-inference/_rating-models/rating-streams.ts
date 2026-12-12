/**
 * Lab copy of the site's skill-rating/_shared/ratingStreams.ts (the lab may not import the site), composed on
 * omai-engine pgm raters and message-passing trueskillThroughTime.
 *
 * Rating systems run over simulated match streams, for the skill-rating figures: a focal player whose skill follows a
 * path against opponents of known skill, a matchmade population, the raters of the chess sites (chess.com's Glicko-1,
 * Lichess's Glicko-2, FIDE's Elo) and the plain Elo, Glicko, Glicko-2 and TrueSkill filters, the TrueSkill Through Time
 * smoother, and the figures' summaries (tracking metrics, settling times, scale maps). Every rating update is an
 * omai-engine call (`eloUpdate`, `glickoUpdate`, `glickoInflate`, `glicko2Update`, `trueskillUpdate`,
 * `trueskillThroughTime`); this module holds the sites' rules around them and the simulators whose truths the
 * captions state.
 */
import { trueskillThroughTime } from 'omai-engine/message-passing'
import { ndtri } from 'omai-engine/numerics/special'
import { polyfit } from 'omai-engine/numerics/polynomial'
import { eloExpected, glicko2Update, glickoInflate, glickoUpdate, trueskillUpdate } from 'omai-engine/pgm'
import { Generator, keyFromPath } from 'omai-engine/random'
import { item, toFlat } from 'omai-engine/tensor'

/** Points per unit of logistic log-odds on the Elo scale. */
export const ELO_SCALE = 400 / Math.LN10
/** Thurstone's performance noise β on the Elo scale whose Gaussian curve matches Elo's logistic one at the centre. */
export const THURSTONE_BETA = 1600 / Math.sqrt(2 * Math.PI) / (Math.SQRT2 * Math.LN10)
/** Lichess shows a rating as provisional while its deviation is above this. */
export const LICHESS_PROVISIONAL_RD = 110

/** One game: player a's score against b (1 a win, ½ a draw, 0 a loss). */
export interface RatedResult {
  readonly a: number
  readonly b: number
  readonly score: number
}

/** Games round by round (a round is a rating period; a round may have no games). */
export interface RatingStream {
  readonly players: number
  readonly rounds: readonly (readonly RatedResult[])[]
}

/** Every player's estimate after each round, row-major [(rounds + 1) × players] (row 0 the start). */
export interface RatingTrace {
  readonly name: string
  readonly players: number
  readonly rounds: number
  readonly mean: Float64Array
  /** The deviation; NaN for a system without one (Elo). */
  readonly sd: Float64Array
  /** Games each player has played by each row. */
  readonly played: Int32Array
}

const draws =
  (tag: string, seed: number) =>
  (...path: (string | number)[]) =>
    new Generator(keyFromPath(0, tag, seed, ...path))

/** Elo's (Bradley–Terry) expected score for a skill difference d in Elo points. */
const winProbability = (d: number) => eloExpected(d, 0)

/** A's score for one game with expected score p, from one uniform u (no draws). */
const play = (p: number, u: number) => (u < p ? 1 : 0)

/** How a skill moves over the rounds. */
export type SkillPath =
  | { readonly kind: 'step'; readonly at: number; readonly size: number }
  | { readonly kind: 'drift'; readonly from: number; readonly perRound: number }
  | { readonly kind: 'random-walk'; readonly sd: number }
  | { readonly kind: 'constant' }

/**
 * A skill in each of `rounds` rounds from `start`: constant; a step of `size` from round `at` on; a drift of
 * `perRound` a round after round `from`; or a Gaussian random walk v_r = v_(r−1) + σ z_r.
 */
export function skillPath(steps: () => number[], start: number, rounds: number, path: SkillPath): Float64Array {
  const out = new Float64Array(rounds)
  const z = path.kind === 'random-walk' ? steps() : null
  let v = start
  for (let r = 0; r < rounds; r++) {
    if (path.kind === 'step') v = start + (r >= path.at ? path.size : 0)
    else if (path.kind === 'drift') v = start + Math.max(0, r - path.from) * path.perRound
    else if (path.kind === 'random-walk' && r > 0 && z) v += path.sd * z[r]
    out[r] = v
  }
  return out
}

/** A focal player's games against opponents of known skill. */
export interface FocalStream extends RatingStream {
  /** The opponents' known skills (NaN for the focal player 0). */
  readonly fixed: Float64Array
  /** The focal player's true skill at each game. */
  readonly truth: Float64Array
  /** The round of each game. */
  readonly gameRound: Int32Array
}

/**
 * One focal player (player 0) whose skill follows `path` (indexed by game), one game a round against an opponent from a
 * pool of known skill: `close` opponents are spread evenly over the focal skill's range widened by 2 × window on each
 * side, and each game takes the member nearest the focal skill plus N(0, window²); a `field` is spread as
 * N(start, window²) and each game takes a member at random. A `pause` inserts rounds without games before game
 * `pause.at`. Outcomes are Bradley–Terry.
 */
export function focalPlayerStream(
  seed: number,
  options: {
    readonly games?: number
    readonly start?: number
    readonly path?: SkillPath
    readonly opponents?: 'close' | 'field'
    readonly window?: number
    readonly pool?: number
    readonly pause?: { readonly at: number; readonly rounds: number }
  } = {},
): FocalStream {
  const { games = 300, start = 1500, opponents = 'close', window = 150, pool = 80 } = options
  const path = options.path ?? { kind: 'step', at: 150, size: 200 }
  const g = draws('focal-player', seed)
  const truth = skillPath(() => toFlat(g('path').normal([games])), start, games, path)
  const players = pool + 1
  const fixed = new Float64Array(players)
  fixed[0] = NaN
  let lo = Infinity
  let hi = -Infinity
  for (const v of truth) {
    lo = Math.min(lo, v)
    hi = Math.max(hi, v)
  }
  const spread = toFlat(g('pool').normal([pool]))
  for (let k = 0; k < pool; k++)
    fixed[k + 1] =
      opponents === 'close' ? lo - 2 * window + ((hi - lo + 4 * window) * (k + 0.5)) / pool : start + window * spread[k]
  const z = toFlat(g('opponents').normal([games]))
  const pick = toFlat(g('pick').uniform([games]))
  const u = toFlat(g('outcomes').uniform([games]))
  const rounds: RatedResult[][] = []
  const gameRound = new Int32Array(games)
  for (let k = 0; k < games; k++) {
    if (options.pause && k === options.pause.at) for (let e = 0; e < options.pause.rounds; e++) rounds.push([])
    let b = 1 + Math.min(pool - 1, Math.floor(pick[k] * pool))
    if (opponents === 'close') {
      const target = truth[k] + window * z[k]
      for (let m = 1; m <= pool; m++) if (Math.abs(fixed[m] - target) < Math.abs(fixed[b] - target)) b = m
    }
    gameRound[k] = rounds.length
    rounds.push([{ a: 0, b, score: play(winProbability(truth[k] - fixed[b]), u[k]) }])
  }
  return { players, rounds, fixed, truth, gameRound }
}

/** A matchmade population with known skills. */
export interface Population extends RatingStream {
  /** True skills, row-major [rounds × players]. */
  readonly skills: Float64Array
}

/**
 * A population with skills N(mean, spread²) (constant), paired every slot of every round: by Elo rating plus
 * N(0, window²) noise (`rating`, the pool's own running Elo with K = 32) or at random. With an odd count one player
 * sits out a slot; colours alternate by slot. Outcomes are Bradley–Terry from the true skills.
 */
export function ratingPopulation(
  seed: number,
  options: {
    readonly players?: number
    readonly rounds?: number
    readonly gamesPerRound?: number
    readonly mean?: number
    readonly spread?: number
    readonly matchmaking?: 'rating' | 'random'
    readonly window?: number
  } = {},
): Population {
  const { players = 200, rounds = 60, gamesPerRound = 2, mean = 0, spread = 350, matchmaking = 'rating' } = options
  const window = options.window ?? 100
  const g = draws('rating-population', seed)
  const start = toFlat(g('skills').normal([players]))
  const skills = new Float64Array(rounds * players)
  for (let p = 0; p < players; p++) for (let r = 0; r < rounds; r++) skills[r * players + p] = mean + spread * start[p]
  const out: RatedResult[][] = []
  const elo = new Float64Array(players).fill(1500)
  for (let r = 0; r < rounds; r++) {
    const games: RatedResult[] = []
    for (let slot = 0; slot < gamesPerRound; slot++) {
      const order = Array.from({ length: players }, (_, p) => p)
      const sortKey =
        matchmaking === 'random'
          ? toFlat(g('round', r, slot, 'shuffle').uniform([players]))
          : (() => {
              const noise = toFlat(g('round', r, slot, 'pairing').normal([players]))
              return order.map((p) => elo[p] + window * noise[p])
            })()
      order.sort((i, j) => sortKey[i] - sortKey[j])
      const u = toFlat(g('round', r, slot, 'outcomes').uniform([players]))
      for (let k = 0; k + 1 < players; k += 2) {
        const [a, b] = slot % 2 === 0 ? [order[k], order[k + 1]] : [order[k + 1], order[k]]
        const score = play(winProbability(skills[r * players + a] - skills[r * players + b]), u[k])
        games.push({ a, b, score })
        ;[elo[a], elo[b]] = [...eloUpdate32(elo[a], elo[b], score)]
      }
    }
    out.push(games)
  }
  return { players, rounds: out, skills }
}

const eloUpdate32 = (ra: number, rb: number, score: number): [number, number] => {
  const d = 32 * (score - eloExpected(ra, rb))
  return [ra + d, rb - d]
}

/** A rating system and its settings. */
export type RaterSpec =
  | { readonly kind: 'elo'; readonly k?: number; readonly initial?: number; readonly floor?: number }
  | {
      readonly kind: 'fide'
      readonly entryGames?: number
      readonly placeholder?: number
      readonly newcomerGames?: number
    }
  | {
      readonly kind: 'glicko'
      readonly initial?: number | ArrayLike<number>
      readonly deviation?: number
      readonly c?: number
      readonly minDeviation?: number
      readonly floor?: number
    }
  | {
      readonly kind: 'glicko2'
      readonly initial?: number
      readonly deviation?: number
      readonly volatility?: number
      readonly tau?: number
      readonly periodsPerRound?: number
      readonly minDeviation?: number
      readonly maxVolatility?: number
      readonly floor?: number
    }
  | {
      readonly kind: 'trueskill'
      readonly initial?: number
      readonly deviation?: number
      readonly beta?: number
      readonly tau?: number
      readonly drawProbability?: number
    }

const RATER_NAMES = { elo: 'Elo', fide: 'FIDE Elo', glicko: 'Glicko', glicko2: 'Glicko-2', trueskill: 'TrueSkill' }

interface Rater {
  readonly name: string
  game(result: RatedResult, round: number): void
  estimate(p: number): { mean: number; sd: number }
}

const startOf = (s: number | ArrayLike<number>, p: number) => (typeof s === 'number' ? s : s[p])

/** FIDE's rating difference for a score fraction p of an unrated player's first games: √2 · 200 · Φ⁻¹(p), in ±800. */
export function fideDp(p: number): number {
  return Math.max(-800, Math.min(800, Math.SQRT2 * 200 * item(ndtri(Math.min(1, Math.max(0, p))))))
}

/**
 * A rating system over `players`, each game rated on its own in order. Players with a finite `fixed` skill are known
 * and never rated. Glicko's deviation grows by c² per round since a player's last game (capped at the start
 * deviation); Glicko-2's by σ² per elapsed period; TrueSkill's variance by τ² per round.
 */
function createRater(spec: RaterSpec, players: number, fixed?: ArrayLike<number>): Rater {
  const isFixed = (p: number) => fixed !== undefined && !Number.isNaN(fixed[p])
  const name = RATER_NAMES[spec.kind]
  const last = new Int32Array(players).fill(-1)
  const elapsed = (p: number, round: number) => {
    const t = round - last[p]
    last[p] = round
    return t
  }
  switch (spec.kind) {
    case 'elo': {
      const { k = 32, initial = 1500, floor = -Infinity } = spec
      const r = Float64Array.from({ length: players }, (_, p) => (isFixed(p) ? fixed![p] : initial))
      return {
        name,
        game: ({ a, b, score }) => {
          const [na, nb] = eloUpdateK(r[a], r[b], score, k)
          if (!isFixed(a)) r[a] = Math.max(floor, na)
          if (!isFixed(b)) r[b] = Math.max(floor, nb)
        },
        estimate: (p) => ({ mean: r[p], sd: isFixed(p) ? 0 : NaN }),
      }
    }
    case 'fide': {
      const { entryGames = 5, placeholder = 1500, newcomerGames = 30 } = spec
      const r = Float64Array.from({ length: players }, (_, p) => (isFixed(p) ? fixed![p] : NaN))
      const games = new Int32Array(players)
      const opponentSum = new Float64Array(players)
      const scoreSum = new Float64Array(players)
      const elite = new Uint8Array(players)
      const seen = (p: number) => (Number.isNaN(r[p]) ? placeholder : r[p])
      // FIDE caps the rating difference at 400 points when computing the expected score.
      const capped = (ra: number, rb: number) => ra + Math.max(-400, Math.min(400, rb - ra))
      const kOf = (p: number) => (games[p] - entryGames < newcomerGames ? 40 : elite[p] ? 10 : 20)
      const rate = (p: number, opponent: number, score: number) => {
        if (isFixed(p)) return
        if (Number.isNaN(r[p])) {
          opponentSum[p] += opponent
          scoreSum[p] += score
          games[p]++
          if (games[p] >= entryGames) {
            // Two notional draws against 1800-rated opponents enter the first rating.
            const ra = (opponentSum[p] + 3600) / (games[p] + 2)
            r[p] = Math.min(2200, Math.round(ra + fideDp((scoreSum[p] + 1) / (games[p] + 2))))
          }
          return
        }
        r[p] = eloUpdateK(r[p], capped(r[p], opponent), score, kOf(p))[0]
        games[p]++
        if (r[p] >= 2400) elite[p] = 1
      }
      return {
        name,
        game: ({ a, b, score }) => {
          const ra = seen(a)
          const rb = seen(b)
          rate(a, rb, score)
          rate(b, ra, 1 - score)
        },
        estimate: (p) => ({ mean: r[p], sd: isFixed(p) ? 0 : NaN }),
      }
    }
    case 'glicko': {
      const { initial = 1500, deviation = 350, c = 15, minDeviation = 0, floor = -Infinity } = spec
      const s = Array.from({ length: players }, (_, p) =>
        isFixed(p) ? { r: fixed![p], rd: 0 } : { r: startOf(initial, p), rd: deviation },
      )
      const grow = (p: number, round: number) => {
        const t = elapsed(p, round)
        if (t > 0 && !isFixed(p)) s[p] = { r: s[p].r, rd: glickoInflate(s[p].rd, c, t, deviation) }
      }
      const clamp = (g: { r: number; rd: number }) => ({ r: Math.max(floor, g.r), rd: Math.max(minDeviation, g.rd) })
      return {
        name,
        game: ({ a, b, score }, round) => {
          grow(a, round)
          grow(b, round)
          const ra = s[a]
          const rb = s[b]
          if (!isFixed(a)) s[a] = clamp(glickoUpdate(ra, [{ opponent: rb, score }]))
          if (!isFixed(b)) s[b] = clamp(glickoUpdate(rb, [{ opponent: ra, score: 1 - score }]))
        },
        estimate: (p) => ({ mean: s[p].r, sd: s[p].rd }),
      }
    }
    case 'glicko2': {
      const {
        initial = 1500,
        deviation = 350,
        volatility = 0.06,
        tau = 0.5,
        periodsPerRound = 1,
        minDeviation = 0,
        maxVolatility = Infinity,
        floor = -Infinity,
      } = spec
      const s = Array.from({ length: players }, (_, p) =>
        isFixed(p)
          ? { r: fixed![p], rd: 0, sigma: volatility }
          : { r: startOf(initial, p), rd: deviation, sigma: volatility },
      )
      const clamp = (g: { r: number; rd: number; sigma: number }) => ({
        r: Math.max(floor, g.r),
        rd: Math.min(deviation, Math.max(minDeviation, g.rd)),
        sigma: Math.min(maxVolatility, g.sigma),
      })
      // glicko2Update adds one period of volatility before the game; for t elapsed periods (fractional, or 0 for a
      // second game in a round) the deviation first moves by (t − 1) periods of the current volatility.
      const period = (g: { r: number; rd: number; sigma: number }, t: number) => {
        const phi2 = (g.rd / GLICKO2_SCALE) ** 2 + (t - 1) * g.sigma ** 2
        return { ...g, rd: Math.sqrt(Math.max(phi2, 1e-12)) * GLICKO2_SCALE }
      }
      return {
        name,
        game: ({ a, b, score }, round) => {
          const ta = elapsed(a, round) * periodsPerRound
          const tb = elapsed(b, round) * periodsPerRound
          const ra = s[a]
          const rb = s[b]
          if (!isFixed(a)) s[a] = clamp(glicko2Update(period(ra, ta), [{ opponent: rb, score }], tau))
          if (!isFixed(b)) s[b] = clamp(glicko2Update(period(rb, tb), [{ opponent: ra, score: 1 - score }], tau))
        },
        estimate: (p) => ({ mean: s[p].r, sd: s[p].rd }),
      }
    }
    case 'trueskill': {
      const { initial = 1500, deviation = 350, beta = THURSTONE_BETA, tau = 10, drawProbability = 0.1 } = spec
      const s = Array.from({ length: players }, (_, p) =>
        isFixed(p) ? { mu: fixed![p], sigma: 0 } : { mu: initial, sigma: deviation },
      )
      const env = { beta, tau: 0, drawProbability }
      return {
        name,
        game: ({ a, b, score }, round) => {
          for (const p of [a, b]) {
            const t = elapsed(p, round)
            if (!isFixed(p)) s[p] = { mu: s[p].mu, sigma: Math.sqrt(s[p].sigma ** 2 + tau * tau * t) }
          }
          if (score === 0.5 && drawProbability === 0) return
          const [w, l] = score >= 0.5 ? [a, b] : [b, a]
          const [[pw], [pl]] = trueskillUpdate([s[w]], [s[l]], score === 0.5, env)
          if (!isFixed(w)) s[w] = pw
          if (!isFixed(l)) s[l] = pl
        },
        estimate: (p) => ({ mean: s[p].mu, sd: s[p].sigma }),
      }
    }
  }
}

const GLICKO2_SCALE = 173.7178

const eloUpdateK = (ra: number, rb: number, score: number, k: number): [number, number] => {
  const d = k * (score - eloExpected(ra, rb))
  return [ra + d, rb - d]
}

/** Games played by every player by every row. */
function playedCounts(stream: RatingStream): Int32Array {
  const { players } = stream
  const R = stream.rounds.length
  const played = new Int32Array((R + 1) * players)
  const count = new Int32Array(players)
  stream.rounds.forEach((games, r) => {
    for (const { a, b } of games) {
      count[a]++
      count[b]++
    }
    played.set(count, (r + 1) * players)
  })
  return played
}

/** Run a rating system over a stream, each game rated in order, every estimate recorded after each round. */
export function rateStream(
  stream: RatingStream,
  spec: RaterSpec,
  options: { readonly fixed?: ArrayLike<number> } = {},
): RatingTrace {
  const { players } = stream
  const R = stream.rounds.length
  const rater = createRater(spec, players, options.fixed)
  const mean = new Float64Array((R + 1) * players)
  const sd = new Float64Array((R + 1) * players)
  const write = (row: number) => {
    for (let p = 0; p < players; p++) {
      const e = rater.estimate(p)
      mean[row * players + p] = e.mean
      sd[row * players + p] = e.sd
    }
  }
  write(0)
  stream.rounds.forEach((games, r) => {
    for (const result of games) rater.game(result, r)
    write(r + 1)
  })
  return { name: rater.name, players, rounds: R, mean, sd, played: playedCounts(stream) }
}

/**
 * TrueSkill Through Time over a stream (omai-engine's `trueskillThroughTime`: EP over every game, skills drifting by
 * τ² a round). A player with a known `fixed` skill is anchored: each of its games gets its own copy of the player with
 * a prior of that skill and a negligible deviation, so it plays no part in the smoothing. Draws are left out when
 * `drawProbability` is 0. Rows of rounds in which a player has no skill variable (no game) are NaN.
 */
export function trueSkillThroughTime(
  stream: RatingStream,
  options: {
    readonly initial?: number
    readonly deviation?: number
    readonly beta?: number
    readonly tau?: number
    readonly drawProbability?: number
    readonly fixed?: ArrayLike<number>
    readonly tolerance?: number
  } = {},
): RatingTrace {
  const { initial = 1500, deviation = 350, beta = THURSTONE_BETA, tau = 10, drawProbability = 0.1, fixed } = options
  const { players } = stream
  const R = stream.rounds.length
  const isFixed = (p: number) => fixed !== undefined && !Number.isNaN(fixed[p])
  const prior: { mean: number; sd: number }[] = Array.from({ length: players }, () => ({
    mean: initial,
    sd: deviation,
  }))
  const anchor = (p: number) => {
    prior.push({ mean: fixed![p], sd: 1e-3 })
    return prior.length - 1
  }
  const matches: { teams: number[]; scores: number[]; time: number }[] = []
  stream.rounds.forEach((games, r) => {
    for (const { a, b, score } of games) {
      if (score === 0.5 && drawProbability === 0) continue
      const pa = isFixed(a) ? anchor(a) : a
      const pb = isFixed(b) ? anchor(b) : b
      matches.push({ teams: [pa, pb], scores: [score, 1 - score], time: r })
    }
  })
  const mean = new Float64Array((R + 1) * players).fill(NaN)
  const sd = new Float64Array((R + 1) * players).fill(NaN)
  for (let p = 0; p < players; p++) {
    mean[p] = isFixed(p) ? fixed![p] : initial
    sd[p] = isFixed(p) ? 0 : deviation
  }
  if (matches.length > 0) {
    const fit = trueskillThroughTime(matches, {
      players: prior.length,
      prior,
      beta,
      gamma: tau,
      drawProbability,
      tol: options.tolerance ?? 1e-3,
    })
    for (const s of fit.skills) {
      if (s.player >= players) continue
      mean[(s.time + 1) * players + s.player] = s.mean
      sd[(s.time + 1) * players + s.player] = s.sd
    }
  }
  return { name: 'TrueSkill Through Time', players, rounds: R, mean, sd, played: playedCounts(stream) }
}

/** How a tracker followed a truth: lag, overshoot and noise after a change, RMSE before and after, and coverage. */
export interface TrackingMetrics {
  /** Games after the change until the estimate covers `level` of the step. */
  readonly lag: number
  readonly overshoot: number
  /** RMS error once settled. */
  readonly noise: number
  readonly rmseBefore: number
  readonly rmseAfter: number
  /** Share of games (after `burnIn`) with the truth inside ±z sd. */
  readonly coverage: number
}

const rms = (e: ArrayLike<number>, from: number, to: number) => {
  let s = 0
  let n = 0
  for (let i = Math.max(0, from); i < to; i++) {
    s += e[i] * e[i]
    n++
  }
  return n ? Math.sqrt(s / n) : NaN
}

/** Tracking metrics of an estimate against a truth, with an optional change point and standard deviations. */
export function trackingMetrics(
  estimate: ArrayLike<number>,
  truth: ArrayLike<number>,
  sd: ArrayLike<number> | null,
  options: { readonly change?: number; readonly level?: number; readonly z?: number; readonly burnIn?: number } = {},
): TrackingMetrics {
  const n = truth.length
  const { change, level = 0.9, z = 1.96, burnIn = 0 } = options
  const error = Float64Array.from({ length: n }, (_, i) => estimate[i] - truth[i])
  const hasChange = change !== undefined && change > 0 && change < n
  let lag = NaN
  let overshoot = NaN
  let noise = NaN
  if (hasChange) {
    const before = truth[change - 1]
    const step = truth[change] - before
    if (step !== 0)
      for (let i = change; i < n; i++)
        if ((estimate[i] - before) / step >= level) {
          lag = i - change + 1
          break
        }
    if (Number.isFinite(lag)) {
      overshoot = 0
      for (let i = change + lag - 1; i < n; i++) overshoot = Math.max(overshoot, Math.sign(step) * error[i])
      noise = rms(error, change + lag, n)
    }
  }
  let coverage = NaN
  if (sd) {
    let inside = 0
    let count = 0
    for (let i = burnIn; i < n; i++) {
      if (!Number.isFinite(sd[i]) || !Number.isFinite(estimate[i])) continue
      count++
      if (Math.abs(error[i]) <= z * sd[i]) inside++
    }
    coverage = count > 0 ? inside / count : NaN
  }
  return {
    lag,
    overshoot,
    noise,
    rmseBefore: hasChange ? rms(error, burnIn, change) : rms(error, burnIn, n),
    rmseAfter: hasChange ? rms(error, change, n) : NaN,
    coverage,
  }
}

/** Each player's mean rating over the last `tail` share of the rows. */
export function settledRatings(trace: RatingTrace, tail = 0.25): Float64Array {
  const rows = trace.rounds + 1
  const P = trace.players
  const from = Math.max(0, Math.floor(rows * (1 - tail)))
  return Float64Array.from({ length: P }, (_, p) => {
    let s = 0
    let n = 0
    for (let r = from; r < rows; r++) {
      const v = trace.mean[r * P + p]
      if (Number.isFinite(v)) {
        s += v
        n++
      }
    }
    return n > 0 ? s / n : NaN
  })
}

/**
 * Games a player had played when the rating entered ±tolerance of its settled value and stayed there for `hold` rows;
 * NaN when it never did.
 */
export function settlingGames(
  trace: RatingTrace,
  player: number,
  options: {
    readonly tolerance?: number
    readonly tail?: number
    readonly hold?: number
    readonly settled?: Float64Array
  } = {},
): number {
  const { tolerance = 50, tail = 0.25, hold = 10 } = options
  const rows = trace.rounds + 1
  const P = trace.players
  const settled = (options.settled ?? settledRatings(trace, tail))[player]
  if (!Number.isFinite(settled)) return NaN
  const inside = (r: number) => Math.abs(trace.mean[r * P + player] - settled) <= tolerance
  for (let r = 0; r < rows; r++) {
    let ok = true
    for (let k = r; k < Math.min(rows, r + hold); k++)
      if (!inside(k)) {
        ok = false
        break
      }
    if (ok) return trace.played[r * P + player]
  }
  return NaN
}

/**
 * The map between two rating scales over the players rated on both: the least-squares line y ≈ intercept + slope x,
 * the mean offset y − x and its spread, and the residual sd of the line.
 */
export function ratingScaleMap(x: ArrayLike<number>, y: ArrayLike<number>) {
  const idx = Array.from({ length: Math.min(x.length, y.length) }, (_, i) => i).filter(
    (i) => Number.isFinite(x[i]) && Number.isFinite(y[i]),
  )
  const n = idx.length
  const xs = idx.map((i) => x[i])
  const ys = idx.map((i) => y[i])
  const mx = xs.reduce((a, v) => a + v, 0) / Math.max(1, n)
  const my = ys.reduce((a, v) => a + v, 0) / Math.max(1, n)
  const spreadX = xs.some((v) => v !== xs[0])
  const [intercept, slope] = n >= 2 && spreadX ? toFlat(polyfit(xs, ys, 1)) : [NaN, NaN]
  let sd = 0
  let rss = 0
  for (let k = 0; k < n; k++) {
    sd += (ys[k] - xs[k] - (my - mx)) ** 2
    rss += (ys[k] - intercept - slope * xs[k]) ** 2
  }
  return {
    slope,
    intercept,
    offset: my - mx,
    spread: Math.sqrt(sd / Math.max(1, n - 1)),
    residualSd: Math.sqrt(rss / Math.max(1, n - 2)),
    n,
  }
}

/** Lichess's Glicko-2: start 1500 ± 500, volatility 0.09 (at most 0.1), τ = 0.75, rating periods of 0.21436 days. */
export function lichessSpec(daysPerRound = 1): Extract<RaterSpec, { kind: 'glicko2' }> {
  return {
    kind: 'glicko2',
    initial: 1500,
    deviation: 500,
    volatility: 0.09,
    maxVolatility: 0.1,
    tau: 0.75,
    periodsPerRound: 0.21436 * daysPerRound,
    minDeviation: 45,
    floor: 400,
  }
}

/** chess.com's Glicko-1: the given start, deviation 350, c = 18 per √day, deviation at least 30, floor 100. */
export function chessComSpec(
  initial: number | ArrayLike<number>,
  daysPerRound = 1,
): Extract<RaterSpec, { kind: 'glicko' }> {
  return { kind: 'glicko', initial, deviation: 350, c: 18 * Math.sqrt(daysPerRound), minDeviation: 30, floor: 100 }
}

export const CHESS_COM_LEVELS = [400, 800, 1200, 1600]

/** chess.com's self-declared starting tiers: the level nearest 1200 + skill + error · noise. */
export function chessComStarts(relativeSkill: ArrayLike<number>, noise: ArrayLike<number>, error = 200): Float64Array {
  return Float64Array.from(relativeSkill, (s, p) => {
    const guess = 1200 + s + error * noise[p]
    let best = CHESS_COM_LEVELS[0]
    for (const level of CHESS_COM_LEVELS) if (Math.abs(level - guess) < Math.abs(best - guess)) best = level
    return best
  })
}

/** FIDE's Elo: unrated until five games, K = 40 for the first 30 rated games, then 20, and 10 once at 2400. */
export function fideSpec(): Extract<RaterSpec, { kind: 'fide' }> {
  return { kind: 'fide', entryGames: 5, placeholder: 1500, newcomerGames: 30 }
}

/** Standard normal draws for a population's declared tiers. */
export function declaredNoise(seed: number, players: number): number[] {
  return toFlat(draws('rating-population', seed)('declared').normal([players]))
}
