/**
 * Matchbox (Stern, Herbrich & Graepel, 2009) for the lab: Bayesian ordinal ratings from user and item features. Each
 * user's K traits are a weighted sum of its features (a one-hot id plus side features), each item's likewise; the
 * latent rating is the inner product of the two trait vectors plus a user and an item bias, with noise β², cut into
 * levels by learned thresholds. Every weight has a Gaussian posterior updated once per rating by assumed-density
 * filtering: the forward pass moment-matches the products, the ordinal-probit step is omai-engine's
 * `truncatedNormalMoments` and the predictive level probabilities use its `ndtr`. omai-engine has no Matchbox (a
 * logged gap), so the messages are composed here; the ratings come from a planted bilinear model with known traits.
 */
import { truncatedNormalMoments } from 'omai-engine/message-passing'
import { ndtr } from 'omai-engine/numerics/special'
import { keyFromPath, normal, permutation, uniform } from 'omai-engine/random'
import { toFlat } from 'omai-engine/tensor'

const flat = (v: Parameters<typeof toFlat>[0]) => Array.from(toFlat(v))

// ── Data ─────────────────────────────────────────────────────────────────────────────────────────────────────────────

export interface MatchboxDataOptions {
  users: number
  items: number
  traits: number
  perUser: number
  /** The share of each trait's variance explained by the side features, 0 to 1. */
  featureShare: number
  /** The sd of the noise on the latent rating. */
  noise: number
  levels?: number
  userSide?: number
  itemSide?: number
}

export interface MatchboxData {
  users: number
  items: number
  levels: number
  userSide: number
  itemSide: number
  /** Side features, row-major `[users][userSide]` and `[items][itemSide]`. */
  userX: number[]
  itemY: number[]
  ratings: { user: number[]; item: number[]; level: number[] }
  /** The planted traits, row-major `[users][K]` and `[items][K]`. */
  userTraits: number[]
  itemTraits: number[]
}

/**
 * Ratings from a planted bilinear model: traits are √share · (side features mapped by a random matrix, scaled by
 * 1/√d) plus √(1 − share) · noise; each user rates `perUser` distinct items (a seeded permutation); the latent rating
 * u·v plus noise is cut into `levels` equal-share levels.
 */
export function matchboxRatings(seed: number, o: MatchboxDataOptions): MatchboxData {
  const { users, items, traits: K, perUser, featureShare, noise, levels = 5, userSide = 3, itemSide = 3 } = o
  const key = (...path: (string | number)[]) => keyFromPath(seed, 'lab/matchbox-ratings', ...path)
  const userX = flat(normal(key('user side'), [users * userSide]))
  const itemY = flat(normal(key('item side'), [items * itemSide]))
  const A = flat(normal(key('A'), [K * userSide]))
  const B = flat(normal(key('B'), [K * itemSide]))
  const eu = flat(normal(key('user noise'), [users * K]))
  const ei = flat(normal(key('item noise'), [items * K]))
  const mix = (side: number[], W: number[], e: number[], n: number, d: number) => {
    const out = new Array<number>(n * K)
    for (let r = 0; r < n; r++)
      for (let k = 0; k < K; k++) {
        let a = 0
        for (let j = 0; j < d; j++) a += W[k * d + j] * side[r * d + j]
        out[r * K + k] = Math.sqrt(featureShare) * (a / Math.sqrt(d)) + Math.sqrt(1 - featureShare) * e[r * K + k]
      }
    return out
  }
  const userTraits = mix(userX, A, eu, users, userSide)
  const itemTraits = mix(itemY, B, ei, items, itemSide)
  const n = users * perUser
  const user: number[] = []
  const item: number[] = []
  const latent: number[] = []
  const eps = flat(normal(key('rating noise'), [n]))
  for (let u = 0; u < users; u++) {
    const order = flat(permutation(key('items of', u), items))
    for (let q = 0; q < perUser; q++) {
      const i = order[q % items]
      let a = 0
      for (let k = 0; k < K; k++) a += userTraits[u * K + k] * itemTraits[i * K + k]
      user.push(u)
      item.push(i)
      latent.push(a + noise * eps[user.length - 1])
    }
  }
  const sorted = [...latent].sort((p, q) => p - q)
  const cuts = Array.from({ length: levels - 1 }, (_, l) => sorted[Math.floor(((l + 1) * n) / levels)])
  const level = latent.map((v) => {
    let l = 0
    while (l < levels - 1 && v > cuts[l]) l++
    return l
  })
  return {
    users,
    items,
    levels,
    userSide,
    itemSide,
    userX,
    itemY,
    ratings: { user, item, level },
    userTraits,
    itemTraits,
  }
}

// ── The model ────────────────────────────────────────────────────────────────────────────────────────────────────────

/** Sparse features: the indices of the non-zero entries and their values. */
interface Features {
  index: number[]
  value: number[]
}
/** Independent Gaussians: a mean and a variance per entry. */
interface Table {
  mean: Float64Array
  variance: Float64Array
}
interface Model {
  traits: number
  levels: number
  beta: number
  userFeatures: number
  itemFeatures: number
  U: Table
  V: Table
  userBias: Table
  itemBias: Table
  thresholds: Table
}
/** A Gaussian in natural parameters: precision and precision × mean. */
interface Natural {
  precision: number
  shift: number
}

const table = (n: number, variance: number, means?: number[]): Table => ({
  mean: means ? Float64Array.from(means) : new Float64Array(n),
  variance: new Float64Array(n).fill(variance),
})
const natural = (mean: number, variance: number): Natural => ({ precision: 1 / variance, shift: mean / variance })
const momentsOf = (g: Natural) => ({ mean: g.shift / g.precision, variance: 1 / g.precision })
const divide = (a: Natural, b: Natural): Natural => ({ precision: a.precision - b.precision, shift: a.shift - b.shift })
const times = (a: Natural, b: Natural): Natural => ({ precision: a.precision + b.precision, shift: a.shift + b.shift })

/** Prior weights N(0, 1), item traits nudged off zero (symmetry breaking 0.1), thresholds spread one apart. */
function initialModel(
  seed: number,
  userFeatures: number,
  itemFeatures: number,
  traits: number,
  levels: number,
  beta: number,
): Model {
  const vMeans = flat(normal(keyFromPath(seed, 'lab/matchbox', 'item traits'), [traits * itemFeatures])).map(
    (e) => 0.1 * e,
  )
  return {
    traits,
    levels,
    beta,
    userFeatures,
    itemFeatures,
    U: table(traits * userFeatures, 1),
    V: table(traits * itemFeatures, 1, vMeans),
    userBias: table(userFeatures, 1),
    itemBias: table(itemFeatures, 1),
    thresholds: table(
      levels - 1,
      0.25,
      Array.from({ length: levels - 1 }, (_, l) => l - (levels - 2) / 2),
    ),
  }
}

/** The mean and variance of a weighted sum of independent Gaussians. */
function sumForward(t: Table, x: Features, offset = 0): [number, number] {
  let m = 0
  let v = 0
  x.index.forEach((i, q) => {
    m += x.value[q] * t.mean[offset + i]
    v += x.value[q] ** 2 * t.variance[offset + i]
  })
  return [m, v]
}

/** Update each summand of a weighted sum from a Gaussian message N(m, v) on the sum (one ADF step). */
function sumBackward(t: Table, x: Features, m: number, v: number, offset = 0) {
  const [sm, sv] = sumForward(t, x, offset)
  const updates = x.index.map((i, q) => {
    const a = x.value[q]
    if (a === 0) return null
    const k = offset + i
    return { k, mean: (m - (sm - a * t.mean[k])) / a, variance: (v + (sv - a * a * t.variance[k])) / (a * a) }
  })
  for (const u of updates) {
    if (!u || !Number.isFinite(u.variance) || u.variance <= 0) continue
    const p = 1 / t.variance[u.k] + 1 / u.variance
    t.mean[u.k] = (t.mean[u.k] / t.variance[u.k] + u.mean / u.variance) / p
    t.variance[u.k] = 1 / p
  }
}

/** The forward pass: traits, their moment-matched products, the biases and the latent rating's mean and variance. */
function forward(m: Model, x: Features, y: Features) {
  const K = m.traits
  const s = Array.from({ length: K }, (_, k) => sumForward(m.U, x, k * m.userFeatures))
  const t = Array.from({ length: K }, (_, k) => sumForward(m.V, y, k * m.itemFeatures))
  const z = s.map(([ms, vs], k): [number, number] => {
    const [mt, vt] = t[k]
    return [ms * mt, vs * vt + ms * ms * vt + mt * mt * vs]
  })
  const bu = sumForward(m.userBias, x)
  const bi = sumForward(m.itemBias, y)
  const mean = z.reduce((a, [q]) => a + q, 0) + bu[0] + bi[0]
  const variance = z.reduce((a, [, q]) => a + q, 0) + bu[1] + bi[1]
  return { s, t, z, bu, bi, mean, variance }
}

const copyTable = (t: Table): Table => ({ mean: Float64Array.from(t.mean), variance: Float64Array.from(t.variance) })

/**
 * One ADF update from an observed level: EP between the latent rating and the two thresholds around the level
 * (the ordinal-probit sites, each a step on latent − threshold), then the message back through the sum, the products
 * and the weighted sums to every weight read.
 */
function update(m: Model, x: Features, y: Features, level: number, iterations = 4): Model {
  const L = m.levels
  const f = forward(m, x, y)
  const thresholds = copyTable(m.thresholds)
  const prior = natural(f.mean, f.variance + m.beta ** 2)
  const sites = [
    { tau: level - 1, sign: 1, active: level > 0, msg: { precision: 0, shift: 0 } },
    { tau: level, sign: -1, active: level < L - 1, msg: { precision: 0, shift: 0 } },
  ].filter((q) => q.active)
  const marginal = () => sites.reduce((g, q) => times(g, q.msg), prior)
  const siteMessage = (q: (typeof sites)[number]) => {
    const cavity = momentsOf(divide(marginal(), q.msg))
    const dm = q.sign * (cavity.mean - thresholds.mean[q.tau])
    const dv = cavity.variance + thresholds.variance[q.tau]
    const tilted = truncatedNormalMoments(dm, dv, 0, Number.POSITIVE_INFINITY)
    return { cavity, toD: momentsOf(divide(natural(tilted.mean, tilted.variance), natural(dm, dv))) }
  }
  for (let it = 0; it < iterations; it++)
    for (const q of sites) {
      const { toD } = siteMessage(q)
      if (!(toD.variance > 0) || !Number.isFinite(toD.variance)) continue
      q.msg = natural(thresholds.mean[q.tau] + q.sign * toD.mean, thresholds.variance[q.tau] + toD.variance)
    }
  for (const q of sites) {
    const { cavity, toD } = siteMessage(q)
    if (!(toD.variance > 0) || !Number.isFinite(toD.variance)) continue
    const mean = cavity.mean - q.sign * toD.mean
    const variance = cavity.variance + toD.variance
    const p = 1 / thresholds.variance[q.tau] + 1 / variance
    thresholds.mean[q.tau] = (thresholds.mean[q.tau] / thresholds.variance[q.tau] + mean / variance) / p
    thresholds.variance[q.tau] = 1 / p
  }
  const up = sites.reduce((g, q) => times(g, q.msg), { precision: 0, shift: 0 })
  const next: Model = {
    ...m,
    U: copyTable(m.U),
    V: copyTable(m.V),
    userBias: copyTable(m.userBias),
    itemBias: copyTable(m.itemBias),
    thresholds,
  }
  if (!(up.precision > 0)) return next
  const M = up.shift / up.precision
  const Vr = 1 / up.precision + m.beta ** 2
  const toSummand = (mean: number, variance: number): [number, number] => [
    M - (f.mean - mean),
    Vr + (f.variance - variance),
  ]
  sumBackward(next.userBias, x, ...toSummand(...f.bu))
  sumBackward(next.itemBias, y, ...toSummand(...f.bi))
  f.z.forEach(([zm, zv], k) => {
    const [mz, vz] = toSummand(zm, zv)
    const [ms, vs] = f.s[k]
    const [mt, vt] = f.t[k]
    const et2 = vt + mt * mt
    const es2 = vs + ms * ms
    sumBackward(next.U, x, (mz * mt) / et2, vz / et2, k * m.userFeatures)
    sumBackward(next.V, y, (mz * ms) / es2, vz / es2, k * m.itemFeatures)
  })
  return next
}

/** The predicted level probabilities of many pairs (one `ndtr` call for all of them). */
function predictMany(m: Model, pairs: readonly [Features, Features][]): number[][] {
  const L = m.levels
  const fs = pairs.map(([x, y]) => forward(m, x, y))
  const args = fs.flatMap((f) =>
    Array.from(
      { length: L - 1 },
      (_, l) => (m.thresholds.mean[l] - f.mean) / Math.sqrt(f.variance + m.beta ** 2 + m.thresholds.variance[l]),
    ),
  )
  const cdf = args.length ? flat(ndtr(args)) : []
  return fs.map((_, q) => {
    const below = (l: number) => (l < 0 ? 0 : l >= L - 1 ? 1 : cdf[q * (L - 1) + l])
    const p = Array.from({ length: L }, (_, l) => Math.max(0, below(l) - below(l - 1)))
    const z = p.reduce((a, b) => a + b, 0)
    return p.map((v) => v / z)
  })
}

const expectedLevel = (p: readonly number[]) => p.reduce((a, v, l) => a + v * l, 0)

// ── The run ──────────────────────────────────────────────────────────────────────────────────────────────────────────

export interface MatchboxRunOptions {
  traits: number
  useFeatures: boolean
  beta: number
  passes: number
  seed: number
  /** The share of users held out entirely (cold start, default 0.1). */
  coldUsers?: number
  /** The share of the other ratings held out (default 0.2). */
  testShare?: number
  checkpoints?: number
}

export interface MatchboxCheckpoint {
  seen: number
  rmse: number
  accuracy: number
  logProbability: number
  coldRmse: number
  /** Posterior mean item traits, row-major `[items][K]`. */
  itemTraits: number[]
  traitVariance: number
  thresholds: number[]
}

export interface MatchboxRun {
  total: number
  levels: number
  traits: number
  itemMeanRmse: number
  coldGlobalRmse: number
  checkpoints: MatchboxCheckpoint[]
  test: { user: number[]; item: number[]; level: number[] }
  /** The final predicted level probabilities of every held-out rating, `[test][levels]`. */
  predictions: number[][]
  trueItemTraits: number[]
}

/**
 * Online Matchbox on planted ratings: 10% of users are held out entirely (cold start) and 20% of the other ratings;
 * the rest are shown once per pass in a seeded order, one ADF update each, with about 30 checkpoints scored on the
 * held-out ratings. Yields the share of updates done.
 */
export function* matchboxRun(data: MatchboxData, o: MatchboxRunOptions): Generator<number, MatchboxRun> {
  const { traits: K, useFeatures, beta, passes, seed, coldUsers = 0.1, testShare = 0.2, checkpoints = 30 } = o
  const key = (...path: (string | number)[]) => keyFromPath(seed, 'lab/matchbox', ...path)
  const { users, items, levels, userSide, itemSide, userX, itemY } = data
  const { user, item, level } = data.ratings
  let model = initialModel(seed, users + userSide, items + itemSide, K, levels, beta)
  const cu = flat(uniform(key('cold'), [users]))
  const tu = flat(uniform(key('test'), [user.length]))
  const train: number[] = []
  const test: number[] = []
  const coldTest: number[] = []
  user.forEach((u, r) => (cu[u] < coldUsers ? coldTest : tu[r] < testShare ? test : train).push(r))
  const features = (id: number, count: number, side: number[], d: number): Features =>
    useFeatures
      ? {
          index: [id, ...Array.from({ length: d }, (_, j) => count + j)],
          value: [1, ...Array.from({ length: d }, (_, j) => side[id * d + j])],
        }
      : { index: [id], value: [1] }
  const xs = Array.from({ length: users }, (_, u) => features(u, users, userX, userSide))
  const ys = Array.from({ length: items }, (_, i) => features(i, items, itemY, itemSide))
  const itemSum = new Float64Array(items)
  const itemCount = new Float64Array(items)
  let globalSum = 0
  for (const r of train) {
    itemSum[item[r]] += level[r]
    itemCount[item[r]]++
    globalSum += level[r]
  }
  const globalMean = globalSum / Math.max(1, train.length)
  const rmseOf = (rows: readonly number[], predict: (r: number, q: number) => number) =>
    Math.sqrt(rows.reduce((a, r, q) => a + (predict(r, q) - level[r]) ** 2, 0) / Math.max(1, rows.length))
  const itemMeanRmse = rmseOf(test, (r) => (itemCount[item[r]] ? itemSum[item[r]] / itemCount[item[r]] : globalMean))
  const coldGlobalRmse = rmseOf(coldTest, () => globalMean)
  const shots: MatchboxCheckpoint[] = []
  let predictions: number[][] = []
  const checkpoint = (seen: number) => {
    predictions = predictMany(
      model,
      test.map((r): [Features, Features] => [xs[user[r]], ys[item[r]]]),
    )
    let se = 0
    let hit = 0
    let lp = 0
    test.forEach((r, q) => {
      const p = predictions[q]
      se += (expectedLevel(p) - level[r]) ** 2
      if (p.indexOf(Math.max(...p)) === level[r]) hit++
      lp += Math.log(Math.max(1e-12, p[level[r]]))
    })
    const cold = predictMany(
      model,
      coldTest.map((r): [Features, Features] => [xs[user[r]], ys[item[r]]]),
    )
    const itemTraits = new Array<number>(items * K)
    let tv = 0
    for (let i = 0; i < items; i++)
      for (let k = 0; k < K; k++) {
        const [mt, vt] = sumForward(model.V, ys[i], k * model.itemFeatures)
        itemTraits[i * K + k] = mt
        tv += vt / (items * K)
      }
    shots.push({
      seen,
      rmse: Math.sqrt(se / Math.max(1, test.length)),
      accuracy: hit / Math.max(1, test.length),
      logProbability: lp / Math.max(1, test.length),
      coldRmse: rmseOf(coldTest, (_, q) => expectedLevel(cold[q])),
      itemTraits,
      traitVariance: tv,
      thresholds: Array.from(model.thresholds.mean),
    })
  }
  const total = train.length * passes
  checkpoint(0)
  const every = Math.max(1, Math.round(total / checkpoints))
  let seen = 0
  for (let pass = 0; pass < passes; pass++) {
    const order = flat(permutation(key('order', pass), train.length))
    for (const q of order) {
      const r = train[q]
      model = update(model, xs[user[r]], ys[item[r]], level[r])
      seen++
      if (seen % every === 0 || seen === total) {
        checkpoint(seen)
        yield seen / total
      }
    }
  }
  return {
    total,
    levels,
    traits: K,
    itemMeanRmse,
    coldGlobalRmse,
    checkpoints: shots,
    test: { user: test.map((r) => user[r]), item: test.map((r) => item[r]), level: test.map((r) => level[r]) },
    predictions,
    trueItemTraits: data.itemTraits,
  }
}
