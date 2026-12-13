import { useCallback, useMemo } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { gamma, keyFromPath } from 'omai-engine/random'
import { ndtr } from 'omai-engine/numerics/special'
import { item, toFlat } from 'omai-engine/tensor'

const DOCS = 10
/** Click probability given examination for each document; document 0 is the best. */
const REL = [0.6, 0.5, 0.42, 0.35, 0.3, 0.25, 0.2, 0.16, 0.12, 0.1]
const RANKER_A = Array.from({ length: DOCS }, (_, i) => i)
const USERS_SAMPLE = 400
const LOGN = Array.from({ length: 61 }, (_, i) => 1.5 + (3.5 * i) / 60)
const Z = 1.959964

/** Ranker B reverses A's top `m` documents: the same documents, worse ordered at the top. */
const rankerB = (m: number) => [...RANKER_A.slice(0, m).reverse(), ...RANKER_A.slice(m)]

/**
 * Every team-draft interleaving of rankings a and b, equally likely. Each round a fair coin decides which team picks
 * first, and each team adds its highest-ranked document not yet in the list. Returns, for each outcome, the team
 * (0 = A, 1 = B) credited with the document at each position.
 */
function teamDraftOutcomes(a: number[], b: number[]): { list: number[]; team: number[] }[] {
  const rounds = Math.ceil(DOCS / 2)
  const out: { list: number[]; team: number[] }[] = []
  for (let mask = 0; mask < 2 ** rounds; mask++) {
    const list: number[] = []
    const team: number[] = []
    const used = new Set<number>()
    for (let round = 0; round < rounds && list.length < DOCS; round++) {
      const order = (mask >> round) & 1 ? [1, 0] : [0, 1]
      for (const t of order) {
        const d = (t === 0 ? a : b).find((x) => !used.has(x))
        if (d === undefined || list.length >= DOCS) continue
        used.add(d)
        list.push(d)
        team.push(t)
      }
    }
    out.push({ list, team })
  }
  return out
}

type Stats = { muA: number; muB: number; varA: number; varB: number; pA: number; pB: number }

/** Draws of a Gamma activity factor with mean 1 and coefficient of variation cv, from a fixed key. */
function activities(cv: number, n: number): number[] {
  if (cv < 1e-3) return new Array<number>(n).fill(1)
  const shape = 1 / (cv * cv)
  return Array.from(toFlat(gamma(keyFromPath(0, 17), [n], shape)), (x) => x / shape)
}

/**
 * Per-session quantities, computed exactly given each user's activity and averaged over a fixed sample of users. A user
 * with activity α clicks the document at rank k with probability min(1, α·π(k)·r), π(k) = k^(−η), independently.
 * A/B: mean and variance of clicks per session. Interleaving: probability that A's documents get more clicks than B's,
 * and the reverse, by exact convolution over positions and enumeration of team-draft coin flips.
 */
function compute(m: number, cv: number, eta: number): Stats {
  const b = rankerB(m)
  const prop = Array.from({ length: DOCS }, (_, k) => (k + 1) ** -eta)
  const outcomes = teamDraftOutcomes(RANKER_A, b)
  const acts = activities(cv, USERS_SAMPLE)
  let muA = 0
  let muB = 0
  let m2A = 0
  let m2B = 0
  let pA = 0
  let pB = 0
  const moments = (ranking: number[], act: number) => {
    let mean = 0
    let v = 0
    ranking.forEach((d, k) => {
      const p = Math.min(1, act * prop[k] * REL[d])
      mean += p
      v += p * (1 - p)
    })
    return { mean, second: v + mean * mean }
  }
  for (const act of acts) {
    const A = moments(RANKER_A, act)
    const B = moments(b, act)
    muA += A.mean
    muB += B.mean
    m2A += A.second
    m2B += B.second
    for (const { list, team } of outcomes) {
      // Distribution of credit = (A clicks) − (B clicks), offset by DOCS.
      let dist = new Array(2 * DOCS + 1).fill(0)
      dist[DOCS] = 1
      list.forEach((d, k) => {
        const p = Math.min(1, act * prop[k] * REL[d])
        const step = team[k] === 0 ? 1 : -1
        const next = new Array(2 * DOCS + 1).fill(0)
        dist.forEach((q, i) => {
          if (!q) return
          next[i] += q * (1 - p)
          next[i + step] += q * p
        })
        dist = next
      })
      const w = 1 / outcomes.length
      dist.forEach((q, i) => {
        if (i > DOCS) pA += w * q
        else if (i < DOCS) pB += w * q
      })
    }
  }
  const n = acts.length
  muA /= n
  muB /= n
  return { muA, muB, varA: m2A / n - muA * muA, varB: m2B / n - muB * muB, pA: pA / n, pB: pB / n }
}

/** Two-sided power of a z-test with standardised effect `effect` per unit and n units. */
const power = (effect: number, n: number) => item(ndtr(Math.abs(effect) * Math.sqrt(n) - Z))

/** Power of an A/B test on clicks per session against team-draft interleaving, as the number of users grows. */
export function InterleavingPower() {
  const t = useTokens()
  const { values, set } = useParams({ swap: 3, cv: 1, eta: 1 })
  const { swap, cv, eta } = values
  const s = useMemo(() => compute(swap, cv, eta), [swap, cv, eta])

  // A/B: N users split evenly; the difference of means has variance (varA + varB)/(N/2).
  const abEffect = (s.muA - s.muB) / Math.sqrt(2 * (s.varA + s.varB))
  // Interleaving: every user is one session; the per-session preference is +1, −1 or 0.
  const m = s.pA - s.pB
  const ilEffect = m / Math.sqrt(Math.max(s.pA + s.pB - m * m, 1e-9))
  const needed = (effect: number) => (effect === 0 ? Infinity : ((Z + 0.841621) / effect) ** 2)
  const nAb = needed(abEffect)
  const nIl = needed(ilEffect)

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name: 'A/B test on clicks per session',
              x: LOGN,
              y: LOGN.map((l) => power(abEffect, 10 ** l)),
              colour: t.tab0,
              width: 2,
            },
            {
              name: 'team-draft interleaving',
              x: LOGN,
              y: LOGN.map((l) => power(ilEffect, 10 ** l)),
              colour: t.tab1,
              width: 2,
            },
          ]),
        ],
        {
          figure: fig,
          x: { label: '$\\log_{10}$ total users', limits: [LOGN[0], LOGN[LOGN.length - 1]] },
          y: { label: 'power', limits: [0, 1] },
        },
      ),
    [abEffect, ilEffect, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="How much traffic each design needs"
      caption="Ranker A orders ten documents by quality; ranker B shows the same documents but reverses the order of the top few. Users differ in how much they click (a Gamma activity factor with the given coefficient of variation) and examine rank $k$ with probability $k^{-\eta}$. The A/B test compares clicks per session between two groups of users; interleaving shows every user one team-draft list and counts whose documents got more clicks. Quantities are computed exactly for a fixed sample of 400 users, and the chart shows each design's power at the 5% level against the total number of users. Heterogeneous users inflate the A/B test's noise, and weak position bias makes clicks per session almost blind to order; interleaving is largely immune to both because each user compares the two rankers directly."
      controls={
        <>
          <NumberField
            label="top documents reversed by B"
            value={swap}
            onChange={(v) => set({ swap: v })}
            min={2}
            max={10}
            step={1}
            integer
            format={(v) => String(v)}
          />
          <NumberField
            label="user heterogeneity (CV)"
            value={cv}
            onChange={(v) => set({ cv: v })}
            min={0}
            max={2}
            step={0.1}
          />
          <NumberField
            label="position bias $\eta$"
            value={eta}
            onChange={(v) => set({ eta: v })}
            min={0.2}
            max={2}
            step={0.1}
          />
        </>
      }
      readouts={[
        { label: 'clicks per session A / B', value: `${formatNumber(s.muA)} / ${formatNumber(s.muB)}` },
        { label: 'interleaving wins A / B', value: `${formatNumber(s.pA)} / ${formatNumber(s.pB)}` },
        { label: 'users for 80% power, A/B', value: Number.isFinite(nAb) ? Math.round(nAb).toLocaleString() : '∞' },
        { label: 'interleaving', value: Number.isFinite(nIl) ? Math.round(nIl).toLocaleString() : '∞' },
        { label: 'ratio', value: Number.isFinite(nAb / nIl) ? `${formatNumber(nAb / nIl)}×` : '–' },
      ]}
    >
      <ResponsiveChart aspect={720 / 280} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}
