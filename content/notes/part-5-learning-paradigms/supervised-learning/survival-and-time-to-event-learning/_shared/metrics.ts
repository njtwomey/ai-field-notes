/**
 * Censoring-aware evaluation of survival predictions for the figures of the survival-learning notes. Harrell's C, Uno's C,
 * the Brier score, the integrated Brier score and the cumulative/dynamic AUC are omai-engine's (`concordanceIndex`,
 * `unoConcordance`, `brierScore`, `integratedBrierScore`, `cumulativeDynamicAuc`); the censoring-free concordance and
 * the comparable pairs a figure draws are composed here.
 */
import { concordanceIndex, cumulativeDynamicAuc, integratedBrierScore, unoConcordance } from 'omai-engine/survival'
import { simulateCohort, trueSurvival } from './cohorts'

/**
 * The concordance a risk score would have with no censoring at all: over pairs of latent event times with
 * T_i < T_j and T_i < tau, the share in which the earlier one has the higher risk. Only a simulation can compute it.
 */
export function latentConcordance(latent: readonly number[], risk: readonly number[], tau: number): number {
  let numerator = 0
  let denominator = 0
  for (let i = 0; i < latent.length; i++) {
    const ti = latent[i] ?? 0
    if (!(ti < tau)) continue
    for (let j = 0; j < latent.length; j++) {
      if (!((latent[j] ?? 0) > ti)) continue
      denominator++
      const a = risk[i] ?? 0
      const b = risk[j] ?? 0
      numerator += a > b ? 1 : a === b ? 0.5 : 0
    }
  }
  return denominator > 0 ? numerator / denominator : Number.NaN
}

/** The pairs (i, j) Harrell's C compares: i has an observed event and j's observed time is later. */
export function comparablePairs(time: readonly number[], event: readonly number[]): [number, number][] {
  const pairs: [number, number][] = []
  for (let i = 0; i < time.length; i++) {
    if (event[i] !== 1) continue
    for (let j = 0; j < time.length; j++) if ((time[j] ?? 0) > (time[i] ?? 0)) pairs.push([i, j])
  }
  return pairs
}

/** The score the evaluation figure judges: it ranks early failures well and late ones badly on the crossing cohort. */
export const earlyRiskScore = (x: readonly number[]) => -1.1 * (x[0] ?? 0) + 0.8 * (x[1] ?? 0)

/** The truncation time of Uno's C and of the censoring-free target in the evaluation figure (years). */
export const TAU = 5

/** Censoring rates (per year) the figure sweeps. */
export const RATES = Array.from({ length: 17 }, (_, k) => 0.025 * k)

/** Horizons of the time-dependent AUC and Brier curves (years). */
export const HORIZONS = Array.from({ length: 16 }, (_, k) => 0.5 + 0.5 * k)

/** A value, or NaN when the engine finds no failures or no survivors at that horizon, or no comparable pairs. */
function guarded(f: () => number): number {
  try {
    return f()
  } catch {
    return Number.NaN
  }
}

/**
 * Harrell's and Uno's C of {@link earlyRiskScore} on one crossing-hazards cohort as the censoring rate rises. The
 * latent event times are the same at every rate (only the censoring times scale), so the censoring-free target is one
 * number.
 */
export function censoringSweep(n: number, seed: number) {
  const rows = RATES.map((rate) => {
    const c = simulateCohort({ n, scenario: 'crossing', censoringRate: rate, seed })
    const score = c.x.map(earlyRiskScore)
    return {
      censored: 1 - c.event.reduce((a, b) => a + b, 0) / n,
      harrell: concordanceIndex(c.time, c.event, score).concordance,
      uno: guarded(() => unoConcordance(c.time, c.event, score, { tau: TAU }).concordance),
    }
  })
  const c0 = simulateCohort({ n, scenario: 'crossing', censoringRate: 0, seed })
  return { rows, target: latentConcordance(c0.latent, c0.x.map(earlyRiskScore), TAU) }
}

/**
 * At one censoring rate: the cumulative/dynamic AUC of {@link earlyRiskScore} at each horizon (omai's
 * `cumulativeDynamicAuc`, inverse-probability weighted) beside the same AUC computed from the latent times, and the
 * integrated Brier score of the true survival curves with censoring and without.
 */
export function horizonCurves(n: number, seed: number, rate: number) {
  const c = simulateCohort({ n, scenario: 'crossing', censoringRate: rate, seed })
  const score = c.x.map(earlyRiskScore)
  const curves = c.x.map((x) => trueSurvival('crossing', x, HORIZONS))
  return {
    auc: HORIZONS.map((h) => guarded(() => cumulativeDynamicAuc(c.time, c.event, score, h))),
    latentAuc: HORIZONS.map((h) => guarded(() => cumulativeDynamicAuc(c.latent, undefined, score, h))),
    ibs: guarded(() => integratedBrierScore(c.time, c.event, curves, HORIZONS)),
    latentIbs: guarded(() => integratedBrierScore(c.latent, undefined, curves, HORIZONS)),
  }
}
