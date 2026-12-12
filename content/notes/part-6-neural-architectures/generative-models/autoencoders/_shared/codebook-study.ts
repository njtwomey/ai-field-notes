/**
 * Codebook learning with the encoder frozen, for the dead-code figure of the VQ-VAE note: fixed encoder outputs, a
 * codebook moved towards the means of the outputs assigned to it, and optional restarts of unused codes. Assignment,
 * code usage, its perplexity and the quantisation error come from the engine's `vectorQuantise`; the means from one
 * Lloyd iteration of `kmeansCodebook`; the k-means++ start from `kmeansPlusPlus`.
 */
import { kmeansPlusPlus } from 'omai-engine/cluster'
import { vectorQuantise } from 'omai-engine/losses'
import { kmeansCodebook } from 'omai-engine/numerics/spatial'
import { foldIn, Generator, keyFromPath, type Key } from 'omai-engine/random'
import { item, toFlat } from 'omai-engine/tensor'

type Rows = readonly (readonly number[])[]

/**
 * Codebook restart: every code whose usage is at most `threshold` moves onto an encoder output drawn uniformly at
 * random (code j's draw from `foldIn(key, j)`), so that it is chosen again. Stands in for a missing engine function
 * (OMAI_ENGINE_GAPS.md, section autoencoders-2).
 *
 * @param codebook - The codes, K × D.
 * @param usage - Each code's usage (a count or a share of the batch), length K.
 * @param latents - The encoder outputs to draw from, n × D.
 * @param key - The key of the draws.
 * @param options - `threshold`: the usage at or below which a code is dead (default 0).
 * @returns The new codebook and the indices of the restarted codes.
 */
export function restartDeadCodes(
  codebook: Rows,
  usage: ArrayLike<number>,
  latents: Rows,
  key: Key,
  options: { readonly threshold?: number } = {},
): { codebook: number[][]; restarted: number[] } {
  const threshold = options.threshold ?? 0
  const restarted: number[] = []
  const next = codebook.map((e, j) => {
    if ((usage[j] ?? 0) > threshold) return [...e]
    restarted.push(j)
    const pick = item(new Generator(foldIn(key, j)).integers(0, latents.length, []))
    return [...(latents[pick] ?? e)]
  })
  return { codebook: next, restarted }
}

export type CollapseInit = 'random' | 'kmeans++'

/** One step of the codebook trace. */
export interface CollapseStep {
  /** The codes, K × 2. */
  readonly codes: number[][]
  /** The share of the encoder outputs assigned to each code. */
  readonly usage: number[]
  /** Codes with at least one output. */
  readonly used: number
  /** exp of the entropy of the usage. */
  readonly perplexity: number
  /** Mean of ‖z_e − z_q‖² over the outputs. */
  readonly error: number
  /** Codes restarted just before this step. */
  readonly restarted: number[]
}

/**
 * The trace: each step assigns every output to its nearest code and moves each code a fraction `rate` of the way to
 * the mean of its outputs (a damped k-means update, the deterministic version of a step on the codebook loss). A code
 * with no outputs stays put. With `every` > 0, unused codes are restarted every `every` steps.
 *
 * @param outputs - The fixed encoder outputs, n × 2.
 * @param o - Codebook size, start (random normal of standard deviation `spread`, or k-means++ on the outputs), step
 *   size, restart period (0: never), steps and seed.
 * @returns Steps 0, …, `steps`.
 */
export function codebookCollapseTrace(
  outputs: Rows,
  o: {
    readonly k: number
    readonly init: CollapseInit
    readonly spread: number
    readonly rate: number
    readonly every: number
    readonly steps: number
    readonly seed: number
  },
): CollapseStep[] {
  const path = ['vq-vae/collapse', o.seed] as const
  let codes: number[][]
  if (o.init === 'kmeans++') {
    const c = kmeansPlusPlus(outputs, o.k, { key: keyFromPath(0, ...path, 'init'), nLocalTrials: 1 }).centres
    codes = c.map((e) => [e[0] ?? 0, e[1] ?? 0])
  } else {
    const z = new Generator(keyFromPath(0, ...path, 'init')).normal([2 * o.k]).data
    codes = Array.from({ length: o.k }, (_, j) => [o.spread * (z[2 * j] ?? 0), o.spread * (z[2 * j + 1] ?? 0)])
  }
  const out: CollapseStep[] = []
  let restarted: number[] = []
  for (let t = 0; t <= o.steps; t++) {
    const vq = vectorQuantise(outputs, codes)
    const usage = Array.from(toFlat(vq.usage), Number)
    out.push({
      codes,
      usage,
      used: usage.filter((u) => u > 0).length,
      perplexity: item(vq.perplexity),
      // commitmentLoss is the mean over both coordinates; twice it is the mean of ‖z_e − z_q‖².
      error: 2 * item(vq.commitmentLoss),
      restarted,
    })
    if (t === o.steps) break
    // One Lloyd update from the current codes: each code's mean of its outputs, a code with none staying put.
    const means = toFlat(kmeansCodebook(outputs, o.k, { init: codes, maxIterations: 1 }).centroids)
    codes = codes.map((e, j) => [
      (e[0] ?? 0) + o.rate * ((means[2 * j] ?? 0) - (e[0] ?? 0)),
      (e[1] ?? 0) + o.rate * ((means[2 * j + 1] ?? 0) - (e[1] ?? 0)),
    ])
    restarted = []
    if (o.every > 0 && (t + 1) % o.every === 0) {
      const r = restartDeadCodes(codes, usage, outputs, keyFromPath(0, ...path, 'reset', t))
      codes = r.codebook
      restarted = r.restarted
    }
  }
  return out
}
