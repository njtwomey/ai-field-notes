/**
 * Shared data and helpers of the UI-kit pages: an even grid, three Gaussian bumps whose sum is a density on the plane,
 * its gradient and gradient-ascent paths from omai-engine (autodiff and fixed-rate gradient descent on the negative
 * density), and the palette slots of the theme's tokens.
 */
import { grad } from 'omai-engine/autodiff'
import { gradientDescentAlgorithm } from 'omai-engine/optim'
import { add, exp, mul, neg, square, sub, sum, tensor, toFlat, type Value } from 'omai-engine/tensor'
import { iterate } from 'omai-engine/trace'
import { type Range, unionRange } from 'omai-render/figure'
import type { Tokens } from 'omai-render/theme'
import { useState } from 'react'

/** A point on the plane. */
export type Vec2 = [number, number]

/** n evenly spaced values from lo to hi. */
export const grid = (lo: number, hi: number, n: number) =>
  Array.from({ length: n }, (_, i) => lo + ((hi - lo) * i) / (n - 1))

/** Three Gaussian bumps and their weighted sum, a density on the plane. */
export const BUMPS: readonly { at: Vec2; weight: number; width: number }[] = [
  { at: [-1.5, -1], weight: 1, width: 0.9 },
  { at: [1.6, -0.6], weight: 0.8, width: 0.7 },
  { at: [0.2, 1.7], weight: 0.6, width: 1.1 },
]
export const bump = (b: (typeof BUMPS)[number], x: number, y: number) =>
  b.weight * Math.exp(-((x - b.at[0]) ** 2 + (y - b.at[1]) ** 2) / (2 * b.width ** 2))
export const density2 = (x: number, y: number) => BUMPS.reduce((s, b) => s + bump(b, x, y), 0)

/** The negative bump density at a point `[2]`, written with omai tensor ops so autodiff gives its gradient. */
export const negDensity = (p: Value): Value =>
  neg(
    BUMPS.reduce<Value>(
      (s, b) => add(s, mul(b.weight, exp(mul(-1 / (2 * b.width ** 2), sum(square(sub(p, [...b.at]))))))),
      tensor(0),
    ),
  )

const densityGradient = grad(negDensity)

/** The gradient of the bump density at (x, y), by omai-engine's autodiff. */
export function gradient(x: number, y: number): Vec2 {
  const g = toFlat(densityGradient(tensor([x, y])))
  return [-(g[0] ?? 0), -(g[1] ?? 0)]
}

/**
 * Gradient ascent on the bump density from `start`: `steps` fixed-rate steps of omai-engine's gradient descent on the
 * negative density, keeping the start and every `keep`-th point. A generator, so a sliced job can report progress.
 */
export function* ascent(
  start: Vec2,
  rate: number,
  steps: number,
  keep = 1,
): Generator<number, { x: number[]; y: number[] }> {
  const algorithm = gradientDescentAlgorithm(negDensity, [...start], {
    step: 'fixed',
    learningRate: rate,
    gradTol: 0,
    maxIterations: steps,
  })
  const x: number[] = []
  const y: number[] = []
  for (const { t, state } of iterate(algorithm, { seed: 0, maxSteps: steps })) {
    if (t % keep === 0 || t === steps) {
      x.push(state.x[0] ?? Number.NaN)
      y.push(state.x[1] ?? Number.NaN)
    }
    if (t % 500 === 0) yield t / steps
  }
  return { x, y }
}

/** Run {@link ascent} to the end. */
export function ascentPath(start: Vec2, rate: number, steps: number, keep = 1): { x: number[]; y: number[] } {
  const run = ascent(start, rate, steps, keep)
  for (;;) {
    const next = run.next()
    if (next.done === true) return next.value
  }
}

/** Palette slot k of the theme (aifn `slot: k`): the categorical token `tab<k>`. */
export const slot = (t: Tokens, k: number): string =>
  [t.tab0, t.tab1, t.tab2, t.tab3, t.tab4, t.tab5, t.tab6, t.tab7, t.tab8, t.tab9][k] ?? t.fg

/**
 * An axis range that only grows (aifn's `hold: 'union'`): the union of every range fitted so far, so an axis does not
 * jump back while a control moves. A new `key` starts it again.
 */
export function useHeldRange(fit: Range, key = ''): Range {
  const [held, setHeld] = useState({ key, range: fit })
  const next = held.key === key ? (unionRange([held.range, fit]) ?? fit) : fit
  if (held.key !== key || next[0] !== held.range[0] || next[1] !== held.range[1]) setHeld({ key, range: next })
  return next
}
