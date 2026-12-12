/**
 * Figure helpers shared by the online-convex-optimisation figures: the palette slot of each learner, a hook that keeps
 * the last finished job result on screen, a y range that only grows, and the regret-against-rounds chart that the
 * online gradient descent, AdaGrad, online Newton step and comparison figures share.
 */
import { useState } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import { extentOf, type Figure, niceRange, padRange, type Range, unionRange } from 'omai-render/figure'
import type { Tokens } from 'omai-render/theme'

/** A learner drawn in these figures; each keeps one palette slot everywhere. */
export type LearnerName = 'ogd' | 'adagrad' | 'ons' | 'ftrl' | 'eg' | 'coin' | 'bandit'

/** The site palette colour of a learner (fixed per learner across the sub-chapter). */
export function learnerColour(t: Tokens, name: LearnerName): string {
  const slots: Record<LearnerName, string> = {
    ogd: t.tab0,
    adagrad: t.tab1,
    ons: t.tab2,
    ftrl: t.tab3,
    eg: t.tab4,
    coin: t.tab6,
    bandit: t.tab7,
  }
  return slots[name]
}

/** The last value that was defined, kept while a new one is computed. */
export function useLastResult<R>(result: R | undefined, initial: R): R {
  const [held, setHeld] = useState(initial)
  if (result !== undefined && result !== held) setHeld(result)
  return result ?? held
}

/** A y range that only grows, so curves do not jump while a control is moved. */
export function useHeldRange(fit: Range, reset: unknown = null): Range {
  const [held, setHeld] = useState<{ range: Range; reset: unknown }>({ range: fit, reset })
  const base = held.reset === reset ? held.range : fit
  const next = unionRange([base, fit]) ?? fit
  if (next[0] !== held.range[0] || next[1] !== held.range[1] || held.reset !== reset) setHeld({ range: next, reset })
  return next
}

/** One curve of a regret chart. */
export interface RegretCurve {
  readonly name: string
  readonly regret: readonly number[]
  readonly colour: string
  readonly dash?: 'solid' | 'dashed' | 'dotted'
  readonly width?: number
  readonly opacity?: number
}

/** The rounds 1..T, the x values of a regret curve. */
export function roundsOf(n: number): number[] {
  return Array.from({ length: n }, (_, t) => t + 1)
}

/** A padded, nicely rounded range around the given curves (and zero). */
export function regretRange(curves: readonly (readonly number[])[]): Range {
  return niceRange(padRange(extentOf([0, ...curves.flat().filter(Number.isFinite)]) ?? [0, 1], 0.05))
}

/** Options of {@link regretChart}. */
export interface RegretChartOptions {
  /** Rounds on a log axis, where O(log T) regret is a straight line. */
  readonly logRounds?: boolean
  readonly yLimits: Range
  readonly yLabel?: string
}

/**
 * Cumulative regret against the round t for several learners (and dashed bounds), on one pair of axes.
 *
 * @param fig - The figure from `ResponsiveChart`'s build.
 * @param curves - The curves (each regret[t - 1] at round t).
 * @param options - Log rounds, y limits and label.
 * @returns The chart.
 */
export function regretChart(fig: Figure, curves: readonly RegretCurve[], options: RegretChartOptions) {
  const n = Math.max(1, ...curves.map((c) => c.regret.length))
  const shown = curves.filter((c) => c.regret.length > 0)
  return cartesian(
    shown.length > 0
      ? [
          lines(
            shown.map((c) => ({
              name: c.name,
              x: roundsOf(c.regret.length),
              y: c.regret,
              colour: c.colour,
              width: c.width ?? (c.dash === undefined || c.dash === 'solid' ? 2 : 1.5),
              ...(c.dash === undefined ? {} : { dash: c.dash }),
              ...(c.opacity === undefined ? {} : { opacity: c.opacity }),
            })),
          ),
        ]
      : [],
    {
      figure: fig,
      x: {
        label: 'round t',
        ...(options.logRounds === true
          ? { scale: 'log' as const, limits: [1, n] as Range }
          : { limits: [1, n] as Range }),
      },
      y: { label: options.yLabel ?? 'regret against the best fixed point', limits: options.yLimits },
    },
  )
}
