/** Drawing helpers shared by the online-experimentation figures: palette slots, line styles and a zero-based range. */
import { extentOf, resolveLimits, type Range } from 'omai-render/figure'
import type { Tokens } from 'omai-render/theme'

/** The colour of palette slot k (design/palette.json order), resolved for the current mode. */
export const slotColour = (t: Tokens, k: number): string =>
  [t.tab0, t.tab1, t.tab2, t.tab3, t.tab4, t.tab5, t.tab6, t.tab7][k] ?? t.fg

/** A thin line among many (a path of a simulation). */
export const THIN = { width: 1, opacity: 0.45 } as const

/** A muted reference line. */
export const muted = (t: Tokens) => ({ colour: t.muted, width: 1, opacity: 0.7 }) as const

/**
 * The padded, rounded range of the finite values with zero included, and a zero end kept on the axis (no padding below
 * a baseline of zero): the y range of counts, rates and densities. [0, 1] when nothing is finite.
 */
export const zeroRange = (values: Iterable<number>): Range =>
  resolveLimits({ kind: 'auto', includeZero: true, nice: true, pad: 0.04 }, extentOf(values))
