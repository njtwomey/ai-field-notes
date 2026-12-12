/**
 * Figure helpers shared by the prediction-with-expert-advice figures: the palette slot of each expert and each rule,
 * fixed across the sub-chapter, and a y range that only grows.
 */
import type { Tokens } from 'omai-render/theme'

/** A rule drawn in these figures; each keeps one palette slot in every figure. */
export type RuleName = 'ftl' | 'share' | 'hedge' | 'exp3' | 'majority'

/**
 * The site palette colour of a rule. Experts take slots 0 to 3; randomised weighted majority is Hedge with
 * beta = exp(-eta), so it shares Hedge's slot.
 */
export function ruleColour(t: Tokens, name: RuleName): string {
  const slots: Record<RuleName, string> = { ftl: t.tab4, share: t.tab5, hedge: t.tab6, exp3: t.tab7, majority: t.tab1 }
  return slots[name]
}

/** The colour of expert i (from 0), the palette slots 0 to 3 in turn. */
export function expertColour(t: Tokens, i: number): string {
  return [t.tab0, t.tab1, t.tab2, t.tab3][i % 4] ?? t.fg
}
