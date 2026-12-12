import type { Tokens } from 'omai-render/theme'
import { featureStyle } from './features'

/** A palette slot's colour from the tokens. */
export const slotColour = (t: Tokens, k: number): string => [t.tab0, t.tab1, t.tab2, t.tab3, t.tab4][k] ?? t.fg

/**
 * The line style of a diabetes feature on omai-render: its palette slot when highlighted, otherwise muted and thin
 * under one shared name (see `featureStyle`).
 */
export function featureCurveStyle(t: Tokens, name: string) {
  const style = featureStyle(name)
  return 'slot' in style && style.slot !== undefined
    ? { name: style.name, colour: slotColour(t, style.slot) }
    : { name: style.name, colour: t.muted, width: 1, opacity: 0.7 }
}
