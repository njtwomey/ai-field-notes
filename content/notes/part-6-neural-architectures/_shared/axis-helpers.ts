/** Small drawing helpers shared by the neural-architecture figures: palette slots by index. */
import type { Tokens } from 'omai-render/theme'

/** The site palette's categorical slot k (ink past the last slot). */
export const slotColour = (t: Tokens, k: number): string =>
  [t.tab0, t.tab1, t.tab2, t.tab3, t.tab4, t.tab5, t.tab6, t.tab7][k] ?? t.fg
