/**
 * The font table of the manifold-of-fonts figure, composed from omai-engine's outline fonts (66 font instances, 23
 * capitals in dense correspondence): one vector per font holding every capital's contour samples, x and y alternating,
 * followed by one advance width per capital. omai's outline fonts carry no advance widths, so each is estimated from
 * the glyph's own outline as its right edge plus its left side bearing (equal side bearings); the estimate is a
 * function of the outline, so a generated font gets advances in the same way.
 */

import type { FontInfo, GlyphLayout } from 'omai-engine/datasets/outlines'

/** A capital's place in a font vector, with the index of its advance width. */
export type FontGlyph = GlyphLayout & { readonly advance: number }

export interface FontTable {
  readonly fonts: FontInfo[]
  readonly glyphs: FontGlyph[]
  /** One vector per font, in the order of `fonts`. */
  readonly vectors: number[][]
  /** The word the figure sets. */
  readonly display: string
  /** Sample index, on the outer contour of the display word's P, of the foot-serif tip that the figure lets one drag. */
  readonly handle: number
  /** Sample index, on the same contour, of a point on the left edge of the stem that stays put while the tip moves. */
  readonly anchor: number
  /** The cap height of the outlines, in font units. */
  readonly capHeight: number
}

/** The word the figure sets, and the two samples of its P's outer contour that the serif drag uses. */
const DISPLAY = 'GPLVM'
const HANDLE = 6
const ANCHOR = 110

/** The contours of one glyph cut out of a font vector (a training font or a generated one), in font units. */
export function glyphContoursOf(v: readonly number[], g: GlyphLayout): { x: number[]; y: number[] }[] {
  let at = g.offset
  return g.contours.map((m) => {
    const x: number[] = []
    const y: number[] = []
    for (let j = 0; j < m; j++) {
      x.push(v[at + 2 * j])
      y.push(v[at + 2 * j + 1])
    }
    at += 2 * m
    return { x, y }
  })
}

/** The advance width of a glyph estimated from its outline: its right edge plus its left side bearing. */
function estimatedAdvance(v: readonly number[], g: GlyphLayout): number {
  const xs = glyphContoursOf(v, g).flatMap((c) => c.x)
  return Math.max(...xs) + Math.max(Math.min(...xs), 0)
}

let table: Promise<FontTable> | null = null

/** Loads the font table the first time it is asked for: its module holds every font's outlines (800 KB). */
export function loadFontTable(): Promise<FontTable> {
  table ??= import('omai-engine/datasets/outlines')
    .then(({ fontInstances, fontGlyphs, glyphContours, FONT_CAP_HEIGHT }) => {
      const fonts = fontInstances()
      const layouts = fontGlyphs()
      const samples = Math.max(...layouts.map((g) => g.offset + 2 * g.contours.reduce((a, b) => a + b, 0)))
      const glyphs = layouts.map((g, k): FontGlyph => ({ ...g, advance: samples + k }))
      const vectors = fonts.map((_, f) => {
        const v = new Array<number>(samples + glyphs.length).fill(0)
        for (const g of glyphs) {
          let at = g.offset
          for (const contour of glyphContours(f, g.char))
            for (const [x, y] of contour) {
              v[at++] = x
              v[at++] = y
            }
        }
        for (const g of glyphs) v[g.advance] = estimatedAdvance(v, g)
        return v
      })
      return { fonts, glyphs, vectors, display: DISPLAY, handle: HANDLE, anchor: ANCHOR, capHeight: FONT_CAP_HEIGHT }
    })
    // Forget a failed load, so that the next mount retries.
    .catch((error: unknown) => {
      table = null
      throw error
    })
  return table
}
