/**
 * The concept images of the TCAV specimen: noisy 8 × 8 images, each holding horizontal stripes (rows 1, 4 and 7), a
 * 2 × 2 dot in the top-right corner and a vertical bar (column 3) independently with probability ½, labelled by a rule
 * over them; and a concept's examples, drawn alike but always holding it. Drawn from omai-engine/random.
 */
import { keyFromPath, normal, uniform } from 'omai-engine/random'
import { toFlat } from 'omai-engine/tensor'

/** The visual concepts. */
export const CONCEPTS = ['stripes', 'dot', 'bar'] as const
export type Concept = (typeof CONCEPTS)[number]
/** Which concepts make class 1. */
export type ConceptRule = 'stripes' | 'dot' | 'stripes-or-dot' | 'stripes-and-dot'

/** Paint a concept onto an image (64 values, row-major): stripes +0.9, the dot +1.4, the bar +0.9. */
function paint(img: number[], concept: Concept): void {
  if (concept === 'stripes') for (const r of [1, 4, 7]) for (let c = 0; c < 8; c++) img[r * 8 + c] += 0.9
  else if (concept === 'dot')
    for (const [r, c] of [
      [0, 6],
      [0, 7],
      [1, 6],
      [1, 7],
    ])
      img[r * 8 + c] += 1.4
  else for (let r = 0; r < 8; r++) img[r * 8 + 3] += 0.9
}

const ruleOf = (rule: ConceptRule, has: Record<Concept, boolean>) =>
  rule === 'stripes'
    ? has.stripes
    : rule === 'dot'
      ? has.dot
      : rule === 'stripes-or-dot'
        ? has.stripes || has.dot
        : has.stripes && has.dot

/**
 * n images, each concept present with probability ½ (or, with `always`, that concept in every image); y = 1 when the
 * rule holds. The draw is fixed by the seed and the path.
 */
export function conceptImages(
  seed: number,
  path: string,
  o: { n: number; noise: number; rule?: ConceptRule; always?: Concept },
): { x: number[][]; y: number[] } {
  const z = toFlat(normal(keyFromPath(seed, 'lab/tcav', path, 'noise'), [o.n * 64]))
  const u = toFlat(uniform(keyFromPath(seed, 'lab/tcav', path, 'concepts'), [o.n * 3]))
  const x: number[][] = []
  const y: number[] = []
  for (let i = 0; i < o.n; i++) {
    const img = Array.from({ length: 64 }, (_, p) => o.noise * z[i * 64 + p])
    const has = { stripes: false, dot: false, bar: false }
    CONCEPTS.forEach((c, k) => {
      has[c] = c === o.always || u[i * 3 + k] < 0.5
      if (has[c]) paint(img, c)
    })
    x.push(img)
    y.push(ruleOf(o.rule ?? 'stripes', has) ? 1 : 0)
  }
  return { x, y }
}
