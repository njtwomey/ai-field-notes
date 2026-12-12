/**
 * A seeded market-basket simulator for the pattern-mining figures, with planted associations whose truths the note and
 * the captions quote: butter follows bread, pasta sauce follows pasta and milk follows cereal (positive lift); the
 * carrier bag is in 90% of baskets whatever else is bought (lift 1, the independence trap); cola and lemonade displace
 * each other (lift below 1). Draws come from omai-engine's keyed generator.
 */
import { Generator, keyFromPath } from 'omai-engine/random'
import { toFlat } from 'omai-engine/tensor'

/** The items, in id order. */
export const ITEMS = [
  'bread',
  'butter',
  'pasta',
  'pasta sauce',
  'cereal',
  'milk',
  'coffee',
  'carrier bag',
  'cola',
  'lemonade',
] as const

/**
 * Each item's probability of being in a basket: a base rate, or for a dependent item a rate given that its driver is
 * in the basket and a rate given that it is not.
 */
interface ItemModel {
  readonly base?: number
  readonly driver?: number
  readonly ifDriver?: number
  readonly otherwise?: number
}

const MODEL: readonly ItemModel[] = [
  { base: 0.35 },
  { driver: 0, ifDriver: 0.55, otherwise: 0.06 },
  { base: 0.2 },
  { driver: 2, ifDriver: 0.65, otherwise: 0.04 },
  { base: 0.25 },
  { driver: 4, ifDriver: 0.7, otherwise: 0.3 },
  { base: 0.3 },
  { base: 0.9 },
  { base: 0.22 },
  { driver: 8, ifDriver: 0.04, otherwise: 0.22 },
]

/**
 * Draw `n` baskets from the planted model.
 *
 * @param n - The number of baskets.
 * @param seed - The seed of the draw.
 * @returns The baskets as sorted item ids.
 */
export function simulateBaskets(n: number, seed: number): number[][] {
  const m = MODEL.length
  const u = toFlat(new Generator(keyFromPath(seed, 0)).uniform([n, m]))
  const baskets: number[][] = []
  for (let b = 0; b < n; b++) {
    const has: boolean[] = []
    for (let i = 0; i < m; i++) {
      const spec = MODEL[i]
      const p =
        spec.driver === undefined ? (spec.base ?? 0) : has[spec.driver] ? (spec.ifDriver ?? 0) : (spec.otherwise ?? 0)
      has.push(u[b * m + i] < p)
    }
    baskets.push(has.flatMap((h, i) => (h ? [i] : [])))
  }
  return baskets
}

/** A rule's text from item ids: `bread + butter ⇒ milk`. */
export function ruleText(antecedent: readonly number[], consequent: readonly number[]): string {
  const side = (ids: readonly number[]) => ids.map((i) => ITEMS[i]).join(' + ')
  return `${side(antecedent)} ⇒ ${side(consequent)}`
}
