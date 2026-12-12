/** The seeded random source the bandit figures pass to `bandits.ts`: an aifn stream behind the `Rand` interface. */
import { Generator, keyFromPath } from 'omai-engine/random'
import { item } from 'omai-engine/tensor'
import type { Rand } from './bandits'

/** A `Rand` drawing from `stream(seed)`: the same seed gives the same draws on every device. */
export function seededRand(seed: number): Rand {
  const s = new Generator(keyFromPath(0, seed))
  return { uniform: () => item(s.uniform([])), normal: () => item(s.normal([])) }
}
