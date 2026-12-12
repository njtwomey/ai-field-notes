/**
 * A third modality for the paired-shapes objects of `paired-shapes`: the sound each object makes, as a magnitude
 * spectrum over 24 frequency bins. The shape sets the fundamental (bin 3, 4, 5 or 7), the colour sets the timbre (the
 * weights of the first three harmonics: bright for red, mellow for green, nearly pure for blue) and the size sets the
 * loudness (0.6 small, 1 large). Each partial is a Gaussian bump half a bin wide whose centre is detuned by up to half a
 * bin, and every bin gets Gaussian noise. Draws come from omai `random` keys, sound i from `foldIn(key, i)`.
 */
import { foldIn, normal, uniform, type Key } from 'omai-engine/random'
import { toFlat } from 'omai-engine/tensor'

export const SOUND_BINS = 24
const FUNDAMENTAL = [3, 4, 5, 7]
const LOUDNESS = [0.6, 1]
const TIMBRE = [
  [1, 0.8, 0.6],
  [1, 0.4, 0.15],
  [1, 0.1, 0.02],
]

/** The [shape, size, colour] codes of a paired-shapes combination index (shape slowest, colour fastest). */
export function decodeCombination(k: number): [number, number, number] {
  return [Math.floor(k / 6), Math.floor(k / 3) % 2, k % 3]
}

/** One spectrum per combination index, with detuning and noise drawn from the key. */
export function objectSounds(key: Key, combination: readonly number[], options: { noise?: number } = {}): number[][] {
  const { noise = 0.05 } = options
  return combination.map((k, i) => {
    const [shape, size, colour] = decodeCombination(k)
    const ki = foldIn(key, i)
    const detune = toFlat(uniform(foldIn(ki, 0), [3]))
    const hiss = toFlat(normal(foldIn(ki, 1), [SOUND_BINS], { scale: noise }))
    return Array.from({ length: SOUND_BINS }, (_, bin) => {
      let level = 0
      for (let h = 0; h < 3; h++) {
        const centre = (h + 1) * FUNDAMENTAL[shape] + (detune[h] - 0.5)
        level += LOUDNESS[size] * TIMBRE[colour][h] * Math.exp(-0.5 * ((bin - centre) / 0.5) ** 2)
      }
      return level + hiss[bin]
    })
  })
}
