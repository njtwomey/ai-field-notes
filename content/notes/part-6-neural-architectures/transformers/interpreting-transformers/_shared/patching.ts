/**
 * Activation patching on the planted induction model (`circuits.ts`), for the figure of activation-patching: one clean
 * prompt, a corrupted copy that differs in one token, and omai-engine's `activationPatching` over the components of
 * both blocks and every position, measured by the logit difference between the clean and the corrupted answer at the
 * last position.
 */
import { activationPatching, logitDifference } from 'omai-engine/explain'
import { toArray } from 'omai-engine/tensor'
import { plantedInduction, repeatedSequence, TOKENS } from './circuits'

/** Which token the corrupted prompt changes. */
export type Corruption = 'value' | 'key'

/** The sites the figure patches, top to bottom, and their labels. */
export const PATCH_SITES = [
  { site: 'embed', label: 'embedding' },
  { site: 'layer0.head0', label: 'L0 head 0' },
  { site: 'layer0.head1', label: 'L0 head 1' },
  { site: 'layer0.out', label: 'stream after L0' },
  { site: 'layer1.head0', label: 'L1 head 0' },
  { site: 'layer1.head1', label: 'L1 head 1' },
  { site: 'layer1.out', label: 'stream after L1' },
] as const

/** A patching study and its prompts. */
export interface PatchingStudy {
  readonly clean: number[]
  readonly corrupted: number[]
  /** The position whose token the corruption changes. */
  readonly changed: number
  /** The clean answer and the token the corrupted prompt favours instead. */
  readonly answer: number
  readonly alternative: number
  /** Logit difference (answer minus alternative) at the last position, clean and corrupted. */
  readonly cleanMetric: number
  readonly corruptedMetric: number
  /** Share of the gap recovered (denoise) or destroyed (noise) by patching each site at each position: `[site][position]`. */
  readonly recovered: number[][]
}

/**
 * Patch every site at every position (about 0.1 s).
 *
 * @param seed - Seed of the prompt: the beginning token, six distinct tokens, then the first four again.
 * @param corruption - `value`: change the token after the earlier copy of the last token (the answer the induction
 *   head copies); `key`: change the earlier copy itself, so the induction head finds no match.
 * @param direction - `denoise`: run the corrupted prompt and restore one clean activation; `noise`: run the clean
 *   prompt and insert one corrupted activation.
 * @returns The study.
 */
export function patchingStudy(seed: number, corruption: Corruption, direction: 'denoise' | 'noise'): PatchingStudy {
  const { model } = plantedInduction()
  const clean = repeatedSequence(seed, 6, 4)
  // Tokens 1..6 hold the first copy; the last token is a repeat of token 4, so the answer is token 5.
  const answerPosition = 5
  const changed = corruption === 'value' ? answerPosition : answerPosition - 1
  const unused = Array.from({ length: TOKENS }, (_, t) => t).filter((t) => !clean.includes(t))
  const alternative = unused[0] ?? 0
  const corrupted = clean.slice()
  corrupted[changed] = alternative
  const answer = clean[answerPosition] ?? 0
  const result = activationPatching(model, clean, corrupted, {
    metric: logitDifference(answer, alternative),
    sites: PATCH_SITES.map((s) => s.site),
    direction,
  })
  return {
    clean,
    corrupted,
    changed,
    answer,
    alternative,
    cleanMetric: result.clean,
    corruptedMetric: result.corrupted,
    recovered: toArray(result.recovered) as number[][],
  }
}
