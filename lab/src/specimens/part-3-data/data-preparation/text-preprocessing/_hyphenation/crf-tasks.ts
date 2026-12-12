/**
 * The CRF row of the hyphenation showcase: the default settings (classic CRF++ templates, every training word, L-BFGS
 * with CRF++'s -c 1, i.e. c₂ = 0.5, 60 iterations), the CRF page's worker (./crf.worker.ts), and a revived model's
 * Viterbi hyphens of a word.
 */
import { hyphenationTables } from 'omai-engine/datasets'
import { crf, crfppExtractor, type CrfFitted, type CrfParams, type CrfSequence } from 'omai-engine/pgm'
import { HYPHENATION_TEMPLATES, hyphensOf, type CrfRunInput } from './crf-run'

export type CrfSettings = CrfRunInput

export const DEFAULT_CRF: CrfSettings = {
  templates: HYPHENATION_TEMPLATES['classic'] ?? '',
  trainWords: 0,
  minFrequency: 1,
  maxIterations: 60,
  c1: 0,
  c2: 0.5,
}

export const createCrfWorker = () => new Worker(new URL('./crf.worker.ts', import.meta.url), { type: 'module' })

export type CrfModel = CrfFitted<CrfSequence>

/** The fitted CRF from its parameters. */
export const reviveCrf = (s: CrfSettings, params: CrfParams): CrfModel =>
  crf({ features: crfppExtractor(s.templates) }).revive(params)

/** The CRF's Viterbi hyphens of a word (the letters a hyphen follows). */
export function crfHyphens(model: CrfModel, word: string): number[] {
  const table = hyphenationTables([word])[0] ?? []
  return hyphensOf(model.predictSingle(table).map((l) => (l === 'B' ? 1 : 0)))
}
