/**
 * The date model of the constrained-decoding note. A character Kneser–Ney model (omai-engine's `ngramModel`) is trained
 * on 400 random valid dates in YYYY-MM-DD form and wrapped in the engine's language-model contract over a 12-token
 * vocabulary: the ten digits, the hyphen, and an end token that also starts each date. The automaton of the date
 * pattern feeds the engine's `automatonConstraint`, and `generate` samples with and without it.
 */
import {
  automatonConstraint,
  generate,
  type DecodeStep,
  type LanguageModel,
  type TokenAutomaton,
  type TokenBatch,
  type Tokenizer,
} from 'omai-engine/nn'
import { Generator, keyFromPath } from 'omai-engine/random'
import { tensor, toArray, toFlat, type Value } from 'omai-engine/tensor'
import { ngramModel, type NgramModel } from 'omai-engine/text'

/** Token labels: token i is DATE_TOKENS[i]. */
export const DATE_TOKENS = ['0', '1', '2', '3', '4', '5', '6', '7', '8', '9', '-', '⟨end⟩'] as const
/** The end token, which also starts each date. */
export const END = 11
const V = DATE_TOKENS.length

/** The pattern every output must match: a four-digit year, a month 01 to 12 and a day 01 to 31. */
export const DATE_PATTERN = /^[0-9]{4}-(0[1-9]|1[0-2])-(0[1-9]|[12][0-9]|3[01])$/

/** What the automaton expects in each state. */
export const DATE_STATES = [
  'year, first digit',
  'year, second digit',
  'year, third digit',
  'year, fourth digit',
  'hyphen after the year',
  'month, first digit (0 or 1)',
  'month 0x, second digit (1 to 9)',
  'month 1x, second digit (0 to 2)',
  'hyphen after the month',
  'day, first digit (0 to 3)',
  'day 0x, second digit (1 to 9)',
  'day 1x or 2x, second digit (0 to 9)',
  'day 3x, second digit (0 or 1)',
  'complete date: only ⟨end⟩',
] as const

/** The deterministic automaton of DATE_PATTERN over token ids (state 13 accepts). */
export const dateAutomaton: TokenAutomaton<number> = {
  start: 0,
  next: (s, token) => {
    const d = token <= 9 ? token : -1
    if (s <= 3) return d >= 0 ? s + 1 : undefined
    if (s === 4 || s === 8) return token === 10 ? s + 1 : undefined
    if (s === 5) return d === 0 ? 6 : d === 1 ? 7 : undefined
    if (s === 6) return d >= 1 ? 8 : undefined
    if (s === 7) return d >= 0 && d <= 2 ? 8 : undefined
    if (s === 9) return d === 0 ? 10 : d === 1 || d === 2 ? 11 : d === 3 ? 12 : undefined
    if (s === 10) return d >= 1 ? 13 : undefined
    if (s === 11) return d >= 0 ? 13 : undefined
    if (s === 12) return d === 0 || d === 1 ? 13 : undefined
    return undefined
  },
  accepting: (s) => s === 13,
}

/** The automaton's state after some generated tokens (undefined once a token leaves the pattern). */
export function dateState(generated: readonly number[]): number | undefined {
  let s: number | undefined = dateAutomaton.start
  for (const token of generated) {
    if (s === undefined || token === END) break
    s = dateAutomaton.next(s, token)
  }
  return s
}

const DAYS = [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]
const pad = (v: number) => String(v).padStart(2, '0')

/** The 400 training dates: years 1950 to 2029, months uniform, days uniform within the month (seeded). */
export const TRAINING_DATES: readonly string[] = (() => {
  const n = 400
  const g = new Generator(keyFromPath(7, 1))
  const years = toFlat(g.integers(1950, 2030, [n])) as number[]
  const months = toFlat(g.integers(1, 13, [n])) as number[]
  const u = toFlat(g.uniform([n])) as number[]
  return years.map((y, i) => {
    const m = months[i] ?? 1
    return `${y}-${pad(m)}-${pad(1 + Math.floor((u[i] ?? 0) * (DAYS[m - 1] ?? 28)))}`
  })
})()

const tokenizer: Tokenizer = {
  vocabSize: V,
  encode: (text) => [...text].map((c) => DATE_TOKENS.indexOf(c as (typeof DATE_TOKENS)[number])),
  decode: (ids) =>
    ids
      .filter((i) => i !== END)
      .map((i) => DATE_TOKENS[i] ?? '')
      .join(''),
  bosId: END,
  eosId: END,
}

const rows = (tokens: TokenBatch): number[][] =>
  Array.isArray(tokens) ? tokens.map((r) => [...r]) : (toArray(tokens as Value) as number[][])

/** Next-token log-probabilities after a row that starts with the end token, renormalised over the 12 tokens. */
function nextLogits(model: NgramModel, column: readonly number[], row: readonly number[]): number[] {
  const context = [...Array<string>(model.order - 1).fill(model.bos), ...row.slice(1).map((i) => DATE_TOKENS[i] ?? '')]
  const p = model.distribution(context)
  let total = 0
  for (const j of column) total += p[j] ?? 0
  return column.map((j) => Math.log((p[j] ?? 0) / total))
}

const cache = new Map<number, LanguageModel<number[]>>()

/**
 * The character Kneser–Ney model of the training dates as a language model over the 12 date tokens.
 *
 * @param order - The n-gram order n (the context is the last n − 1 characters).
 * @returns The language model (built once per order).
 */
export function dateModel(order: number): LanguageModel<number[]> {
  const known = cache.get(order)
  if (known) return known
  const model = ngramModel(
    TRAINING_DATES.map((d) => [...d]),
    { order },
  )
  const column = [...DATE_TOKENS.slice(0, END), model.eos].map((c) => model.vocabulary.indexOf(c))
  const score = (row: readonly number[], from: number): number[][] =>
    row.slice(from).map((_, k) => nextLogits(model, column, row.slice(0, from + k + 1)))
  const lm: LanguageModel<number[]> = {
    tokenizer,
    vocabSize: V,
    logits: (tokens) => tensor(rows(tokens).map((row) => score(row, 0))),
    initCache: () => [],
    step: (tokens, fed) => {
      const all = [...fed, ...(rows(tokens)[0] ?? [])]
      return { logits: tensor([score(all, fed.length)]), cache: all }
    },
  }
  cache.set(order, lm)
  return lm
}

/** The allowed-token constraint of the date pattern. */
export const dateConstraint = automatonConstraint(dateAutomaton, V, END)

/** One sampled date: its tokens, whether it matches the pattern, and each step's distributions. */
export interface DateSample {
  readonly text: string
  readonly generated: readonly number[]
  readonly valid: boolean
  readonly steps: readonly DecodeStep[]
}

/**
 * Sample one date from the model, with or without the constraint.
 *
 * @param order - The n-gram order.
 * @param seed - The sampling seed (a non-negative integer).
 * @param constrained - Whether to mask the tokens the pattern forbids.
 * @returns The sample with its recorded distributions.
 */
export function sampleDate(order: number, seed: number, constrained: boolean): DateSample {
  const r = generate(dateModel(order), [END], {
    maxNewTokens: 12,
    sample: true,
    eosId: END,
    key: keyFromPath(3, seed),
    recordDistributions: true,
    ...(constrained ? { constraint: dateConstraint } : {}),
  })
  const text = tokenizer.decode(r.generated)
  return { text, generated: r.generated, valid: r.finished === 'eos' && DATE_PATTERN.test(text), steps: r.steps ?? [] }
}

/** Input of {@link dateStudy}. */
export interface DateStudyInput {
  readonly order: number
  readonly samples: number
  readonly seed: number
}

/** Result of {@link dateStudy}. */
export interface DateStudyResult {
  /** Share of unconstrained samples that match the pattern. */
  readonly validUnconstrained: number
  /** Share of constrained samples that match it (1 by construction). */
  readonly validConstrained: number
  /** Month frequencies (index 0 is January) among the constrained samples. */
  readonly monthsConstrained: number[]
  /** Month frequencies among the unconstrained samples that are valid: the model conditioned on validity. */
  readonly monthsConditional: number[]
  /** How many unconstrained samples were valid. */
  readonly validCount: number
  /** Mean probability mass the mask removed per constrained step. */
  readonly maskedMass: number
}

const monthOf = (text: string) => Number(text.slice(5, 7)) - 1

/**
 * Sample many dates with and without the constraint and compare: how often the unconstrained model is valid, and the
 * month distribution under masking against the model's own distribution given validity (rejection sampling).
 *
 * @param input - The order, the number of samples of each kind and the seed.
 * @returns The validity rates and the two month distributions.
 */
export function dateStudy(input: DateStudyInput): DateStudyResult {
  const { order, samples, seed } = input
  const lm = dateModel(order)
  const constrained = new Array<number>(12).fill(0)
  const conditional = new Array<number>(12).fill(0)
  let valid = 0
  let validC = 0
  let masked = 0
  let steps = 0
  for (let s = 0; s < samples; s++) {
    const c = generate(lm, [END], {
      maxNewTokens: 12,
      sample: true,
      eosId: END,
      key: keyFromPath(seed, 1, s),
      constraint: dateConstraint,
      recordDistributions: true,
    })
    const ct = tokenizer.decode(c.generated)
    if (DATE_PATTERN.test(ct)) {
      validC++
      constrained[monthOf(ct)] = (constrained[monthOf(ct)] ?? 0) + 1
    }
    for (const step of c.steps ?? []) {
      const p = toFlat(step.probs ?? tensor([])) as number[]
      const kept = toFlat(step.kept ?? tensor([])) as unknown[]
      masked += p.reduce((a, v, i) => a + (kept[i] ? 0 : v), 0)
      steps++
    }
    const u = generate(lm, [END], { maxNewTokens: 12, sample: true, eosId: END, key: keyFromPath(seed, 2, s) })
    const ut = tokenizer.decode(u.generated)
    if (u.finished === 'eos' && DATE_PATTERN.test(ut)) {
      valid++
      conditional[monthOf(ut)] = (conditional[monthOf(ut)] ?? 0) + 1
    }
  }
  const share = (counts: number[]) => {
    const total = counts.reduce((a, b) => a + b, 0)
    return counts.map((c) => (total > 0 ? c / total : 0))
  }
  return {
    validUnconstrained: valid / samples,
    validConstrained: validC / samples,
    monthsConstrained: share(constrained),
    monthsConditional: share(conditional),
    validCount: valid,
    maskedMass: steps > 0 ? masked / steps : 0,
  }
}
