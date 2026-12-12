/**
 * Planted corpora for the figures of the text-and-sequence-representations notes. Each generator writes short
 * sentences from a known structure (word clusters, private context words, number agreement, stems and suffixes, or the
 * two senses of an ambiguous word), so a caption can quote what the vectors should recover. Randomness comes from
 * omai-engine keys only.
 */

import { keyFromPath, uniform } from 'omai-engine/random'
import { toFlat } from 'omai-engine/tensor'

/** A stream of seeded uniform numbers in [0, 1), drawn in blocks of 4096 from omai-engine `uniform`. */
export function uniformStream(seed: number, ...path: number[]): () => number {
  let block: number[] = []
  let at = 0
  let blocks = 0
  return () => {
    if (at >= block.length) {
      block = toFlat(uniform(keyFromPath(seed, ...path, blocks++), [4096])) as number[]
      at = 0
    }
    return block[at++] as number
  }
}

/** One item of a list, uniformly. */
function pick<T>(items: readonly T[], u: () => number): T {
  return items[Math.min(items.length - 1, Math.floor(u() * items.length))] as T
}

/** Fisher-Yates shuffle in place from a uniform stream. */
function shuffle<T>(items: T[], u: () => number): T[] {
  for (let i = items.length - 1; i > 0; i--) {
    const j = Math.floor(u() * (i + 1))
    const tmp = items[i] as T
    items[i] = items[j] as T
    items[j] = tmp
  }
  return items
}

// ---------------------------------------------------------------------------------------------------------------
// Word clusters with number agreement (word-embeddings)

/** A noun of the planted corpus: its singular and plural forms and the context word only it uses. */
export interface PlantedNoun {
  readonly singular: string
  readonly plural: string
  readonly cue: string
}

/** A topic: its nouns and the context words every noun of the topic shares. */
export interface PlantedTopic {
  readonly name: string
  readonly nouns: readonly PlantedNoun[]
  readonly context: readonly string[]
}

export const PLANTED_TOPICS: readonly PlantedTopic[] = [
  {
    name: 'animals',
    nouns: [
      { singular: 'cat', plural: 'cats', cue: 'purr' },
      { singular: 'dog', plural: 'dogs', cue: 'bark' },
      { singular: 'horse', plural: 'horses', cue: 'gallop' },
      { singular: 'goat', plural: 'goats', cue: 'graze' },
      { singular: 'duck', plural: 'ducks', cue: 'quack' },
    ],
    context: ['farm', 'field', 'fed', 'ran'],
  },
  {
    name: 'tools',
    nouns: [
      { singular: 'hammer', plural: 'hammers', cue: 'nail' },
      { singular: 'saw', plural: 'saws', cue: 'plank' },
      { singular: 'drill', plural: 'drills', cue: 'hole' },
      { singular: 'spade', plural: 'spades', cue: 'soil' },
      { singular: 'knife', plural: 'knives', cue: 'blade' },
    ],
    context: ['shed', 'used', 'sharp', 'bench'],
  },
  {
    name: 'foods',
    nouns: [
      { singular: 'apple', plural: 'apples', cue: 'orchard' },
      { singular: 'loaf', plural: 'loaves', cue: 'bakery' },
      { singular: 'egg', plural: 'eggs', cue: 'hen' },
      { singular: 'pie', plural: 'pies', cue: 'crust' },
      { singular: 'bean', plural: 'beans', cue: 'pod' },
    ],
    context: ['ate', 'cooked', 'kitchen', 'fresh'],
  },
]

const SINGULAR_MARKERS = ['a', 'one', 'is']
const PLURAL_MARKERS = ['many', 'two', 'are']
const FUNCTION_WORDS = ['the', 'and', 'then', 'with']

/**
 * Sentences about the nouns of {@link PLANTED_TOPICS}. Each sentence holds one noun (singular or plural, even odds),
 * one number marker that agrees with it, the noun's own cue word with probability 0.7, two context words of its topic
 * and two function words, in random order. So a noun's contexts say its topic (shared), which noun it is (the cue,
 * shared by both forms) and its number (shared by every noun): the structure behind both clusters and analogies.
 *
 * @param sentences - How many sentences.
 * @param seed - The seed.
 * @returns Token lists.
 */
export function plantedNounCorpus(sentences: number, seed: number): string[][] {
  const u = uniformStream(seed, 11)
  const out: string[][] = []
  for (let s = 0; s < sentences; s++) {
    const topic = pick(PLANTED_TOPICS, u)
    const noun = pick(topic.nouns, u)
    const plural = u() < 0.5
    const words = [plural ? noun.plural : noun.singular, pick(plural ? PLURAL_MARKERS : SINGULAR_MARKERS, u)]
    if (u() < 0.7) words.push(noun.cue)
    words.push(pick(topic.context, u), pick(topic.context, u), pick(FUNCTION_WORDS, u), pick(FUNCTION_WORDS, u))
    out.push(shuffle(words, u))
  }
  return out
}

/** Every singular-plural analogy `a : a' :: b : b'` between two different nouns of the planted corpus. */
export function pluralAnalogies(): [string, string, string, string][] {
  const nouns = PLANTED_TOPICS.flatMap((t) => t.nouns)
  const out: [string, string, string, string][] = []
  for (const a of nouns) for (const b of nouns) if (a !== b) out.push([a.singular, a.plural, b.singular, b.plural])
  return out
}

/** The topic index of every noun form of the planted corpus. */
export function plantedTopicOf(): Record<string, number> {
  const out: Record<string, number> = {}
  PLANTED_TOPICS.forEach((t, i) =>
    t.nouns.forEach((n) => {
      out[n.singular] = i
      out[n.plural] = i
    }),
  )
  return out
}

// ---------------------------------------------------------------------------------------------------------------
// Stems and suffixes (subword-and-character-representations)

/** A verb stem of the morphology corpus and the context word only its forms use. */
export interface MorphStem {
  readonly stem: string
  readonly cue: string
}

/** A group of stems with the context words they share. */
export interface MorphGroup {
  readonly name: string
  readonly stems: readonly MorphStem[]
  readonly context: readonly string[]
}

export const MORPH_GROUPS: readonly MorphGroup[] = [
  {
    name: 'moving',
    stems: [
      { stem: 'walk', cue: 'path' },
      { stem: 'jump', cue: 'fence' },
      { stem: 'climb', cue: 'rope' },
      { stem: 'march', cue: 'drum' },
      { stem: 'crawl', cue: 'knees' },
    ],
    context: ['hill', 'road', 'legs', 'fast'],
  },
  {
    name: 'cooking',
    stems: [
      { stem: 'cook', cue: 'meal' },
      { stem: 'bake', cue: 'bread' },
      { stem: 'boil', cue: 'kettle' },
      { stem: 'roast', cue: 'chicken' },
      { stem: 'toast', cue: 'butter' },
    ],
    context: ['oven', 'pan', 'kitchen', 'hot'],
  },
  {
    name: 'cleaning',
    stems: [
      { stem: 'wash', cue: 'soap' },
      { stem: 'clean', cue: 'mess' },
      { stem: 'dust', cue: 'shelf' },
      { stem: 'wipe', cue: 'cloth' },
      { stem: 'polish', cue: 'shine' },
    ],
    context: ['floor', 'dirt', 'bucket', 'tidy'],
  },
]

/** The suffixes and the grammatical context word each form agrees with. */
export const MORPH_SUFFIXES: readonly { readonly suffix: string; readonly cues: readonly string[] }[] = [
  { suffix: '', cues: ['to', 'will'] },
  { suffix: 's', cues: ['she', 'often'] },
  { suffix: 'ed', cues: ['yesterday', 'had'] },
  { suffix: 'ing', cues: ['was', 'now'] },
  { suffix: 'er', cues: ['the', 'skilled'] },
]

/** Attach a suffix with the two English spelling rules the stems need: drop a final e before a vowel, -es after sh or ch. */
export function inflect(stem: string, suffix: string): string {
  if (suffix === '') return stem
  if (suffix === 's' && /(sh|ch|s|x)$/.test(stem)) return `${stem}es`
  if (stem.endsWith('e') && /^[aeiou]/.test(suffix)) return stem.slice(0, -1) + suffix
  return stem + suffix
}

/** Forms never written in the morphology corpus, so a word-level model has no vector for them. */
export const HELD_OUT_FORMS: readonly string[] = ['climbing', 'roasted', 'polisher', 'crawls', 'toasting']

/**
 * Sentences about the inflected forms of {@link MORPH_GROUPS}: one form (stem and suffix uniformly), a grammatical cue
 * that agrees with its suffix, the stem's own cue with probability 0.5, two context words of its group and one function
 * word, in random order. The forms in {@link HELD_OUT_FORMS} are never written: a sentence that would hold one is
 * skipped.
 *
 * @param sentences - How many sentences to keep.
 * @param seed - The seed.
 * @returns Token lists.
 */
export function morphologyCorpus(sentences: number, seed: number): string[][] {
  const u = uniformStream(seed, 12)
  const out: string[][] = []
  while (out.length < sentences) {
    const group = pick(MORPH_GROUPS, u)
    const stem = pick(group.stems, u)
    const suffix = pick(MORPH_SUFFIXES, u)
    const form = inflect(stem.stem, suffix.suffix)
    if (HELD_OUT_FORMS.includes(form)) continue
    const words = [form, pick(suffix.cues, u)]
    if (u() < 0.5) words.push(stem.cue)
    words.push(pick(group.context, u), pick(group.context, u), pick(FUNCTION_WORDS, u))
    out.push(shuffle(words, u))
  }
  return out
}

/** The stem and group of a word built by {@link inflect}, if it is one; undefined for anything else. */
export function parseForm(word: string): { stem: string; group: number } | undefined {
  for (let g = 0; g < MORPH_GROUPS.length; g++)
    for (const s of (MORPH_GROUPS[g] as MorphGroup).stems)
      for (const x of MORPH_SUFFIXES) if (inflect(s.stem, x.suffix) === word) return { stem: s.stem, group: g }
  return undefined
}

// ---------------------------------------------------------------------------------------------------------------
// Two senses of one word (contextual-word-embeddings)

/** A topic of the sense corpus: the ambiguous word it shares with another topic, its own noun and its context words. */
export interface SenseTopic {
  readonly name: string
  /** The ambiguous word this topic gives one sense to. */
  readonly ambiguous: string
  /** A noun only this topic uses. */
  readonly noun: string
  readonly context: readonly string[]
}

/** Four topics: "bank" is a river bank in one and a money bank in another, "bat" an animal and a cricket bat. */
export const SENSE_TOPICS: readonly SenseTopic[] = [
  { name: 'river', ambiguous: 'bank', noun: 'stream', context: ['river', 'water', 'fish', 'boat', 'shore', 'mud'] },
  {
    name: 'money',
    ambiguous: 'bank',
    noun: 'wallet',
    context: ['cash', 'loan', 'money', 'account', 'teller', 'coins'],
  },
  { name: 'animal', ambiguous: 'bat', noun: 'moth', context: ['cave', 'wings', 'night', 'fly', 'dark', 'owl'] },
  { name: 'sport', ambiguous: 'bat', noun: 'racket', context: ['ball', 'swing', 'cricket', 'hit', 'team', 'pitch'] },
]

export const SENSE_FUNCTION_WORDS: readonly string[] = ['the', 'a', 'and', 'with', 'was', 'near']

/** The words of the sense corpus, with the mask token first (id 0). */
export function senseVocabulary(): string[] {
  const words = new Set<string>(['[MASK]', ...SENSE_FUNCTION_WORDS])
  for (const t of SENSE_TOPICS) for (const w of [t.ambiguous, t.noun, ...t.context]) words.add(w)
  return [...words]
}

/** A sentence of the sense corpus: its tokens and the topic it was drawn from. */
export interface SenseSentence {
  readonly tokens: string[]
  readonly topic: number
}

/**
 * Six-word sentences, as bags in random order: a topic uniformly, its ambiguous word with probability 0.5 (else its own
 * noun), `contextWords` of its context words and function words for the rest. Whether "bank" means a river bank or a
 * money bank is written only in the words around it.
 *
 * @param sentences - How many sentences.
 * @param seed - The seed.
 * @param stream - Which stream of the seed (training and held-out sentences use different streams).
 * @param contextWords - How many topic words each sentence holds (1 to 5).
 * @returns The sentences.
 */
export function senseCorpus(sentences: number, seed: number, stream: number, contextWords = 3): SenseSentence[] {
  const u = uniformStream(seed, 13, stream)
  const out: SenseSentence[] = []
  for (let s = 0; s < sentences; s++) {
    const topic = Math.min(SENSE_TOPICS.length - 1, Math.floor(u() * SENSE_TOPICS.length))
    const t = SENSE_TOPICS[topic] as SenseTopic
    const words = [u() < 0.5 ? t.ambiguous : t.noun]
    for (let k = 0; k < 5; k++) words.push(k < contextWords ? pick(t.context, u) : pick(SENSE_FUNCTION_WORDS, u))
    out.push({ tokens: shuffle(words, u), topic })
  }
  return out
}

// ---------------------------------------------------------------------------------------------------------------
// Queries and passages that paraphrase each other (text-embedding-models, matryoshka-and-compressed-embeddings)

/** Topics and concepts of the retrieval corpus. */
export const RETRIEVAL_TOPICS = 8
export const CONCEPTS_PER_TOPIC = 30
const PASSAGE_CONCEPTS = 6
const QUERY_CONCEPTS = 3
const RETRIEVAL_FILLERS = ['the', 'of', 'and', 'in', 'to', 'is', 'for', 'on']

/** A passage and the query written for it. */
export interface RetrievalPair {
  readonly topic: number
  readonly passage: string[]
  readonly query: string[]
}

/** Whether each concept is spelt the same in queries and passages: a fraction `shared` of them, chosen by the seed. */
export function sharedSpellings(shared: number, seed: number): boolean[] {
  const u = uniformStream(seed, 14, 0)
  return Array.from({ length: RETRIEVAL_TOPICS * CONCEPTS_PER_TOPIC }, () => u() < shared)
}

/**
 * Passages and queries about concepts that have two spellings, one used in passages ("p17") and one in queries
 * ("q17"), except the concepts in `spelling` marked shared, written "w17" in both. A passage holds 6 distinct concepts
 * of one topic (of 8, each with 30 concepts) and 3 filler words; its query holds 3 of those concepts in query spelling
 * and 1 filler word. Word overlap finds a passage only through shared spellings; a trained encoder can learn the
 * pairs of spellings from training pairs.
 *
 * @param count - How many pairs.
 * @param spelling - The shared-spelling flags of {@link sharedSpellings}.
 * @param seed - The seed.
 * @param stream - Which stream of the seed (training and test pairs use different streams).
 * @returns The pairs.
 */
export function retrievalPairs(
  count: number,
  spelling: readonly boolean[],
  seed: number,
  stream: number,
): RetrievalPair[] {
  const u = uniformStream(seed, 14, 1 + stream)
  const out: RetrievalPair[] = []
  for (let i = 0; i < count; i++) {
    const topic = Math.min(RETRIEVAL_TOPICS - 1, Math.floor(u() * RETRIEVAL_TOPICS))
    const order = shuffle(
      Array.from({ length: CONCEPTS_PER_TOPIC }, (_, k) => topic * CONCEPTS_PER_TOPIC + k),
      u,
    ).slice(0, PASSAGE_CONCEPTS)
    const word = (c: number, side: 'p' | 'q') => (spelling[c] ? `w${c}` : `${side}${c}`)
    const passage = shuffle([...order.map((c) => word(c, 'p')), ...[0, 1, 2].map(() => pick(RETRIEVAL_FILLERS, u))], u)
    const query = shuffle([...order.slice(0, QUERY_CONCEPTS).map((c) => word(c, 'q')), pick(RETRIEVAL_FILLERS, u)], u)
    out.push({ topic, passage, query })
  }
  return out
}
