/**
 * Eight tokenisers trained on one corpus, as omai-engine tokenizer pipelines (normaliser, pre-tokeniser, model,
 * post-processor, decoder): characters with byte fallback, UTF-8 bytes, words with a word-level vocabulary, BPE with an
 * end-of-word suffix, byte-level BPE, WordPiece, the unigram language model and SentencePiece-style BPE with byte
 * fallback. Also the step-by-step trace of one subword trainer, with the vocabulary of every step.
 */
import { key } from 'omai-engine/random'
import {
  alignedText,
  applyNormalizer,
  applyPreTokenizer,
  encode,
  PRE_TOKENIZER_PATTERNS,
  subword,
  tokenizerStatistics,
  type DecoderSpec,
  type Encoding,
  type NormalizerSpec,
  type PreTokenizerSpec,
  type Tokenizer,
} from 'omai-engine/text'
import { iterate } from 'omai-engine/trace'

/** A short corpus about tokenisation (28 original sentences), with contractions, numbers, hyphens and accents. */
export const TOKENISER_CORPUS: readonly string[] = [
  'A tokeniser turns text into a sequence of tokens, and a vocabulary turns each token into an integer id.',
  'Language models read ids, not letters, so the tokeniser decides what the model can see.',
  'Word tokenisers split on spaces and punctuation; they cannot handle words they have never seen.',
  "Unknown words become a single unknown token, and the model can't tell them apart.",
  'Character tokenisers never meet an unknown word, but their sequences are long and slow to read.',
  'Subword tokenisers sit between the two: frequent words stay whole and rare words break into pieces.',
  'Byte-pair encoding starts from characters and merges the most frequent adjacent pair, again and again.',
  'Each merge adds one symbol to the vocabulary and makes the training corpus a little shorter.',
  'The ordered list of merges is the tokeniser: encoding a new word replays the merges in order.',
  'Byte-level BPE starts from the 256 bytes of UTF-8, so any text at all can be encoded without an unknown token.',
  'WordPiece merges the pair that most raises the likelihood of the corpus, not simply the most frequent pair.',
  'BERT marks the pieces that continue a word with two hashes, as in token, ##iser and ##s.',
  'The unigram model starts from a large vocabulary and prunes the pieces whose removal costs the least likelihood.',
  'SentencePiece treats the space as a symbol of its own, written as a low line, so decoding restores the text.',
  'Byte fallback spells a character that is missing from the vocabulary as the bytes of its UTF-8 encoding.',
  'Numbers such as 1234, 2024 and 3.14159 are cut very differently by different tokenisers.',
  'Some tokenisers split every digit on its own, which helps arithmetic but makes numbers longer.',
  "Contractions like don't, won't, it's and they'll are split by the Penn Treebank rules.",
  'The newest, lowest and widest words share the ending -est, which a good tokeniser learns as one piece.',
  'Tokenisation, tokenise, tokenised, tokeniser and tokenisers share a stem and differ in their endings.',
  'Offsets map every token back to the characters of the original text, even after normalisation.',
  'Normalisation folds case, removes accents and composes characters: café, naïve and résumé become plain.',
  'Fertility counts tokens per word, and compression counts bytes per token.',
  'A good tokeniser for English uses about one and a third tokens per word.',
  'The same tokeniser may need three or four times as many tokens for a language it was not trained on.',
  'Padding, truncation and special tokens prepare encodings for a batch of model inputs.',
  'The quick brown fox jumps over the lazy dog, and the lazy dog sleeps on.',
  'Lower, lowest, newer, newest, wider and widest are the classic examples of subword units.',
]

export const TOKENISER_KINDS = [
  'character',
  'byte',
  'word',
  'bpe',
  'byteLevelBpe',
  'wordPiece',
  'unigram',
  'sentencePiece',
] as const
export type TokeniserKind = (typeof TOKENISER_KINDS)[number]
export const SUBWORD_KINDS = ['bpe', 'byteLevelBpe', 'wordPiece', 'unigram', 'sentencePiece'] as const
export type SubwordKind = (typeof SUBWORD_KINDS)[number]

export const TOKENISER_LABELS: Readonly<Record<TokeniserKind, string>> = {
  character: 'characters',
  byte: 'bytes (ByT5)',
  word: 'words (word-level)',
  bpe: 'BPE (</w>)',
  byteLevelBpe: 'byte-level BPE (GPT-2)',
  wordPiece: 'WordPiece (BERT)',
  unigram: 'unigram LM (▁)',
  sentencePiece: 'SentencePiece BPE (▁, bytes)',
}

/** The kinds whose model is BPE, the ones BPE-dropout applies to. */
export const BPE_FAMILY: readonly TokeniserKind[] = ['bpe', 'byteLevelBpe', 'sentencePiece']

export interface SuiteOptions {
  /** The size of each subword vocabulary (byte-level BPE and SentencePiece BPE add their 256 byte tokens). */
  readonly vocabularySize: number
  readonly pattern: 'gpt2' | 'cl100k' | 'o200k'
  readonly splitDigits: boolean
  readonly wordMinCount: number
  readonly lowercaseWords: boolean
}

/** A trained pipeline with the id of its unknown token (-1 when it has none) and its vocabulary size. */
export interface SuiteTokeniser {
  readonly tokenizer: Tokenizer
  readonly unknownId: number
  readonly size: number
}

const BERT_SPECIALS = ['[PAD]', '[UNK]', '[CLS]', '[SEP]', '[MASK]']
const SPECIALS = ['<unk>', '<s>', '</s>']
const hex = (b: number) => b.toString(16).toUpperCase().padStart(2, '0')
/** The 256 byte-fallback tokens <0x00> … <0xFF>. */
const BYTE_TOKENS = Array.from({ length: 256 }, (_, b) => `<0x${hex(b)}>`)

/** The stages of a kind before training: normaliser, pre-tokeniser and decoder. */
function stagesOf(
  kind: TokeniserKind,
  o: Pick<SuiteOptions, 'pattern' | 'splitDigits' | 'lowercaseWords'>,
): { normalizer?: NormalizerSpec; preTokenizer?: PreTokenizerSpec; decoder?: DecoderSpec } {
  const digits: PreTokenizerSpec[] = o.splitDigits ? [{ type: 'Digits', individualDigits: true }] : []
  const seq = (...ps: PreTokenizerSpec[]): PreTokenizerSpec =>
    ps.length === 1 ? (ps[0] as PreTokenizerSpec) : { type: 'Sequence', pretokenizers: ps }
  switch (kind) {
    case 'character':
      return { decoder: { type: 'Sequence', decoders: [{ type: 'ByteFallback' }, { type: 'Fuse' }] } }
    case 'byte':
      return {
        preTokenizer: { type: 'ByteLevel', addPrefixSpace: false, useRegex: false },
        decoder: { type: 'ByteLevel' },
      }
    case 'word':
      return {
        ...(o.lowercaseWords ? { normalizer: { type: 'Lowercase' } as const } : {}),
        preTokenizer: { type: 'Whitespace' },
      }
    case 'bpe':
      return { preTokenizer: seq({ type: 'Whitespace' }, ...digits), decoder: { type: 'BPEDecoder', suffix: '</w>' } }
    case 'byteLevelBpe':
      return {
        preTokenizer: seq(
          ...digits,
          { type: 'Split', pattern: PRE_TOKENIZER_PATTERNS[o.pattern], behavior: 'isolated' },
          { type: 'ByteLevel', addPrefixSpace: false, useRegex: false },
        ),
        decoder: { type: 'ByteLevel' },
      }
    case 'wordPiece':
      return {
        normalizer: { type: 'BertNormalizer', lowercase: true },
        preTokenizer: { type: 'BertPreTokenizer' },
        decoder: { type: 'WordPiece' },
      }
    case 'unigram':
      return { preTokenizer: { type: 'Metaspace' }, decoder: { type: 'Metaspace' } }
    case 'sentencePiece':
      return {
        preTokenizer: seq({ type: 'Metaspace' }, ...digits),
        decoder: { type: 'Sequence', decoders: [{ type: 'ByteFallback' }, { type: 'Metaspace' }] },
      }
  }
}

/** The words of a corpus as a pipeline's own normaliser and pre-tokeniser cut them, with their counts. */
function wordCounts(
  stages: { normalizer?: NormalizerSpec; preTokenizer?: PreTokenizerSpec },
  docs: readonly string[],
): Map<string, number> {
  const counts = new Map<string, number>()
  for (const doc of docs) {
    let text = alignedText(doc)
    if (stages.normalizer) text = applyNormalizer(stages.normalizer, text)
    const pieces = stages.preTokenizer ? applyPreTokenizer(stages.preTokenizer, [text]) : [text]
    for (const p of pieces) if (p.text.length > 0) counts.set(p.text, (counts.get(p.text) ?? 0) + 1)
  }
  return counts
}

const idsOf = (tokens: readonly string[]) => new Map(tokens.map((t, i) => [t, i] as const))

/** A vocabulary with tokens appended (those not in it yet), keeping the existing ids. */
function withTokens(vocab: ReadonlyMap<string, number>, extra: readonly string[]): Map<string, number> {
  const out = new Map(vocab)
  for (const t of extra) if (!out.has(t)) out.set(t, out.size)
  return out
}

function bertProcessor(vocab: ReadonlyMap<string, number>): Tokenizer['postProcessor'] {
  return { type: 'BertProcessing', cls: ['[CLS]', vocab.get('[CLS]') ?? 2], sep: ['[SEP]', vocab.get('[SEP]') ?? 3] }
}

/** Train one tokeniser of the suite on a corpus. */
export function trainTokeniser(kind: TokeniserKind, docs: readonly string[], o: SuiteOptions): SuiteTokeniser {
  const stages = stagesOf(kind, o)
  const counts = wordCounts(stages, docs)
  switch (kind) {
    case 'character': {
      const chars = new Set<string>()
      for (const d of docs) for (const c of d) chars.add(c)
      const vocab = idsOf([...SPECIALS, ...BYTE_TOKENS, ...[...chars].sort()])
      const model = subword.bpeModel(vocab, [], { unkToken: '<unk>', byteFallback: true })
      return { tokenizer: { ...stages, model: { type: 'BPE', model } }, unknownId: 0, size: vocab.size }
    }
    case 'byte': {
      const vocab = idsOf(subword.byteLevelAlphabet())
      const model = subword.bpeModel(vocab, [])
      return { tokenizer: { ...stages, model: { type: 'BPE', model } }, unknownId: -1, size: vocab.size }
    }
    case 'word': {
      const kept = [...counts].filter(([, c]) => c >= o.wordMinCount).map(([w]) => w)
      const vocab = idsOf(['[UNK]', ...kept.sort()])
      return {
        tokenizer: { ...stages, model: { type: 'WordLevel', vocab, unkToken: '[UNK]' } },
        unknownId: 0,
        size: vocab.size,
      }
    }
    case 'bpe': {
      const model = subword.trainBpe(counts, {
        vocabSize: o.vocabularySize,
        specialTokens: SPECIALS,
        endOfWordSuffix: '</w>',
        unkToken: '<unk>',
      })
      return { tokenizer: { ...stages, model: { type: 'BPE', model } }, unknownId: 0, size: model.vocab.size }
    }
    case 'byteLevelBpe': {
      const model = subword.trainBpe(counts, {
        vocabSize: o.vocabularySize + 256,
        initialAlphabet: subword.byteLevelAlphabet(),
      })
      return { tokenizer: { ...stages, model: { type: 'BPE', model } }, unknownId: -1, size: model.vocab.size }
    }
    case 'wordPiece': {
      const model = subword.trainWordPiece(counts, { vocabSize: o.vocabularySize, specialTokens: BERT_SPECIALS })
      return {
        tokenizer: { ...stages, model: { type: 'WordPiece', model }, postProcessor: bertProcessor(model.vocab) },
        unknownId: model.vocab.get('[UNK]') ?? -1,
        size: model.vocab.size,
      }
    }
    case 'unigram': {
      const model = subword.trainUnigram(counts, {
        vocabSize: o.vocabularySize,
        specialTokens: SPECIALS,
        unkToken: '<unk>',
      })
      return {
        tokenizer: { ...stages, model: { type: 'Unigram', model } },
        unknownId: model.unkId ?? -1,
        size: model.pieces.length,
      }
    }
    case 'sentencePiece': {
      const trained = subword.trainBpe(counts, {
        vocabSize: o.vocabularySize,
        specialTokens: SPECIALS,
        unkToken: '<unk>',
      })
      const vocab = withTokens(trained.vocab, BYTE_TOKENS)
      const model = subword.bpeModel(vocab, trained.merges, { unkToken: '<unk>', byteFallback: true })
      return { tokenizer: { ...stages, model: { type: 'BPE', model } }, unknownId: 0, size: vocab.size }
    }
  }
}

/** Every tokeniser of the suite, trained on one corpus. */
export function tokeniserSuite(docs: readonly string[], o: SuiteOptions): Record<TokeniserKind, SuiteTokeniser> {
  const out = {} as Record<TokeniserKind, SuiteTokeniser>
  for (const kind of TOKENISER_KINDS) out[kind] = trainTokeniser(kind, docs, o)
  return out
}

/** Statistics of one text under a tokeniser: tokens, fertility, bytes per token, unknown rate and word coverage. */
export function textStatistics(t: SuiteTokeniser, text: string, e: Encoding) {
  const words = text.match(/\S+/gu) ?? []
  const stats = tokenizerStatistics(words, (w) => encode(t.tokenizer, w, undefined, { addSpecialTokens: false }).tokens)
  const real = e.ids.filter((_, k) => e.specialTokensMask[k] !== 1)
  const unknown = real.filter((id) => id === t.unknownId).length
  // A word is covered when no unknown token overlaps it.
  const spans = [...text.matchAll(/\S+/gu)].map((m) => [m.index, m.index + m[0].length] as const)
  const unknownSpans = e.offsets.filter((_, k) => e.ids[k] === t.unknownId && e.specialTokensMask[k] !== 1)
  const covered = spans.filter(([s, f]) => !unknownSpans.some(([a, b]) => a < f && s < b)).length
  return {
    tokens: real.length,
    fertility: stats.fertility,
    bytesPerToken: stats.bytesPerToken,
    unknownRate: real.length === 0 ? 0 : unknown / real.length,
    wordCoverage: spans.length === 0 ? 1 : covered / spans.length,
  }
}

/** Encode a text, with BPE-dropout for the BPE family when p > 0 (seeded). */
export function encodeWith(t: SuiteTokeniser, kind: TokeniserKind, text: string, p: number, seed: number): Encoding {
  const index = TOKENISER_KINDS.indexOf(kind)
  return p > 0 && BPE_FAMILY.includes(kind)
    ? encode(t.tokenizer, text, undefined, { dropout: p, key: key(1000 * seed + index) })
    : encode(t.tokenizer, text)
}

// ── Step-by-step training ───────────────────────────────────────────────────────────────────────────────────────────

/** One recorded step of a subword trainer. */
export interface TrainingStep {
  /** Vocabulary size: specials, alphabet and learned pieces. */
  readonly size: number
  /** BPE family and WordPiece: corpus length in symbols; unigram: the EM objective. */
  readonly objective: number
  readonly change: string
}

/** A recorded run of one trainer, with a pipeline for the vocabulary of any step. */
export interface TrainingTrace {
  readonly kind: SubwordKind
  readonly steps: TrainingStep[]
  readonly tokeniserAt: (step: number) => SuiteTokeniser
}

const visible = (t: string) => t.replaceAll(' ', '␣')

/** Run one subword trainer step by step on a corpus and record every step. */
export function trainingTrace(kind: SubwordKind, docs: readonly string[], vocabularySize: number): TrainingTrace {
  const stages = stagesOf(kind, { pattern: 'gpt2', splitDigits: false, lowercaseWords: false })
  const counts = wordCounts(stages, docs)
  if (kind === 'unigram') {
    const alg = subword.unigramTrainingAlgorithm(counts, {
      vocabSize: vocabularySize,
      specialTokens: SPECIALS,
      unkToken: '<unk>',
    })
    const steps: TrainingStep[] = []
    const pieces: (readonly (readonly [string, number])[])[] = []
    let previous = Number.NaN
    for (const { state } of iterate(alg, { maxSteps: 400, seed: 0 })) {
      const n = state.pieces.length
      const change = Number.isNaN(previous)
        ? 'seed pieces'
        : n < previous
          ? `pruned ${previous - n}`
          : state.phase === 'done'
            ? 'finalised'
            : 'EM step'
      previous = n
      const final = state.model?.pieces
      pieces.push(final ?? state.pieces)
      steps.push({ size: final?.length ?? n, objective: state.objective, change })
    }
    const tokeniserAt = (step: number): SuiteTokeniser => {
      const raw = pieces[Math.min(step, pieces.length - 1)] ?? []
      const finite = raw.map(([, s]) => s).filter(Number.isFinite)
      const floor = finite.length > 0 ? Math.min(...finite) - 10 : -10
      const scored = raw.map(([p, s]) => [p, Number.isFinite(s) ? s : floor] as const)
      const unk = Math.max(
        0,
        scored.findIndex(([p]) => p === '<unk>' || p === '<UNK>'),
      )
      const model = subword.unigramModel(scored, { unkId: unk })
      return { tokenizer: { ...stages, model: { type: 'Unigram', model } }, unknownId: unk, size: scored.length }
    }
    return { kind, steps, tokeniserAt }
  }
  const prefix = kind === 'wordPiece' ? '##' : undefined
  const specials = kind === 'wordPiece' ? BERT_SPECIALS : SPECIALS
  const alg = subword.bpeTrainingAlgorithm(counts, {
    vocabSize: kind === 'byteLevelBpe' ? vocabularySize + 256 : vocabularySize,
    specialTokens: specials,
    ...(kind === 'bpe' ? { endOfWordSuffix: '</w>' } : {}),
    ...(prefix ? { continuingSubwordPrefix: prefix } : {}),
    ...(kind === 'byteLevelBpe' ? { initialAlphabet: subword.byteLevelAlphabet() } : {}),
  })
  let symbols = 0
  for (const [w, c] of counts) symbols += c * [...w].length
  const steps: TrainingStep[] = []
  const sizes: number[] = []
  let tokens: readonly string[] = []
  let merges: readonly (readonly [string, string])[] = []
  for (const { t, state } of iterate(alg, { maxSteps: 4000, seed: 0 })) {
    const last = t > 0 ? state.last : undefined
    if (last) symbols -= last.count
    sizes.push(state.tokens.length)
    steps.push({
      size: state.tokens.length,
      objective: symbols,
      change: last
        ? `${visible(last.pair[0])} + ${visible(last.pair[1])} → ${visible(last.token)} (${last.count})`
        : 'alphabet',
    })
    tokens = state.tokens
    merges = state.merges
  }
  const finalTokens = [...tokens]
  const finalMerges = [...merges]
  const tokeniserAt = (step: number): SuiteTokeniser => {
    const k = Math.min(step, steps.length - 1)
    const vocab = idsOf(finalTokens.slice(0, sizes[k] ?? finalTokens.length))
    const m = finalMerges.slice(0, k)
    if (kind === 'wordPiece') {
      const model = subword.wordPieceModel(vocab, { unkToken: '[UNK]', continuingSubwordPrefix: '##' })
      return {
        tokenizer: { ...stages, model: { type: 'WordPiece', model }, postProcessor: bertProcessor(vocab) },
        unknownId: vocab.get('[UNK]') ?? -1,
        size: vocab.size,
      }
    }
    if (kind === 'sentencePiece') {
      const full = withTokens(vocab, BYTE_TOKENS)
      const model = subword.bpeModel(full, m, { unkToken: '<unk>', byteFallback: true })
      return { tokenizer: { ...stages, model: { type: 'BPE', model } }, unknownId: 0, size: full.size }
    }
    const model = subword.bpeModel(vocab, m, {
      ...(kind === 'bpe' ? { unkToken: '<unk>', endOfWordSuffix: '</w>' } : {}),
    })
    return {
      tokenizer: { ...stages, model: { type: 'BPE', model } },
      unknownId: kind === 'bpe' ? 0 : -1,
      size: vocab.size,
    }
  }
  return { kind, steps, tokeniserAt }
}
