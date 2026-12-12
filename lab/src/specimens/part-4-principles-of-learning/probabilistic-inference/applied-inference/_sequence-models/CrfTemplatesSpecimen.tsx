/**
 * CRF++ templates on omai-engine: the strings a template fires at a position (`parseCrfppTemplate`, `fireFeatures`,
 * `crfppFeatures` and `featureIndex` of omai-engine/text), a linear-chain `crf` over them (`crfppExtractor`) trained
 * by L-BFGS, OWL-QN or SGD in a worker (./crf-templates.worker.ts), its largest weights, and inference on the lattice
 * (`crfChain`, `forwardBackward`, `viterbi`, `crfPosteriorDecode`) stepped through the forward and backward
 * recursions, on the toy part-of-speech corpus of ./toy-pos.
 */
import { useCallback, useEffect, useMemo, useState, type ReactNode } from 'react'
import {
  crf,
  crfChain,
  crfDecode,
  crfPosteriorDecode,
  crfppExtractor,
  crfScore,
  forwardBackward,
  linearChainCrf,
  viterbi,
  type LinearChainCrf,
} from 'omai-engine/pgm'
import {
  crfppFeatures,
  featureIndex,
  fireFeatures,
  parseCrfppTemplate,
  type CrfppLine,
  type CrfppMacro,
  type CrfppTemplate,
  type FeatureFiring,
} from 'omai-engine/text'
import { cartesian, heatmap, lines } from 'omai-render/charts'
import { extentOf, padRange, type Figure } from 'omai-render/figure'
import { workerStage } from 'omai-render/producer'
import {
  Choice,
  FigureFrame,
  NumberField,
  Player,
  ResponsiveChart,
  Select,
  useJob,
  useParams,
  usePlayback,
  useTokens,
  type ReadoutItem,
  TrainControls,
} from 'omai-render/react'
import { slot } from '@lab/kit/plot/data'
import { TRAIN, type CrfTemplatesInput, type CrfTemplatesResult, type Optimiser } from './crf-templates'
import { toyPosCorpus, TOY_POS_TAGS, TOY_POS_TEMPLATES, type TaggedSentence } from './toy-pos'

const COLUMNS = ['word', 'suffix', 'shape'] as const
const LABELS = TOY_POS_TAGS
const K = LABELS.length
const TOP = 16
const OPTIMISERS: { value: Optimiser; label: string }[] = [
  { value: 'lbfgs', label: 'L-BFGS (L2)' },
  { value: 'owlqn', label: 'OWL-QN (L1 + L2)' },
  { value: 'l2sgd', label: 'SGD (L2)' },
]
type Decision = 'viterbi' | 'posterior'
const DECISIONS: { value: Decision; label: string }[] = [
  { value: 'viterbi', label: 'Viterbi (MAP sequence)' },
  { value: 'posterior', label: 'marginal (max-marginal, posterior)' },
]
const decisionName = (d: Decision) => (d === 'viterbi' ? 'Viterbi' : 'posterior')
const button = 'rounded border border-current px-2 py-0.5 text-xs font-semibold disabled:opacity-50'
const fmt = (v: number) => (v === 0 ? '0' : Math.abs(v) >= 100 ? v.toFixed(0) : v.toFixed(2))
const words = (s: TaggedSentence) => s.rows.map((r) => r[0]).join(' ')
const isMacro = (p: string | CrfppMacro): p is CrfppMacro => typeof p !== 'string'

const createWorker = () => new Worker(new URL('./crf-templates.worker.ts', import.meta.url), { type: 'module' })

type Tokens = ReturnType<typeof useTokens>

// ── Templates ───────────────────────────────────────────────────────────────────────────────────────────────────────

type Parsed =
  | { readonly template: CrfppTemplate; readonly lines: readonly CrfppLine[]; readonly error: null }
  | {
      readonly template: null
      readonly lines: readonly CrfppLine[]
      readonly error: { message: string; line: number | null }
    }

/** Parse a template file and check it against the corpus's columns; a syntax error keeps its line. */
function parse(source: string, probe: readonly (readonly string[])[]): Parsed {
  try {
    const template = parseCrfppTemplate(source)
    crfppFeatures(template, probe)
    return { template, lines: [...template.unigram, ...template.bigram], error: null }
  } catch (e) {
    let line: number | null = null
    if (e instanceof Error && 'details' in e) {
      const d = e.details
      if (typeof d === 'object' && d !== null && 'line' in d && typeof d.line === 'number') line = d.line
    }
    return { template: null, lines: [], error: { message: e instanceof Error ? e.message : String(e), line } }
  }
}

function Row({ label, children }: { label: string; children: ReactNode }) {
  return (
    <div className="flex flex-wrap items-end gap-3">
      <span className="text-xs font-medium text-muted-foreground">{label}</span>
      {children}
    </div>
  )
}

/** A CRF++ template editor: presets, a monospace text area with line numbers, and the parse summary or error. */
function TemplateEditor({
  value,
  onChange,
  parsed,
}: {
  value: string
  onChange: (source: string) => void
  parsed: Parsed
}) {
  const rows = value.split('\n')
  const t = parsed.template
  const macros = parsed.lines.flatMap((l) => l.parts.filter(isMacro))
  const reach = Math.max(0, ...macros.map((m) => Math.abs(m.row)))
  const columns = macros.length ? Math.max(...macros.map((m) => m.col)) + 1 : 0
  return (
    <div className="flex w-full max-w-3xl flex-col gap-1.5">
      <div className="flex flex-wrap items-center gap-1.5 text-xs">
        <span className="text-muted-foreground">presets</span>
        {Object.entries(TOY_POS_TEMPLATES).map(([name, src]) => (
          <button
            key={name}
            type="button"
            className={button}
            style={src === value ? { fontWeight: 700, textDecoration: 'underline' } : undefined}
            onClick={() => onChange(src)}
            aria-label={`preset ${name}`}
          >
            {name}
          </button>
        ))}
      </div>
      <div className="flex max-h-72 overflow-auto rounded-lg border border-input font-mono text-xs leading-5">
        <div className="border-r border-border bg-muted/40 px-1.5 py-1.5 text-right text-muted-foreground select-none">
          {rows.map((_, i) => (
            <div key={i} className={parsed.error?.line === i + 1 ? 'font-bold text-destructive' : undefined}>
              {i + 1}
            </div>
          ))}
        </div>
        <textarea
          aria-label="CRF++ templates"
          spellCheck={false}
          wrap="off"
          value={value}
          onChange={(e) => onChange(e.target.value)}
          rows={Math.max(4, rows.length)}
          className="min-w-0 flex-1 resize-none bg-transparent px-2 py-1.5 leading-5 whitespace-pre outline-none"
        />
      </div>
      <div className={parsed.error ? 'text-xs text-destructive' : 'text-xs text-muted-foreground'}>
        {parsed.error
          ? parsed.error.message
          : t &&
            `${t.unigram.length} unigram (U) and ${t.bigram.length} bigram (B) templates, reading ${
              columns === 0 ? 'no columns' : `columns 0–${columns - 1}`
            } and rows up to ±${reach}`}
      </div>
    </div>
  )
}

/**
 * The input around position n as CRF++'s documentation draws it: one row per token (with `_B-k` / `_B+k` rows past the
 * ends), one column per attribute; the cells the chosen template reads are outlined with their macro %x[r,c]. Clicking a
 * token row moves the position there.
 */
function TemplateCells({
  rows,
  n,
  parsed,
  template,
  onPosition,
}: {
  rows: readonly (readonly string[])[]
  n: number
  parsed: Parsed
  template: number
  onPosition: (n: number) => void
}) {
  const line = parsed.lines[template]
  const reach = Math.max(2, ...parsed.lines.flatMap((l) => l.parts.filter(isMacro).map((m) => Math.abs(m.row))))
  const read = new Map<string, string>()
  line?.parts.filter(isMacro).forEach((m) => read.set(`${n + m.row}:${m.col}`, `%x[${m.row},${m.col}]`))
  const at = Array.from({ length: 2 * reach + 1 }, (_, i) => n - reach + i)
  return (
    <table className="w-full border-collapse font-mono text-xs">
      <thead>
        <tr className="text-left text-muted-foreground">
          <th className="py-0.5 pr-2 font-medium">r</th>
          {COLUMNS.map((c, j) => (
            <th key={c} className="py-0.5 pr-2 font-medium">
              {c} <span className="opacity-70">(col {j})</span>
            </th>
          ))}
        </tr>
      </thead>
      <tbody>
        {at.map((i) => {
          const inside = i >= 0 && i < rows.length
          return (
            <tr
              key={i}
              onClick={inside ? () => onPosition(i) : undefined}
              className={[
                'border-t border-border',
                i === n ? 'bg-muted font-semibold' : '',
                inside ? 'cursor-pointer' : 'text-muted-foreground',
              ].join(' ')}
            >
              <td className="py-0.5 pr-2 text-muted-foreground">{i - n > 0 ? `+${i - n}` : i - n}</td>
              {COLUMNS.map((_, j) => {
                const label = read.get(`${i}:${j}`)
                const cell = i < 0 ? `_B${i}` : i >= rows.length ? `_B+${i - rows.length + 1}` : (rows[i]?.[j] ?? '')
                return (
                  <td key={j} className="py-0.5 pr-2">
                    <span
                      className={[
                        'inline-block rounded px-1',
                        label ? 'outline-2' : '',
                        !inside && !label ? 'opacity-50' : '',
                      ].join(' ')}
                    >
                      {cell}
                    </span>
                    {label && <span className="ml-1 text-[10px] opacity-80">{label}</span>}
                  </td>
                )
              })}
            </tr>
          )
        })}
      </tbody>
    </table>
  )
}

/** Where each string sits in a model's weights: state rows by attribute, bigram blocks by edge attribute. */
function weightIndex(model: LinearChainCrf) {
  return {
    unigram: new Map(model.attributes.map((a, i) => [a, i])),
    bigram: new Map(model.bigramAttributes.map((a, i) => [a, i])),
  }
}

/**
 * The strings firing at position n, each conjoined with the label k (and, for bigram strings, the previous label i) as
 * `U01:the/DET` or `B/DET→NOUN`, with its weight λ: their sums are log ψ_n(k) and log Ψ_n−1(i, k). Clicking a row picks
 * its template.
 */
function FiringFeatureList({
  firings,
  model,
  label,
  previous,
  trained,
  template,
  parsed,
  onTemplate,
  t,
}: {
  firings: readonly FeatureFiring[]
  model: LinearChainCrf | null
  label: number
  previous: number | null
  trained: boolean
  template: number
  parsed: Parsed
  onTemplate: (t: number) => void
  t: Tokens
}) {
  const index = useMemo(() => (model ? weightIndex(model) : null), [model])
  const rows = firings.map((f) => {
    const line = parsed.lines.findIndex((l) => l.line === f.line)
    const i = f.kind === 'U' ? index?.unigram.get(f.feature) : index?.bigram.get(f.feature)
    const w =
      !model || i === undefined
        ? 0
        : f.kind === 'U'
          ? (model.stateWeights[i * K + label] ?? 0)
          : previous === null
            ? 0
            : (model.bigramWeights[i * K * K + previous * K + label] ?? 0)
    const name =
      f.kind === 'U' ? `${f.feature}/${LABELS[label]}` : `${f.feature}/${LABELS[previous ?? 0]}→${LABELS[label]}`
    return { f, line, seen: i !== undefined, w, name }
  })
  const uni = rows.filter((r) => r.f.kind === 'U').reduce((a, r) => a + r.w, 0)
  const bi = rows.filter((r) => r.f.kind === 'B').reduce((a, r) => a + r.w, 0)
  const max = Math.max(1e-9, ...rows.map((r) => Math.abs(r.w)))
  return (
    <div className="text-xs">
      <table className="w-full border-collapse">
        <thead>
          <tr className="text-left text-muted-foreground">
            <th className="py-0.5 pr-2 font-medium">feature f(y, x, n) that fires</th>
            <th className="py-0.5 pr-2 font-medium">template</th>
            <th className="py-0.5 text-right font-medium">weight λ</th>
            <th className="w-24 py-0.5" />
          </tr>
        </thead>
        <tbody>
          {rows.map((r, i) => (
            <tr
              key={i}
              onClick={() => r.line >= 0 && onTemplate(r.line)}
              className={['cursor-pointer border-t border-border', r.line === template ? 'bg-muted' : ''].join(' ')}
            >
              <td className={['py-0.5 pr-2 font-mono', r.seen ? '' : 'text-muted-foreground line-through'].join(' ')}>
                {r.name}
              </td>
              <td className="py-0.5 pr-2 font-mono text-muted-foreground">{r.f.template}</td>
              <td className="py-0.5 text-right font-mono tabular-nums">
                {!r.seen ? 'unseen' : trained ? fmt(r.w) : '—'}
              </td>
              <td className="py-0.5 pl-2">
                {trained && r.seen && (
                  <div className="relative h-2 w-24 rounded bg-muted">
                    <div
                      className="absolute top-0 h-2 rounded"
                      style={{
                        left: r.w >= 0 ? '50%' : `${50 - (50 * Math.abs(r.w)) / max}%`,
                        width: `${(50 * Math.abs(r.w)) / max}%`,
                        background: r.w >= 0 ? slot(t, 0) : slot(t, 1),
                      }}
                    />
                  </div>
                )}
              </td>
            </tr>
          ))}
        </tbody>
      </table>
      <div className="mt-1 text-muted-foreground">
        Σ unigram weights = log ψ_n({LABELS[label]}) = {trained ? fmt(uni) : '—'}
        {previous !== null &&
          ` · Σ bigram weights = log Ψ_n−1(${LABELS[previous]}, ${LABELS[label]}) = ${trained ? fmt(bi) : '—'}`}
        . Struck-through strings were not seen in training (or fell below -f) and fire nothing.
      </div>
    </div>
  )
}

/** The fit in the worker, started by the Train button; the last finished run stays while a new one runs. */
function useTrained() {
  const [requested, setRequested] = useState<CrfTemplatesInput | null>(null)
  const stages = useMemo(
    () => [workerStage<undefined, CrfTemplatesResult>({ name: 'template CRF', createWorker, input: () => requested })],
    [requested],
  )
  const job = useJob<CrfTemplatesResult>({ stages, inputs: [requested], active: requested !== null })
  const [held, setHeld] = useState<{ job: CrfTemplatesInput; result: CrfTemplatesResult } | null>(null)
  if (job.phase === 'done' && job.result !== undefined && requested && held?.result !== job.result)
    setHeld({ job: requested, result: job.result })
  const running = requested !== null && job.phase !== 'done' && job.phase !== 'error'
  return { request: setRequested, running, progress: job.progress, held, error: job.phase === 'error' }
}

const describe = (s: CrfTemplatesInput) =>
  s.optimiser === 'owlqn'
    ? `OWL-QN, c₁ = ${s.c1}, c₂ = ${s.c2}`
    : `${s.optimiser === 'lbfgs' ? 'L-BFGS' : 'SGD'}, C = ${fmt(1 / (2 * s.c2))} (c₂ = ${s.c2})`

const same = (a: CrfTemplatesInput, b: CrfTemplatesInput) =>
  a.templates === b.templates &&
  a.minFrequency === b.minFrequency &&
  a.optimiser === b.optimiser &&
  a.c1 === b.c1 &&
  a.c2 === b.c2 &&
  a.maxIterations === b.maxIterations

// ── Inference ───────────────────────────────────────────────────────────────────────────────────────────────────────

type PathInfo = { path: number[]; labels: string[]; logScore: number; expected: number }
type Inference = {
  logPsi: number[][]
  alpha: number[][]
  beta: number[][]
  marginals: number[][]
  logZ: number
  paths: Record<Decision, PathInfo>
  /** Positions where Viterbi and posterior decoding disagree. */
  disagree: number[]
}

const normalised = (rows: readonly (readonly number[])[]) =>
  rows.map((r) => {
    const z = r.reduce((a, v) => a + v, 0)
    return r.map((v) => (z > 0 ? v / z : 0))
  })

function infer(model: LinearChainCrf, template: CrfppTemplate, rows: readonly (readonly string[])[]): Inference {
  const x = crfppExtractor(template).extract(rows)
  const chain = crfChain(model, x)
  const fb = forwardBackward(chain)
  const v = viterbi(chain)
  const q = crfPosteriorDecode(model, x)
  const P = fb.posteriors
  const qPath = q.labels.map((l) => LABELS.indexOf(l))
  const paths: Record<Decision, PathInfo> = {
    viterbi: {
      path: [...v.path],
      labels: v.path.map((k) => LABELS[k] ?? ''),
      logScore: v.logProbability,
      expected: v.path.reduce((a, k, i) => a + (P[i]?.[k] ?? 0), 0),
    },
    posterior: { path: qPath, labels: q.labels, logScore: crfScore(model, x, q.labels), expected: q.expectedCorrect },
  }
  return {
    logPsi: chain.logEmission.map((r) => [...r]),
    alpha: normalised(fb.forward),
    beta: normalised(fb.backward),
    marginals: P,
    logZ: fb.logLikelihood,
    paths,
    disagree: paths.viterbi.path.flatMap((k, i) => (k !== qPath[i] ? [i] : [])),
  }
}

// ── The specimen ────────────────────────────────────────────────────────────────────────────────────────────────────

const TRAINING = {
  minFrequency: 1,
  optimiser: 'lbfgs' as Optimiser,
  C: 10,
  c1: 0.2,
  c2: 0.01,
  iterations: 150,
  epochs: 40,
}

export function CrfTemplatesSpecimen() {
  const t = useTokens()
  const corpus = useMemo(() => toyPosCorpus(), [])
  const train = useMemo(() => corpus.slice(0, TRAIN), [corpus])
  const held = useMemo(() => corpus.slice(TRAIN), [corpus])
  const [source, setSource] = useState(TOY_POS_TEMPLATES['unigram window'] ?? '')
  const parsed = useMemo(() => parse(source, corpus[0]?.rows ?? []), [source, corpus])
  const { values: v, set } = useParams(TRAINING)
  const settings: CrfTemplatesInput = {
    templates: source,
    minFrequency: v.minFrequency,
    optimiser: v.optimiser,
    c1: v.c1,
    c2: v.optimiser === 'owlqn' ? v.c2 : 1 / (2 * v.C),
    maxIterations: v.optimiser === 'l2sgd' ? v.epochs : v.iterations,
  }
  const training = useTrained()
  const run = training.held
  const fresh = run !== null && same(run.job, settings)

  // The trained model, rebuilt from its parameters; and before training (or after an edit) an untrained CRF over the
  // index of the current templates, so the strings show.
  const trainedModel = useMemo(
    () => (run ? crf({ features: crfppExtractor(run.job.templates) }).revive(run.result.params).model : null),
    [run],
  )
  const trainedTemplate = useMemo(() => (run ? parseCrfppTemplate(run.job.templates) : null), [run])
  const template = parsed.template
  const preview = useMemo(() => {
    if (!template) return null
    const feats = train.map((s) => crfppFeatures(template, s.rows))
    const uni = featureIndex(
      feats.map((f) => f.unigram),
      { minFrequency: v.minFrequency },
    )
    const bi = featureIndex(
      feats.map((f) => f.bigram),
      { minFrequency: v.minFrequency },
    )
    const all =
      featureIndex(feats.map((f) => f.unigram)).features.length +
      featureIndex(feats.map((f) => f.bigram)).features.length
    return {
      model: linearChainCrf(LABELS, uni.features, { bigramAttributes: bi.features, transitions: false }),
      dropped: all - uni.features.length - bi.features.length,
    }
  }, [template, train, v.minFrequency])
  const model: LinearChainCrf | null = fresh ? trainedModel : (preview?.model ?? trainedModel)
  const modelTemplate: CrfppTemplate | null = fresh ? trainedTemplate : (template ?? trainedTemplate)
  const trained = fresh

  const heldAccuracy = useMemo(() => {
    if (!trainedModel || !trainedTemplate) return null
    const extractor = crfppExtractor(trainedTemplate)
    const count = { viterbi: 0, posterior: 0, n: 0 }
    for (const s of held) {
      const x = extractor.extract(s.rows)
      const a = crfDecode(trainedModel, x).labels
      const b = crfPosteriorDecode(trainedModel, x).labels
      s.labels.forEach((y, i) => {
        count.n++
        if (a[i] === y) count.viterbi++
        if (b[i] === y) count.posterior++
      })
    }
    return { viterbi: count.viterbi / count.n, posterior: count.posterior / count.n }
  }, [trainedModel, trainedTemplate, held])
  const [decision, setDecision] = useState<Decision>('viterbi')

  // The sentence and the position read; the lattice node pinned.
  const sentences = useMemo(
    () => [
      ...held.map((s, i) => ({ value: `h${i}`, label: `held-out: ${words(s)}`, s })),
      ...train.map((s, i) => ({ value: `t${i}`, label: `training: ${words(s)}`, s })),
    ],
    [held, train],
  )
  const [picked, setPicked] = useState('h2')
  const sentence = (sentences.find((o) => o.value === picked) ?? sentences[0])?.s ?? corpus[0]
  const N = sentence?.rows.length ?? 1
  const [pos, setPos] = useState({ sentence: picked, n: 1 })
  const n = pos.sentence === picked ? Math.min(pos.n, N - 1) : 1
  const setN = useCallback((k: number) => setPos({ sentence: picked, n: k }), [picked])
  const [templateChoice, setTemplate] = useState(1)
  const templateIndex = Math.min(templateChoice, Math.max(0, parsed.lines.length - 1))

  const inference = useMemo(
    () => (model && modelTemplate && sentence ? infer(model, modelTemplate, sentence.rows) : null),
    [model, modelTemplate, sentence],
  )
  const [pin, setPin] = useState<{ sentence: string; n: number; k: number } | null>(null)
  const pinnedHere = pin && pin.sentence === picked ? pin : null
  const pinned = pinnedHere && pinnedHere.n === n ? pinnedHere.k : null
  const path = inference?.paths[decision].path
  const label = pinned ?? path?.[n] ?? 0
  const previous = n > 0 ? (path?.[n - 1] ?? 0) : null
  const firings = useMemo(
    () => (template && sentence ? fireFeatures(template, sentence.rows, n) : []),
    [template, sentence, n],
  )
  const status = !run
    ? 'untrained: the strings fire, but every weight is 0'
    : !fresh
      ? 'settings changed: weights shown are 0 until Retrain'
      : `trained (${describe(run.job)})`

  const counts =
    fresh && run
      ? { unigram: run.result.params.attributes.length, bigram: run.result.params.bigramAttributes.length }
      : model
        ? { unigram: model.attributes.length, bigram: model.bigramAttributes.length }
        : null
  const indexReadouts: ReadoutItem[] = [
    { label: 'unigram strings', value: counts ? counts.unigram : '—' },
    { label: 'bigram strings', value: counts ? counts.bigram : '—' },
    { label: 'dropped by -f', value: preview ? preview.dropped : '—' },
    { label: 'weights (U·K + B·K²)', value: counts ? counts.unigram * K + counts.bigram * K * K : '—' },
    { label: 'token', value: sentence ? `${n}: ${sentence.rows[n]?.[0] ?? ''}` : '—' },
    {
      label: 'label k',
      value: `${LABELS[label] ?? ''}${pinned === null ? ` (${decisionName(decision)})` : ' (pinned)'}`,
    },
    { label: 'weights', value: status },
  ]

  return (
    <>
      <FigureFrame
        width="fill"
        height="auto"
        title="CRF++ templates and the features they fire"
        purpose="A template like U02:%x[-1,0] reads one cell of the token table relative to the current row; at every position it expands to a string, and each string conjoined with a label is one feature function with its own weight."
        controls={
          <div className="flex w-full flex-col gap-3">
            <Row label="1 · templates (CRF++ syntax)">
              <TemplateEditor value={source} onChange={setSource} parsed={parsed} />
            </Row>
            <Row label="2 · input and position">
              <Select
                label="sentence"
                value={picked}
                onChange={(s: string) => setPicked(s)}
                options={sentences.map(({ value, label: l }) => ({ value, label: l }))}
              />
              <NumberField
                label="position n"
                value={n}
                onChange={(k) => setN(Math.round(k))}
                min={0}
                max={N - 1}
                integer
              />
            </Row>
          </div>
        }
        readouts={indexReadouts}
        caption={`Each token is a row of three columns, as in CRF++'s input: the word, its last two letters and its shape (the toy part-of-speech corpus, ${train.length} training sentences). omai-engine's parseCrfppTemplate (omai-engine/text) reads the template file: a U line is a unigram template, conjoined with the label y_n; a B line is a bigram template, conjoined with the pair (y_n−1, y_n); # starts a comment, and rows past the ends read _B-1, _B+1, …. The table on the left is the input around position n (click a row to move there); the cells the chosen template reads are outlined with their macro. On the right, every string firing at n (fireFeatures), written string/label as in U01:the/DET, with its weight λ once trained: their sum is log ψ_n(k), the log node potential. Click a feature to outline its cells. Pick the label k by clicking a lattice node in the last figure; by default it is the decided label.`}
      >
        <div className="grid items-start gap-4 lg:grid-cols-[minmax(0,5fr)_minmax(0,7fr)]">
          <div>
            <div className="mb-1 text-xs text-muted-foreground">
              input rows around n = {n}; outlined: the cells of{' '}
              <span className="font-mono">{parsed.lines[templateIndex]?.source ?? '—'}</span>
            </div>
            {sentence && (
              <TemplateCells rows={sentence.rows} n={n} parsed={parsed} template={templateIndex} onPosition={setN} />
            )}
          </div>
          <FiringFeatureList
            firings={firings}
            model={model}
            label={label}
            previous={previous}
            trained={trained}
            template={templateIndex}
            parsed={parsed}
            onTemplate={setTemplate}
            t={t}
          />
        </div>
      </FigureFrame>

      <TrainingFigure
        t={t}
        v={v}
        set={set}
        training={training}
        settings={settings}
        parsedOk={parsed.template !== null}
        heldAccuracy={heldAccuracy}
      />

      <WeightsFigure model={fresh ? trainedModel : null} />

      {sentence && (
        <LatticeFigure
          t={t}
          sentence={sentence}
          sentenceKey={picked}
          inference={inference}
          n={n}
          label={label}
          pinned={pinned}
          trained={trained}
          onPin={(m, k) => {
            setN(m)
            setPin(pinnedHere && pinnedHere.n === m && pinnedHere.k === k ? null : { sentence: picked, n: m, k })
          }}
          onUnpin={() => setPin(null)}
          decision={decision}
          onDecision={setDecision}
        >
          <div className="mb-1 text-xs text-muted-foreground">
            features of node (n = {n}, k = {LABELS[label]})
            {previous !== null &&
              `, with y_n−1 = ${LABELS[previous]} (${decisionName(decision)}) for the bigram strings`}
          </div>
          <FiringFeatureList
            firings={firings}
            model={model}
            label={label}
            previous={previous}
            trained={trained}
            template={templateIndex}
            parsed={parsed}
            onTemplate={setTemplate}
            t={t}
          />
        </LatticeFigure>
      )}
    </>
  )
}

// ── Training ────────────────────────────────────────────────────────────────────────────────────────────────────────

function TrainingFigure({
  t,
  v,
  set,
  training,
  settings,
  parsedOk,
  heldAccuracy,
}: {
  t: Tokens
  v: typeof TRAINING
  set: (patch: Partial<typeof TRAINING>) => void
  training: ReturnType<typeof useTrained>
  settings: CrfTemplatesInput
  parsedOk: boolean
  heldAccuracy: { viterbi: number; posterior: number } | null
}) {
  const run = training.held
  const h = run?.result.history
  const maxSteps = run?.job.maxIterations ?? settings.maxIterations
  const stepLabel = run?.job.optimiser === 'l2sgd' ? 'epoch' : 'iteration'
  const chart = useCallback(
    (title: string, y: readonly number[] | undefined, colour: string, label: string, log = false) =>
      (fig: Figure) => {
        const range = y && y.length ? extentOf(log ? y.filter((u) => u > 0) : y) : undefined
        return cartesian(h && y ? [lines([{ name: label, x: h.iteration, y: [...y], colour }])] : [], {
          figure: fig,
          title,
          x: { label: stepLabel, limits: [0, Math.max(1, maxSteps)] },
          y: {
            label,
            ...(log ? { scale: 'log' as const } : {}),
            ...(range && !log ? { limits: padRange([Math.min(0, range[0]), range[1]], 0.05) } : {}),
          },
          legend: false,
        })
      },
    [h, stepLabel, maxSteps],
  )
  const buildObjective = useMemo(
    () => chart('training objective', h?.objective, slot(t, 0), 'objective L(λ)'),
    [chart, h, t],
  )
  const buildGradient = useMemo(
    () => chart('gradient norm', h?.gradient, slot(t, 1), '‖∇L‖ (log)', true),
    [chart, h, t],
  )
  const buildActive = useMemo(() => chart('active weights', h?.nonzeros, slot(t, 2), 'non-zero λ'), [chart, h, t])
  const total = run
    ? run.result.params.state.length + run.result.params.bigram.length + run.result.params.transition.length
    : 0
  const readouts: ReadoutItem[] = [
    { label: 'objective L(λ)', value: run ? (run.result.history.objective.at(-1) ?? NaN).toFixed(3) : '—' },
    { label: '−log-likelihood', value: run ? run.result.nll.toFixed(3) : '—' },
    { label: 'non-zero weights', value: run ? `${run.result.history.nonzeros.at(-1) ?? 0} / ${total}` : '—' },
    {
      label: 'held-out tag accuracy (Viterbi / posterior)',
      value: heldAccuracy
        ? `${(100 * heldAccuracy.viterbi).toFixed(1)}% / ${(100 * heldAccuracy.posterior).toFixed(1)}%`
        : '—',
    },
  ]
  const text = training.error
    ? 'the fit failed'
    : run
      ? `${run.result.iterations} ${run.job.optimiser === 'l2sgd' ? 'epochs' : 'steps'}${run.result.converged ? ', converged' : ''} · ${describe(run.job)}`
      : '0 steps'
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Training by L-BFGS, OWL-QN or SGD"
      purpose="Training minimises the negative conditional log-likelihood plus a penalty; its gradient is the expected minus the observed feature counts, and an L1 penalty (OWL-QN) sets most weights exactly to zero."
      controls={
        <div className="flex w-full flex-col gap-3">
          <Row label="1 · feature index">
            <NumberField
              label="-f: keep strings seen at least f times"
              value={v.minFrequency}
              onChange={(minFrequency) => set({ minFrequency })}
              min={1}
              max={10}
              integer
            />
          </Row>
          <Row label="2 · optimiser">
            <Choice
              label="optimiser"
              value={v.optimiser}
              onChange={(optimiser: Optimiser) => set({ optimiser })}
              options={OPTIMISERS}
            />
            {v.optimiser === 'owlqn' ? (
              <>
                <NumberField
                  label="c₁ (L1)"
                  value={v.c1}
                  onChange={(c1) => set({ c1 })}
                  min={0.001}
                  max={10}
                  ladder={[0.05, 0.2, 1]}
                  slider={false}
                />
                <NumberField
                  label="c₂ (L2)"
                  value={v.c2}
                  onChange={(c2) => set({ c2 })}
                  min={0}
                  max={10}
                  ladder={[0.001, 0.01, 0.1]}
                  slider={false}
                />
              </>
            ) : (
              <NumberField
                label="C (c₂ = 1/(2C))"
                value={v.C}
                onChange={(C) => set({ C })}
                min={0.01}
                max={10000}
                ladder={[1, 10, 100]}
                slider={false}
              />
            )}
            {v.optimiser === 'l2sgd' ? (
              <NumberField
                label="epochs"
                value={v.epochs}
                onChange={(epochs) => set({ epochs })}
                min={1}
                max={1000}
                integer
                ladder={[10, 40, 100]}
                slider={false}
              />
            ) : (
              <NumberField
                label="iterations"
                value={v.iterations}
                onChange={(iterations) => set({ iterations })}
                min={1}
                max={2000}
                integer
                ladder={[50, 150, 300]}
                slider={false}
              />
            )}
          </Row>
          <TrainControls
            onTrain={() => parsedOk && training.request(settings)}
            running={training.running}
            label={training.running ? 'training…' : 'Train'}
            progress={training.running ? training.progress : run ? 1 : 0}
            status={text}
          />
        </div>
      }
      readouts={readouts}
      caption="omai-engine's crf estimator (sklearn-crfsuite's interface) with crfppExtractor builds the attribute vocabulary of the training sentences (dropping strings seen fewer than f times, CRF++'s -f) and trains in a worker, one solver step at a time through its session. L-BFGS is the default solver; with c₁ > 0 the estimator runs OWL-QN, which minimises −log-likelihood + c₁‖λ‖₁ + c₂‖λ‖² with a pseudo-gradient and steps projected onto an orthant, so weights that cross zero stop there. SGD (CRFsuite's l2sgd) updates after every sentence with a calibrated, decaying rate, one epoch per step. CRF++'s -c C is the L2 strength c₂ = 1/(2C). The gradient norm is that of the pseudo-gradient for OWL-QN. Curves come from the session's tape (solver/objective, solver/gradient, solver/nonzeros)."
    >
      <div
        className="grid w-full grid-cols-1 gap-3 md:grid-cols-3"
        style={{ opacity: training.running && run ? 0.6 : 1 }}
      >
        <ResponsiveChart aspect={1.2} build={buildObjective} />
        <ResponsiveChart aspect={1.2} build={buildGradient} />
        <ResponsiveChart aspect={1.2} build={buildActive} />
      </div>
    </FigureFrame>
  )
}

// ── Weights ─────────────────────────────────────────────────────────────────────────────────────────────────────────

function WeightsFigure({ model }: { model: LinearChainCrf | null }) {
  // The unigram strings with the largest max_k |λ_u,k|, strongest at the top; and the weights of the plain B string.
  const best = useMemo(() => {
    if (!model) return null
    const rows = model.attributes.map((name, i) => {
      const w = Array.from({ length: K }, (_, k) => model.stateWeights[i * K + k] ?? 0)
      return { name, w, size: Math.max(...w.map(Math.abs)) }
    })
    return rows
      .sort((a, b) => b.size - a.size)
      .slice(0, TOP)
      .reverse()
  }, [model])
  const transitions = useMemo(() => {
    if (!model) return null
    const b = model.bigramAttributes.indexOf('B')
    if (b < 0) return null
    return Array.from({ length: K }, (_, i) =>
      Array.from({ length: K }, (_, k) => model.bigramWeights[b * K * K + i * K + k] ?? 0),
    )
  }, [model])
  const xs = useMemo(() => LABELS.map((_, k) => k), [])
  const labelFormat = (x: number) => LABELS[Math.round(x)] ?? ''
  const buildTop = useCallback(
    (fig: Figure) => {
      const z = best?.map((r) => r.w) ?? []
      const m = Math.max(1e-9, ...z.flat().map(Math.abs))
      const names = best?.map((r) => r.name) ?? []
      return cartesian(
        z.length
          ? [
              heatmap(z, {
                x: xs,
                y: names.map((_, i) => i),
                smooth: 'cells',
                centre: 0,
                range: [-m, m],
                label: 'λ',
                cellText: (value, r, c) => `${names[r] ?? ''} / ${LABELS[c] ?? ''}: ${fmt(value)}`,
              }),
            ]
          : [],
        {
          figure: fig,
          title: `largest weights λ (top ${names.length} strings)`,
          x: { label: 'label y_n', limits: [-0.5, K - 0.5], ticks: { interval: 1, rotate: 45 }, format: labelFormat },
          y: {
            label: 'feature string',
            limits: [-0.5, Math.max(0, names.length - 0.5)],
            ticks: { interval: 1 },
            format: (y: number) => names[Math.round(y)] ?? '',
          },
        },
      )
    },
    [best, xs],
  )
  const buildTransitions = useCallback(
    (fig: Figure) => {
      const z = transitions ?? []
      const m = Math.max(1e-9, ...z.flat().map(Math.abs))
      return cartesian(
        z.length
          ? [
              heatmap(z, {
                x: xs,
                y: xs,
                smooth: 'cells',
                centre: 0,
                range: [-m, m],
                label: 'λ',
                cellText: (value, r, c) => `${LABELS[r] ?? ''} → ${LABELS[c] ?? ''}: ${fmt(value)}`,
              }),
            ]
          : [],
        {
          figure: fig,
          title: transitions ? 'transition weights λ_B(i, k)' : 'no plain B template: no transitions',
          x: { label: 'label y_n', limits: [-0.5, K - 0.5], ticks: { interval: 1, rotate: 45 }, format: labelFormat },
          y: {
            label: 'previous y_n−1',
            limits: [-0.5, K - 0.5],
            ticks: { interval: 1 },
            format: labelFormat,
            inverse: true,
          },
          aspect: 'equal',
        },
      )
    },
    [transitions, xs],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="The learned weights"
      purpose="Each unigram string has one weight per label and the plain B template one weight per label pair: the strings with the largest weights are the evidence the tagger relies on, and the transitions encode tag grammar such as DET → NOUN."
      caption={`Left: the ${TOP} unigram strings with the largest max_k |λ_u,k| against the labels; positive weights favour a label, negative ones count against it. Right: the weights of the bigram string B, previous label i down the side and label k across, the log edge potential log Ψ(i, k) when B is the only bigram template. Both use a diverging scale with 0 at the midpoint.`}
    >
      {model ? (
        <div className="grid w-full grid-cols-1 gap-3 md:grid-cols-2">
          <ResponsiveChart aspect={0.9} build={buildTop} />
          <ResponsiveChart aspect={1} build={buildTransitions} />
        </div>
      ) : (
        <div className="py-10 text-center text-sm text-muted-foreground">Press Train in the figure above.</div>
      )}
    </FigureFrame>
  )
}

// ── The lattice ─────────────────────────────────────────────────────────────────────────────────────────────────────

function LatticeFigure({
  t,
  sentence,
  sentenceKey,
  inference,
  n,
  label,
  pinned,
  trained,
  onPin,
  onUnpin,
  decision,
  onDecision,
  children,
}: {
  t: Tokens
  sentence: TaggedSentence
  sentenceKey: string
  inference: Inference | null
  n: number
  label: number
  pinned: number | null
  trained: boolean
  onPin: (n: number, k: number) => void
  onUnpin: () => void
  decision: Decision
  onDecision: (d: Decision) => void
  children: ReactNode
}) {
  const N = sentence.rows.length
  const count = 2 * N + 2
  const pb = usePlayback(count, { fps: 60 })
  const { pause, seek } = pb
  useEffect(() => {
    pause()
    seek(0)
  }, [sentenceKey, pause, seek])
  const step = Math.min(pb.frame, count - 1)
  // 0: ψ only; 1 … N: α of positions < step; N + 1 … 2N: β of positions ≥ 2N − step; 2N + 1: marginals and the path.
  const alphaUpTo = Math.min(step, N)
  const betaFrom = step <= N ? N : Math.max(0, 2 * N - step)
  const final = step === count - 1
  const phase =
    step === 0
      ? 'potentials ψ_n'
      : step <= N
        ? `forward: α_${step - 1}`
        : step <= 2 * N
          ? `backward: β_${2 * N - step}`
          : 'marginals and the decided path'
  const psiMax = inference ? Math.max(1e-9, ...inference.logPsi.flat().map(Math.abs)) : 1
  const chosen = inference?.paths[decision] ?? null
  const other = inference?.paths[decision === 'viterbi' ? 'posterior' : 'viterbi'] ?? null
  const accuracy = chosen
    ? chosen.labels.filter((y, i) => y === sentence.labels[i]).length / chosen.labels.length
    : null
  const readouts: ReadoutItem[] = [
    { label: 'phase', value: phase },
    { label: 'log Z(x)', value: inference && step > N ? inference.logZ.toFixed(3) : '—' },
    { label: decisionName(decision), value: chosen && final ? chosen.labels.join(' ') : '—' },
    { label: 'gold tags', value: sentence.labels.join(' ') },
    { label: 'accuracy', value: accuracy !== null && final ? `${(100 * accuracy).toFixed(0)}%` : '—' },
    {
      label: 'Viterbi / posterior disagree at',
      value:
        inference && final
          ? inference.disagree.length === 0
            ? 'nowhere (the same path)'
            : inference.disagree
                .map((i) => `n = ${i} (${inference.paths.viterbi.labels[i]} / ${inference.paths.posterior.labels[i]})`)
                .join(', ')
          : '—',
    },
    {
      label: 'log score Σ log ψ + Σ log Ψ (Viterbi / posterior)',
      value:
        inference && final
          ? `${inference.paths.viterbi.logScore.toFixed(3)} / ${inference.paths.posterior.logScore.toFixed(3)}`
          : '—',
    },
    {
      label: 'expected correct Σ_n P(ŷ_n | x) (Viterbi / posterior)',
      value:
        inference && final
          ? `${inference.paths.viterbi.expected.toFixed(3)} / ${inference.paths.posterior.expected.toFixed(3)}`
          : '—',
    },
  ]
  const stamp = (s: number) =>
    s === 0 ? 'ψ only' : s <= N ? `α_${s - 1}` : s <= 2 * N ? `β_${2 * N - s}` : 'marginals + decision'
  return (
    <FigureFrame
      width="fill"
      height="auto"
      playback={pb}
      title="Inference on the lattice: forward–backward and Viterbi"
      purpose="The lattice has one node per position and label; forward messages α and backward messages β sweep along it, their product with ψ gives each label's marginal probability, and a decision rule picks a path: Viterbi the best whole sequence, marginal decoding the best label at each position."
      controls={
        <div className="flex w-full flex-col gap-3">
          <Row label="decision">
            <Select label="decode by" value={decision} onChange={(d: Decision) => onDecision(d)} options={DECISIONS} />
          </Row>
          <div className="w-full">
            <Player controller={pb} stamp={(f) => `step through the recursions · ${stamp(Math.min(f, count - 1))}`} />
          </div>
        </div>
      }
      readouts={readouts}
      caption={`Columns are positions n, rows labels k. Each node shows log ψ_n(k), the sum of the weights of the unigram strings firing there (shaded by its size, positive in the first palette colour). The player steps through omai-engine's forwardBackward on the chain of the CRF's potentials (crfChain), in the notation of Twomey et al. (2016): forward messages α_n = Ψ_n−1ᵀ γ_n−1 with γ_n = α_n ⊙ ψ_n, then backward messages β_n = Ψ_n δ_n+1 with δ_n+1 = β_n+1 ⊙ ψ_n+1, where Ψ is the edge potential of the bigram strings. The two bars in each node are α_n(k) and β_n(k), each normalised over k for display. At the last step the fill is the marginal P(y_n = k | x) ∝ α_n ⊙ ψ_n ⊙ β_n and the outlined nodes are the decided path: the Viterbi path (viterbi), or marginal decoding ŷ_n = argmax_k P(y_n = k | x) (crfPosteriorDecode). Viterbi maximises the joint probability of the whole labelling; marginal decoding maximises the expected number of correct labels Σ_n P(ŷ_n | x), and can string together labels whose transitions are improbable or even impossible. When the two differ, the other path is drawn dashed; the readouts give each path's log score (Viterbi's is the largest) and expected number of correct labels (the posterior path's is the largest). Click a node to pin it (click again or press Escape to unpin): the list below shows the features that make its potentials.${trained ? '' : ' The weights are 0 until the tagger is trained, so every label is equally likely.'}`}
    >
      {!inference ? (
        <div className="py-8 text-center text-sm text-muted-foreground">Fix the templates first.</div>
      ) : (
        <div className="flex flex-col gap-3">
          <div className="overflow-x-auto">
            <table className="border-separate border-spacing-1 text-xs">
              <thead>
                <tr>
                  <th />
                  {sentence.rows.map((r, m) => (
                    <th
                      key={m}
                      className="px-1 text-center font-mono font-medium"
                      style={m === n ? { color: t.fg, textDecoration: 'underline' } : undefined}
                    >
                      <div>{r[0]}</div>
                      <div className="text-[10px] font-normal text-muted-foreground">
                        n = {m} · {sentence.labels[m]}
                      </div>
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {LABELS.map((y, k) => (
                  <tr key={y}>
                    <th className="pr-1 text-right font-mono font-medium">{y}</th>
                    {sentence.rows.map((_, m) => {
                      const psi = inference.logPsi[m]?.[k] ?? 0
                      const onPath = final && chosen?.path[m] === k
                      const onOther = final && !onPath && other?.path[m] === k && chosen?.path[m] !== other?.path[m]
                      const p = inference.marginals[m]?.[k] ?? 0
                      const isPinned = m === n && k === label && pinned !== null
                      return (
                        <td key={m} className="p-0">
                          <button
                            type="button"
                            aria-label={`node ${m} ${y}`}
                            onClick={() => onPin(m, k)}
                            onKeyDown={(e) => e.key === 'Escape' && onUnpin()}
                            className="relative flex h-12 w-16 flex-col justify-between overflow-hidden rounded border border-border p-1 text-left"
                            style={{
                              ...(onPath ? { boxShadow: `0 0 0 2px ${t.fg}` } : {}),
                              ...(onOther ? { borderStyle: 'dashed', borderWidth: 2, borderColor: t.muted } : {}),
                              ...(isPinned ? { outline: `2px solid ${slot(t, 3)}`, outlineOffset: 2 } : {}),
                            }}
                          >
                            {final && (
                              <span
                                className="absolute inset-0"
                                style={{ background: slot(t, 2), opacity: 0.85 * p }}
                                aria-hidden
                              />
                            )}
                            <span
                              className="relative font-mono tabular-nums"
                              style={
                                final && p > 0.3
                                  ? undefined
                                  : {
                                      color: psi >= 0 ? slot(t, 0) : slot(t, 1),
                                      opacity: 0.4 + (0.6 * Math.abs(psi)) / psiMax,
                                    }
                              }
                            >
                              {psi.toFixed(2)}
                            </span>
                            <span className="relative flex flex-col gap-0.5">
                              <span className="h-1 rounded bg-muted">
                                {m < alphaUpTo && (
                                  <span
                                    className="block h-1 rounded"
                                    style={{
                                      width: `${100 * (inference.alpha[m]?.[k] ?? 0)}%`,
                                      background: slot(t, 3),
                                    }}
                                  />
                                )}
                              </span>
                              <span className="h-1 rounded bg-muted">
                                {m >= betaFrom && (
                                  <span
                                    className="block h-1 rounded"
                                    style={{ width: `${100 * (inference.beta[m]?.[k] ?? 0)}%`, background: slot(t, 4) }}
                                  />
                                )}
                              </span>
                            </span>
                            {final && (
                              <span className="relative text-right font-mono text-[10px] tabular-nums">
                                {p.toFixed(2)}
                              </span>
                            )}
                          </button>
                        </td>
                      )
                    })}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <div className="flex flex-wrap gap-4 text-xs text-muted-foreground">
            <span>
              <span className="mr-1 inline-block h-1 w-4 rounded" style={{ background: slot(t, 3) }} />
              α_n(k) (normalised)
            </span>
            <span>
              <span className="mr-1 inline-block h-1 w-4 rounded" style={{ background: slot(t, 4) }} />
              β_n(k) (normalised)
            </span>
            <span>
              <span className="mr-1 inline-block size-3 rounded" style={{ background: slot(t, 2) }} />
              P(y_n = k | x)
            </span>
            <span>
              outlined: the {decisionName(decision)} path; dashed: the{' '}
              {decisionName(decision === 'viterbi' ? 'posterior' : 'viterbi')} path where it differs; offset outline:
              the pinned node
            </span>
          </div>
          <div>{children}</div>
        </div>
      )}
    </FigureFrame>
  )
}
