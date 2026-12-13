/**
 * Views of a linear-chain CRF over CRF++ feature templates (omai-engine/text and omai-engine/pgm), shared by the CRF
 * pages: a template editor with presets and parse errors at their line; the CRF++ tabular picture of the cells a
 * template reads around a position; the feature strings firing at a position with their weights; the top features ×
 * labels and the transition weights as heatmaps; the training curves; and the optimiser's controls.
 */
import { useCallback, useMemo, type ReactNode } from 'react'
import type { LinearChainCrf } from 'omai-engine/pgm'
import {
  crfppFeatures,
  parseCrfppTemplate,
  type CrfppLine,
  type CrfppMacro,
  type CrfppTemplate,
  type FeatureFiring,
} from 'omai-engine/text'
import { cartesian, heatmap, lines } from 'omai-render/charts'
import type { Figure, Range } from 'omai-render/figure'
import { NumberField, ResponsiveChart, useTokens, useHeldRange, Select } from 'omai-render/react'
import { slot } from '@lab/kit/plot/data'
import {
  batchName,
  CRF_BATCHES,
  CRF_OPTIMISERS,
  crfOptimiserFields,
  usesBatches,
  type CrfOptimiserValue,
} from './optimiser'

/** A parsed template source: the template and its lines, or the error with its line (null when unknown). */
export type ParsedTemplates =
  | { readonly template: CrfppTemplate; readonly lines: readonly CrfppLine[]; readonly error: null }
  | {
      readonly template: null
      readonly lines: readonly CrfppLine[]
      readonly error: { readonly message: string; readonly line: number | null }
    }

/**
 * Parse a CRF++ template file (omai-engine `parseCrfppTemplate`) and, given a token table, check that every macro
 * reads a column it has (`crfppFeatures`); a syntax error keeps its line.
 */
export function parseTemplates(source: string, probe?: readonly (readonly string[])[]): ParsedTemplates {
  try {
    const template = parseCrfppTemplate(source)
    if (probe) crfppFeatures(template, probe)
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

const fmt = (v: number) => (v === 0 ? '0' : Math.abs(v) >= 100 ? v.toFixed(0) : v.toFixed(2))
const isMacro = (p: string | CrfppMacro): p is CrfppMacro => typeof p !== 'string'
const macrosOf = (lines: readonly CrfppLine[]) => lines.flatMap((l) => l.parts.filter(isMacro))
const chip = 'rounded-md border border-input px-2 py-0.5 text-xs hover:bg-muted'

// ── Template editor ──────────────────────────────────────────────────────────────────────────────────────────────────

/**
 * A CRF++ template editor: a monospace text area with line numbers, preset buttons, a summary of what was parsed, and
 * a parse error marked at its line.
 */
export function TemplateEditor({
  value,
  onChange,
  presets,
  parsed,
}: {
  value: string
  onChange: (source: string) => void
  presets: Readonly<Record<string, string>>
  parsed: ParsedTemplates
}) {
  const rows = value.split('\n')
  const t = parsed.template
  const macros = macrosOf(parsed.lines)
  const reach = Math.max(0, ...macros.map((m) => Math.abs(m.row)))
  const columns = macros.length ? Math.max(...macros.map((m) => m.col)) + 1 : 0
  return (
    <div className="flex w-full max-w-3xl flex-col gap-1.5">
      <div className="flex flex-wrap items-center gap-1.5 text-xs">
        <span className="text-muted-foreground">presets</span>
        {Object.entries(presets).map(([name, src]) => (
          <button
            key={name}
            type="button"
            className={`${chip} ${src === value ? 'border-foreground bg-muted font-semibold' : ''}`}
            aria-pressed={src === value}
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
      <div className={parsed.error ? 'text-xs text-destructive' : 'text-xs text-muted-foreground'} role="status">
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

// ── The CRF++ tabular picture ────────────────────────────────────────────────────────────────────────────────────────

/**
 * The input around position n as CRF++'s documentation draws it: one row per token (with `_B-k` / `_B+k` rows past
 * the ends), one column per attribute. The current row is marked; the cells the chosen template line reads are
 * outlined and labelled with their macro %x[r,c]. Clicking a token row moves the position there.
 */
export function TemplateCells({
  rows,
  columns,
  n,
  parsed,
  template,
  onPosition,
}: {
  rows: readonly (readonly string[])[]
  columns: readonly string[]
  n: number
  parsed: ParsedTemplates
  /** Index into `parsed.lines` of the template line whose cells are outlined. */
  template: number
  onPosition: (n: number) => void
}) {
  const line = parsed.lines[template]
  const reach = Math.max(2, ...macrosOf(parsed.lines).map((m) => Math.abs(m.row)))
  const read = new Map<string, string>()
  line?.parts.filter(isMacro).forEach((m) => read.set(`${n + m.row}:${m.col}`, `%x[${m.row},${m.col}]`))
  const at = Array.from({ length: 2 * reach + 1 }, (_, i) => n - reach + i)
  return (
    <table className="w-full border-collapse font-mono text-xs">
      <thead>
        <tr className="text-left text-muted-foreground">
          <th className="py-0.5 pr-2 font-medium">r</th>
          {columns.map((c, j) => (
            <th key={c} className="py-0.5 pr-2 font-medium">
              {c} <span className="text-muted-foreground/70">(col {j})</span>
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
              className={`border-t border-border ${i === n ? 'bg-muted font-semibold' : ''} ${inside ? 'cursor-pointer' : 'text-muted-foreground'}`}
            >
              <td className="py-0.5 pr-2 text-muted-foreground">{i - n > 0 ? `+${i - n}` : i - n}</td>
              {columns.map((_, j) => {
                const label = read.get(`${i}:${j}`)
                const cell = i < 0 ? `_B${i}` : i >= rows.length ? `_B+${i - rows.length + 1}` : (rows[i]?.[j] ?? '')
                return (
                  <td key={j} className="py-0.5 pr-2">
                    <span
                      className={`inline-block rounded px-1 ${label ? 'outline-2 outline-primary' : ''} ${!inside && !label ? 'opacity-50' : ''}`}
                    >
                      {cell}
                    </span>
                    {label && <span className="ml-1 text-[10px] text-primary">{label}</span>}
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

// ── Firing features ──────────────────────────────────────────────────────────────────────────────────────────────────

/** Where each string sits in a model's weights: state rows by attribute, bigram blocks by edge attribute. */
function weightIndex(model: LinearChainCrf) {
  return {
    unigram: new Map(model.attributes.map((a, i) => [a, i])),
    bigram: new Map(model.bigramAttributes.map((a, i) => [a, i])),
  }
}

/**
 * The strings firing at position n (omai-engine `fireFeatures`), each conjoined with the label k (and, for bigram
 * strings, the previous label i) as `U01:the/DET` or `B/DET→NOUN`, with its weight λ in the model. Their sums are
 * log ψ_n(k) and log Ψ_n−1(i, k). Strings the model does not know are struck through. Clicking a row picks its
 * template line.
 */
export function FiringFeatureList({
  firings,
  model,
  label,
  previous,
  trained,
  template,
  parsed,
  onTemplate,
}: {
  firings: readonly FeatureFiring[]
  /** The model whose weights are shown (its labels name k and i). */
  model: LinearChainCrf | null
  /** k, the label of the cell. */
  label: number
  /** i, the previous label for bigram strings (null at n = 0). */
  previous: number | null
  trained: boolean
  /** Index into `parsed.lines` of the highlighted template line. */
  template: number
  parsed: ParsedTemplates
  onTemplate: (t: number) => void
}) {
  const t = useTokens()
  const index = useMemo(() => (model ? weightIndex(model) : null), [model])
  const labels = model?.labels ?? []
  const K = labels.length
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
      f.kind === 'U' ? `${f.feature}/${labels[label]}` : `${f.feature}/${labels[previous ?? 0]}→${labels[label]}`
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
              className={`cursor-pointer border-t border-border ${r.line === template ? 'bg-muted' : ''}`}
            >
              <td className={`py-0.5 pr-2 font-mono ${r.seen ? '' : 'text-muted-foreground line-through'}`}>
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
        Σ unigram weights = log ψ_n({labels[label]}) = {trained ? fmt(uni) : '—'}
        {previous !== null && (
          <>
            {' '}
            · Σ bigram weights = log Ψ_n−1({labels[previous]}, {labels[label]}) = {trained ? fmt(bi) : '—'}
          </>
        )}
        . Struck-through strings were not seen in training (or fell below -f) and fire nothing.
      </div>
    </div>
  )
}

// ── Weights ──────────────────────────────────────────────────────────────────────────────────────────────────────────

/** Labels at the integer positions of a value axis. */
const labelAxis = (names: readonly string[], rotate = 0) => ({
  limits: [-0.5, names.length - 0.5] as const,
  ticks: { interval: 1, ...(rotate ? { rotate } : {}) },
  format: (v: number) => (Number.isInteger(v) ? (names[v] ?? '') : ''),
})

/** A symmetric colour range about zero for signed weights. */
const symmetric = (z: readonly (readonly number[])[]): Range => {
  const m = Math.max(1e-9, ...z.flat().map(Math.abs))
  return [-m, m]
}

/**
 * The top unigram strings by max_k |λ_{u,k}| as a strings × labels heatmap, and the transition weights (the plain
 * label-pair weights, else those of the bare `B` bigram string), both on a diverging scale about zero. The rankings
 * are read from the model's weight arrays (omai-engine has no top-features helper).
 */
export function CrfWeightPlots({ model, top = 16 }: { model: LinearChainCrf; top?: number }) {
  const labels = model.labels
  const K = labels.length
  const best = useMemo(() => {
    const rows = model.attributes.map((name, i) => {
      const w = Array.from({ length: K }, (_, k) => model.stateWeights[i * K + k] ?? 0)
      return { name, w, size: Math.max(...w.map(Math.abs)) }
    })
    // Largest at the top: heatmap row 0 is the bottom.
    return rows
      .sort((a, b) => b.size - a.size)
      .slice(0, top)
      .reverse()
  }, [model, K, top])
  const transitions = useMemo(() => {
    if (model.transitionWeights.length === K * K)
      return Array.from({ length: K }, (_, i) =>
        Array.from({ length: K }, (_, k) => model.transitionWeights[i * K + k] ?? 0),
      )
    const b = model.bigramAttributes.indexOf('B')
    if (b < 0) return null
    return Array.from({ length: K }, (_, i) =>
      Array.from({ length: K }, (_, k) => model.bigramWeights[b * K * K + i * K + k] ?? 0),
    )
  }, [model, K])
  const xs = useMemo(() => labels.map((_, k) => k), [labels])
  const strings = useMemo(() => best.map((b) => b.name), [best])
  const buildTop = useCallback(
    (fig: Figure) => {
      const z = best.map((b) => b.w)
      return cartesian(
        z.length
          ? [heatmap(z, { x: xs, y: strings.map((_, i) => i), centre: 0, range: symmetric(z), label: 'λ' })]
          : [],
        {
          figure: fig,
          title: `largest weights λ (top ${best.length} strings)`,
          x: { label: 'label y_n', ...labelAxis(labels, 45) },
          y: { label: 'feature string', ...labelAxis(strings) },
        },
      )
    },
    [best, xs, strings, labels],
  )
  const buildTransitions = useCallback(
    (fig: Figure) => {
      // Previous label i down the side (row 0 at the top), label k across.
      const z = transitions ? [...transitions].reverse() : []
      return cartesian(z.length ? [heatmap(z, { x: xs, y: xs, centre: 0, range: symmetric(z), label: 'λ' })] : [], {
        figure: fig,
        title: transitions ? 'transition weights λ_B(i, k)' : 'no plain B template: no transitions',
        x: { label: 'label y_n', ...labelAxis(labels, 45) },
        y: { label: 'previous y_n−1', ...labelAxis([...labels].reverse()) },
      })
    },
    [transitions, xs, labels],
  )
  return (
    <div className="grid gap-3 md:grid-cols-2">
      <ResponsiveChart aspect={1} build={buildTop} />
      <ResponsiveChart aspect={1} build={buildTransitions} />
    </div>
  )
}

// ── Training curves ──────────────────────────────────────────────────────────────────────────────────────────────────

/** The training history the curves draw, one value per step (e.g. the `solver/…` metrics of the crf estimator's run). */
export type CrfHistory = {
  readonly objective: readonly number[]
  readonly nll: readonly number[]
  readonly gradNorm: readonly number[]
  readonly active: readonly number[]
}

/** The finite extent of some arrays (positive values only for a log axis), or a fallback. */
function extentOf(arrays: readonly (readonly number[])[], positive: boolean, fallback: Range): Range {
  let lo = Number.POSITIVE_INFINITY
  let hi = Number.NEGATIVE_INFINITY
  for (const a of arrays)
    for (const v of a) {
      if (!Number.isFinite(v) || (positive && v <= 0)) continue
      lo = Math.min(lo, v)
      hi = Math.max(hi, v)
    }
  return Number.isFinite(lo) ? [lo, hi === lo ? lo + 1 : hi] : fallback
}

/**
 * NLL (and the full objective), the (pseudo-)gradient norm on a log axis, and the non-zero weights, per step. The y
 * axes only grow within a run (`runKey` starts them again), so a run in progress does not make them jump.
 */
export function CrfTrainingPlots({
  history,
  maxSteps,
  stepLabel = 'iteration',
  runKey,
  extra,
}: {
  history: CrfHistory | null
  maxSteps: number
  stepLabel?: string
  runKey: string | number
  /** Shown under the curves (e.g. a note on the run). */
  extra?: ReactNode
}) {
  const t = useTokens()
  const key = String(runKey)
  const x = useMemo(() => (history ? history.nll.map((_, i) => i) : []), [history])
  const nll = useHeldRange(history ? [0, extentOf([history.objective, history.nll], false, [0, 1])[1]] : [0, 1], key)
  const grad = useHeldRange(history ? extentOf([history.gradNorm], true, [1e-3, 1]) : [1e-3, 1], key)
  const active = useHeldRange(history ? [0, extentOf([history.active], false, [0, 1])[1]] : [0, 1], key)
  const stepX = useMemo(
    () => ({
      label: stepLabel,
      limits: [0, Math.max(1, maxSteps)] as const,
      format: (v: number) => (Number.isInteger(v) ? String(v) : ''),
    }),
    [stepLabel, maxSteps],
  )
  const buildObjective = useCallback(
    (fig: Figure) =>
      cartesian(
        history
          ? [
              lines([
                { name: 'objective L(λ)', x, y: [...history.objective], colour: slot(t, 0), width: 2 },
                { name: '−log-likelihood', x, y: [...history.nll], colour: slot(t, 0), dash: 'dashed' },
              ]),
            ]
          : [],
        { figure: fig, title: 'training objective', x: stepX, y: { label: 'nats', limits: nll } },
      ),
    [history, x, t, stepX, nll],
  )
  const buildGradient = useCallback(
    (fig: Figure) =>
      cartesian(
        history
          ? [
              lines([
                {
                  name: '‖∇L‖ (pseudo-gradient for OWL-QN)',
                  x,
                  y: [...history.gradNorm],
                  colour: slot(t, 1),
                  width: 2,
                },
              ]),
            ]
          : [],
        { figure: fig, title: 'gradient norm', x: stepX, y: { label: '‖∇‖ (log)', scale: 'log', limits: grad } },
      ),
    [history, x, t, stepX, grad],
  )
  const buildActive = useCallback(
    (fig: Figure) =>
      cartesian(
        history ? [lines([{ name: 'non-zero λ', x, y: [...history.active], colour: slot(t, 2), width: 2 }])] : [],
        { figure: fig, title: 'active weights', x: stepX, y: { label: 'non-zero weights', limits: active } },
      ),
    [history, x, t, stepX, active],
  )
  return (
    <div className="flex w-full flex-col gap-2">
      <div className="grid gap-3 md:grid-cols-3">
        <ResponsiveChart aspect={1.3} build={buildObjective} />
        <ResponsiveChart aspect={1.3} build={buildGradient} />
        <ResponsiveChart aspect={1.3} build={buildActive} />
      </div>
      {extra}
    </div>
  )
}

// ── Optimiser controls ───────────────────────────────────────────────────────────────────────────────────────────────

/**
 * The controls of a CRF's optimiser (./optimiser.ts): the optimiser, then the number fields it reads (CRF++'s `-c`,
 * c₁ and c₂, the step size) and, for SGD and Adam, the batch size, whose label names what a sequence is (`unit`).
 */
export function CrfOptimiserControls({
  value,
  onChange,
  label = 'optimiser',
  unit = 'sequences',
}: {
  value: CrfOptimiserValue
  onChange: (next: CrfOptimiserValue) => void
  label?: string
  unit?: string
}) {
  return (
    <div className="flex flex-wrap items-end gap-3" role="group" aria-label={label}>
      <Select
        label={label}
        value={value.optimiser}
        options={CRF_OPTIMISERS}
        onChange={(optimiser) => onChange({ ...value, optimiser })}
      />
      {crfOptimiserFields(value.optimiser).map((f) => (
        <NumberField
          key={f.key}
          label={f.label}
          value={value[f.key]}
          onChange={(v) => onChange({ ...value, [f.key]: v })}
          min={f.min}
          log={f.log ?? false}
          ladder={f.ladder}
          slider={false}
        />
      ))}
      {usesBatches(value.optimiser) && (
        <Select
          label={`batch size (${unit})`}
          value={value.batchSize}
          options={CRF_BATCHES.map((b) => ({ value: b, label: b === 0 ? `full (all ${unit})` : batchName(b) }))}
          onChange={(batchSize) => onChange({ ...value, batchSize })}
        />
      )}
    </div>
  )
}
