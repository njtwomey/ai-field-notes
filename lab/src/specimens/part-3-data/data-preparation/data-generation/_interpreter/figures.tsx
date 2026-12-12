/**
 * A dataset from code: a short JavaScript program defining `make(...)` runs in a worker with a prelude of omai-engine
 * calls (./program.ts), its parameters get controls from the signature and JSDoc, and a linear model (omai
 * `linearModel`: least squares, or logistic with the binomial family) is refitted on every run.
 */
import { useCallback, useMemo, useState } from 'react'
import { linearModel } from 'omai-engine/linear'
import { toArray } from 'omai-engine/tensor'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { workerStage } from 'omai-render/producer'
import { FigureFrame, NumberField, ResponsiveChart, Select, Toggle, useJob, useTokens } from 'omai-render/react'
import { formatValue } from '@lab/views/format'
import { entryParams, PRELUDE_REFERENCE, type ProgramInput, type ProgramResult } from './program'

const createWorker = () => new Worker(new URL('./program.worker.ts', import.meta.url), { type: 'module' })

const REGRESSION = `seed(7)

/**
 * @param {int} n [20, 1000] number of points
 * @param {real} noise [0, 2] noise standard deviation
 */
function make(n = 200, noise = 0.3) {
  const x = array.linspace(0, 6, n)
  const e = random.normal(n)
  const y = x.map((v, i) => 1.5 * v + 2 * math.sin(v) + noise * e[i])
  return [x, y]
}
`

const CLASSIFICATION = `seed(3)

/**
 * Two Gaussian clouds in the plane, labelled 0 and 1.
 * @param {int} n [20, 1000] number of points
 * @param {real} gap [0, 5] distance between the class means along x₁
 */
function make(n = 160, gap = 2.5) {
  const labels = random.bernoulli(0.5, n)
  const x1 = random.normal(n).map((z, i) => z + gap * labels[i])
  const x2 = random.normal(n).map((z, i) => z + 0.6 * gap * labels[i])
  const X = array.stack([x1, x2], 1)
  return [X, labels]
}
`

const EXAMPLES: Record<'regression' | 'classification', { label: string; code: string }> = {
  regression: { label: 'regression: return [x, y]', code: REGRESSION },
  classification: { label: 'two classes: return [X, labels]', code: CLASSIFICATION },
}
type ExampleKey = keyof typeof EXAMPLES

type Fit =
  | {
      kind: 'regression'
      x: number[]
      y: number[]
      line: { x: number[]; y: number[] }
      slope: number
      intercept: number
      r2: number
      sd: number
    }
  | {
      kind: 'classification'
      x1: number[]
      x2: number[]
      labels: number[]
      boundary: { x: number[]; y: number[] }
      weights: number[]
      intercept: number
      accuracy: number
    }

const isNumbers = (v: unknown): v is number[] => Array.isArray(v) && v.every((x) => typeof x === 'number')
const isRows = (v: unknown): v is number[][] => Array.isArray(v) && v.every((r) => isNumbers(r) && r.length === 2)
const numbers = (t: Parameters<typeof toArray>[0]) => (toArray(t) as number[]).map(Number)

/** The program's result checked against the example's contract, and the model fitted to it. */
function fitResult(kind: ExampleKey, value: unknown): Fit {
  if (!Array.isArray(value) || value.length !== 2)
    throw new Error(`make() should return a pair: ${kind === 'regression' ? '[x, y]' : '[X, labels]'}`)
  const [a, b] = value as unknown[]
  if (kind === 'regression') {
    if (!isNumbers(a) || !isNumbers(b) || a.length !== b.length || a.length < 3)
      throw new Error('[x, y] should be two arrays of numbers of the same length (at least 3)')
    const model = linearModel({ family: 'gaussian' }).fit({ x: a.map((v) => [v]), y: b })
    const slope = [...model.params.coef][0] ?? 0
    const intercept = Number(model.params.intercept)
    const lo = Math.min(...a)
    const hi = Math.max(...a)
    const yhat = numbers(model.predict(a.map((v) => [v])))
    const ybar = b.reduce((s, v) => s + v, 0) / b.length
    const tss = b.reduce((s, v) => s + (v - ybar) ** 2, 0)
    const rss = b.reduce((s, v, i) => s + (v - (yhat[i] ?? 0)) ** 2, 0)
    return {
      kind,
      x: a,
      y: b,
      line: { x: [lo, hi], y: [intercept + slope * lo, intercept + slope * hi] },
      slope,
      intercept,
      r2: 1 - rss / tss,
      sd: Math.sqrt(rss / Math.max(1, b.length - 2)),
    }
  }
  if (!isRows(a) || !isNumbers(b) || a.length !== b.length || !b.every((v) => v === 0 || v === 1))
    throw new Error('[X, labels] should be rows [x1, x2] and labels 0 or 1, one per row')
  if (new Set(b).size < 2) throw new Error('labels should contain both classes')
  // A small ridge penalty keeps the fit finite when the classes are separable.
  const model = linearModel({ family: 'binomial', alpha: 1e-3 }).fit({ x: a, y: b })
  const [w1 = 0, w2 = 0] = [...model.params.coef]
  const intercept = Number(model.params.intercept)
  const x1 = a.map((r) => r[0] ?? 0)
  const x2 = a.map((r) => r[1] ?? 0)
  const accuracy =
    b.reduce(
      (s: number, v, i) => s + ((w1 * (x1[i] ?? 0) + w2 * (x2[i] ?? 0) + intercept > 0 ? 1 : 0) === v ? 1 : 0),
      0,
    ) / b.length
  // The boundary w·x + b = 0, drawn across the data and clipped to its vertical extent.
  const [lo, hi] = [Math.min(...x1), Math.max(...x1)]
  const [ylo, yhi] = [Math.min(...x2), Math.max(...x2)]
  const boundary: { x: number[]; y: number[] } = { x: [], y: [] }
  for (let k = 0; k <= 100; k++) {
    const u = lo + ((hi - lo) * k) / 100
    const v = -(intercept + w1 * u) / w2
    if (v >= ylo && v <= yhi) {
      boundary.x.push(u)
      boundary.y.push(v)
    }
  }
  return { kind, x1, x2, labels: b, boundary, weights: [w1, w2], intercept, accuracy }
}

/** The prelude's namespaces and members, with each one's signature and doc. */
function PreludeReference() {
  const count = PRELUDE_REFERENCE.reduce((s, n) => s + n.members.length, 0)
  return (
    <details className="group rounded-md border bg-card text-xs">
      <summary className="cursor-pointer px-3 py-2 text-muted-foreground select-none">
        Prelude reference: {count} functions in {PRELUDE_REFERENCE.length} namespaces, plus seed(s)
      </summary>
      <div className="flex flex-col gap-1 border-t px-3 py-2">
        {PRELUDE_REFERENCE.map((n) => (
          <details key={n.name}>
            <summary className="cursor-pointer py-0.5 select-none">
              <span className="font-mono font-medium">{n.name}</span>{' '}
              <span className="text-muted-foreground">
                · {n.members.length} · {n.doc}
              </span>
            </summary>
            <ul className="my-1 ml-4 flex flex-col gap-0.5">
              {n.members.map((e) => (
                <li key={e.name} className="grid grid-cols-[minmax(14rem,auto)_1fr] gap-3">
                  <span className="font-mono">{e.signature}</span>
                  <span className="text-muted-foreground">{e.doc}</span>
                </li>
              ))}
            </ul>
          </details>
        ))}
      </div>
    </details>
  )
}

/** The editor, the program's run in a worker, and the fitted model. */
export function DatasetFromCode() {
  const t = useTokens()
  const [example, setExample] = useState<ExampleKey>('regression')
  const [code, setCode] = useState<string>(EXAMPLES.regression.code)
  const [seed, setSeed] = useState(0)
  const [auto, setAuto] = useState(true)
  // With auto-run off, the program runs only on the Run button (or Mod-Enter): `submitted` is what was run.
  const [submitted, setSubmitted] = useState({ code: EXAMPLES.regression.code, at: 0 })
  const source = auto ? code : submitted.code

  // The entry's parameters as controls (from the signature and JSDoc of make()).
  const params = useMemo(() => entryParams(source), [source])
  const [argValues, setArgValues] = useState<Record<string, number>>({})
  const args = params.map((p) => Math.min(p.max, Math.max(p.min, argValues[p.name] ?? p.value)))
  const input: ProgramInput = { code: source, seed, args }
  const job = useJob<ProgramResult>({
    inputs: [source, seed, args.join(','), submitted.at],
    stages: [workerStage<ProgramInput, ProgramResult>({ name: 'running', createWorker, input: () => input })],
  })
  const result = job.result

  const fitted = useMemo((): { fit: Fit | null; error: string | null } => {
    if (!result) return { fit: null, error: null }
    if (!result.ok) return { fit: null, error: result.error }
    try {
      return { fit: fitResult(example, result.value), error: null }
    } catch (err) {
      return { fit: null, error: err instanceof Error ? err.message : String(err) }
    }
  }, [result, example])

  // The last good fit stays drawn while the program has an error (state adjusted during render, React's pattern).
  const [lastGood, setLastGood] = useState<Fit | null>(null)
  if (fitted.fit && fitted.fit !== lastGood) setLastGood(fitted.fit)
  const fit = lastGood?.kind === example ? lastGood : null

  const pick = (k: ExampleKey) => {
    setExample(k)
    setCode(EXAMPLES[k].code)
    setArgValues({})
    setSubmitted({ code: EXAMPLES[k].code, at: submitted.at + 1 })
  }
  const runNow = () => setSubmitted({ code, at: submitted.at + 1 })

  const build = useCallback(
    (fig: Figure) => {
      const layers =
        fit?.kind === 'regression'
          ? [
              points([{ name: 'data', x: fit.x, y: fit.y, colour: t.muted, size: 4 }]),
              lines([{ name: 'least-squares line', x: fit.line.x, y: fit.line.y, colour: t.tab0 }]),
            ]
          : fit?.kind === 'classification'
            ? [
                points(
                  [0, 1].map((c) => ({
                    name: `label ${c}`,
                    x: fit.x1.filter((_, i) => fit.labels[i] === c),
                    y: fit.x2.filter((_, i) => fit.labels[i] === c),
                    colour: c === 0 ? t.tab0 : t.tab1,
                    size: 5,
                  })),
                ),
                lines([
                  { name: 'decision boundary p = ½', x: fit.boundary.x, y: fit.boundary.y, colour: t.fg, width: 2 },
                ]),
              ]
            : []
      return cartesian(layers, {
        figure: fig,
        x: { label: example === 'regression' ? 'x' : 'x₁' },
        y: { label: example === 'regression' ? 'y' : 'x₂' },
      })
    },
    [fit, example, t],
  )

  const status = job.phase === 'running' ? 'running…' : fitted.error ? null : result?.ok ? 'ok' : ''

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Interpreter: a dataset from code"
      purpose="A short JavaScript program makes the data; the same program and seed always give the same draws, and the model is refitted on every run."
      controls={
        <>
          <Select
            label="example"
            value={example}
            onChange={pick}
            options={(Object.keys(EXAMPLES) as ExampleKey[]).map((k) => ({ value: k, label: EXAMPLES[k].label }))}
          />
          <NumberField label="run seed" value={seed} onChange={setSeed} min={0} max={9999} step={1} integer />
          <Toggle label="run as you type" value={auto} onChange={setAuto} />
          <button
            type="button"
            className="rounded-md border border-input px-3 py-1 text-xs font-medium hover:bg-muted"
            onClick={runNow}
          >
            Run (⌘↵)
          </button>
        </>
      }
      readouts={
        fit?.kind === 'regression'
          ? [
              { label: 'slope', value: formatValue(fit.slope) },
              { label: 'intercept', value: formatValue(fit.intercept) },
              { label: 'R²', value: formatValue(fit.r2) },
              { label: 'σ̂', value: formatValue(fit.sd) },
              { label: 'n', value: fit.x.length },
            ]
          : fit?.kind === 'classification'
            ? [
                { label: 'w', value: `[${fit.weights.map((w) => formatValue(w)).join(', ')}]` },
                { label: 'b', value: formatValue(fit.intercept) },
                { label: 'training accuracy', value: formatValue(fit.accuracy) },
                { label: 'n', value: fit.labels.length },
              ]
            : []
      }
      caption="Edit the program: the prelude (reference below the editor) has seed, math, array, random and stats, built on omai-engine calls. The parameters of make() get controls from its signature: an integer default is an int, a decimal a real, and a JSDoc @param {int} n [20, 1000] line sets the type and range. Changing the run seed changes every draw; seed(…) inside the program keys it further. The program runs in a worker that is stopped when the program changes, so a runaway loop is stopped by the next edit. The line is omai linearModel's least-squares fit; the boundary is its logistic fit (binomial family, a 0.001 ridge penalty)."
    >
      <div className="mb-3 flex flex-col gap-2 text-left">
        <textarea
          aria-label="Program"
          value={code}
          onChange={(e) => setCode(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === 'Enter' && (e.metaKey || e.ctrlKey)) {
              e.preventDefault()
              runNow()
            }
          }}
          spellCheck={false}
          rows={14}
          className="w-full rounded-md border border-input bg-transparent px-2 py-1 font-mono text-xs"
        />
        {params.length > 0 && (
          <div className="flex flex-col gap-1.5">
            <div className="text-xs text-muted-foreground">
              parameters of <span className="font-mono">make()</span>, from its signature and JSDoc
            </div>
            <div className="grid grid-cols-[repeat(auto-fill,minmax(14rem,1fr))] items-end gap-x-6 gap-y-3">
              {params.map((p, i) => (
                <NumberField
                  key={`${p.name}-${p.type}-${p.min}-${p.max}`}
                  label={p.doc ? `${p.name}: ${p.doc}` : p.name}
                  value={args[i] ?? p.value}
                  onChange={(v) => setArgValues((old) => ({ ...old, [p.name]: v }))}
                  min={p.min}
                  max={p.max}
                  step={p.type === 'int' ? 1 : (p.max - p.min) / 100}
                  integer={p.type === 'int'}
                />
              ))}
            </div>
          </div>
        )}
        {fitted.error ? (
          <span className="text-xs text-destructive">{fitted.error}</span>
        ) : (
          <span className="text-xs text-muted-foreground">{status}</span>
        )}
        <PreludeReference />
      </div>
      <ResponsiveChart aspect={720 / 280} build={build} />
    </FigureFrame>
  )
}
