/**
 * A small program runner for the dataset-from-code figure: a JavaScript program defining `make(...)` runs with a
 * prelude of omai-engine calls (seeded random draws, arrays, maths and statistics), and the parameters of `make` are
 * read from its signature and JSDoc so the figure can give them controls. It runs in a worker (./program.worker.ts),
 * which the page terminates when the program changes, so a runaway loop never blocks the page.
 */
import { bernoulli, foldIn, key, normal, split, uniform, type Key } from 'omai-engine/random'
import { mean, median, quantile, std, variance } from 'omai-engine/stats'
import { arange, linspace, stack, tensor, toArray, toFlat } from 'omai-engine/tensor'

/** One documented member of the prelude. */
export interface PreludeEntry {
  readonly name: string
  readonly signature: string
  readonly doc: string
}

/** The prelude's namespaces and members, for the reference under the editor. */
export const PRELUDE_REFERENCE: readonly { name: string; doc: string; members: readonly PreludeEntry[] }[] = [
  {
    name: 'random',
    doc: 'seeded draws (omai-engine/random); every call takes a fresh key split from the program seed',
    members: [
      { name: 'normal', signature: 'normal(n, loc = 0, scale = 1)', doc: 'n Gaussian draws' },
      { name: 'uniform', signature: 'uniform(n, low = 0, high = 1)', doc: 'n uniform draws' },
      { name: 'bernoulli', signature: 'bernoulli(p, n)', doc: 'n draws of 0 or 1, 1 with probability p' },
    ],
  },
  {
    name: 'array',
    doc: 'arrays (omai-engine/tensor), returned as plain numbers',
    members: [
      { name: 'linspace', signature: 'linspace(start, stop, n)', doc: 'n evenly spaced numbers, both ends included' },
      { name: 'arange', signature: 'arange(start, stop, step = 1)', doc: 'numbers from start up to stop (excluded)' },
      {
        name: 'stack',
        signature: 'stack(columns, axis = 0)',
        doc: 'arrays stacked as rows (axis 0) or columns (axis 1)',
      },
    ],
  },
  {
    name: 'stats',
    doc: 'summaries (omai-engine/stats)',
    members: [
      { name: 'mean', signature: 'mean(xs)', doc: 'the mean' },
      { name: 'median', signature: 'median(xs)', doc: 'the median' },
      { name: 'std', signature: 'std(xs)', doc: 'the standard deviation (ddof 0)' },
      { name: 'variance', signature: 'variance(xs)', doc: 'the variance (ddof 0)' },
      { name: 'quantile', signature: 'quantile(xs, q)', doc: 'the q-quantile' },
    ],
  },
  { name: 'math', doc: "JavaScript's Math (sin, cos, exp, log, sqrt, PI, …)", members: [] },
]

/** A parameter of `make`: its name, type, default and range (from the JSDoc `@param {int} n [lo, hi] doc` line). */
export interface EntryParam {
  readonly name: string
  readonly type: 'int' | 'real'
  readonly value: number
  readonly min: number
  readonly max: number
  readonly doc: string
}

/** The parameters of the program's `make` function: names and defaults from the signature, types and ranges from JSDoc. */
export function entryParams(code: string): EntryParam[] {
  const sig = /function\s+make\s*\(([^)]*)\)/u.exec(code)
  if (!sig) return []
  const docs = new Map<string, { type: 'int' | 'real'; lo?: number; hi?: number; doc: string }>()
  for (const m of code.matchAll(
    /@param\s+\{(int|real)\}\s+(\w+)\s*(?:\[\s*(-?[\d.]+)\s*,\s*(-?[\d.]+)\s*\])?\s*(.*)/gu,
  )) {
    const [, type, name, lo, hi, doc] = m
    if (!name) continue
    docs.set(name, {
      type: type === 'int' ? 'int' : 'real',
      ...(lo !== undefined ? { lo: Number(lo) } : {}),
      ...(hi !== undefined ? { hi: Number(hi) } : {}),
      doc: (doc ?? '').trim(),
    })
  }
  const out: EntryParam[] = []
  for (const part of (sig[1] ?? '').split(',')) {
    const [rawName, rawDefault] = part.split('=').map((s) => s.trim())
    if (!rawName || rawDefault === undefined) continue
    const value = Number(rawDefault)
    if (!Number.isFinite(value)) continue
    const d = docs.get(rawName)
    const type = d?.type ?? (Number.isInteger(value) && !rawDefault.includes('.') ? 'int' : 'real')
    const span = Math.max(1, Math.abs(value))
    out.push({
      name: rawName,
      type,
      value,
      min: d?.lo ?? (value >= 0 ? 0 : value - 2 * span),
      max: d?.hi ?? value + 2 * span,
      doc: d?.doc ?? '',
    })
  }
  return out
}

/** The input of a run: the program, the run seed and the arguments of `make` in order. */
export interface ProgramInput {
  readonly code: string
  readonly seed: number
  readonly args: readonly number[]
}

export type ProgramResult =
  { readonly ok: true; readonly value: unknown } | { readonly ok: false; readonly error: string }

const flat = (t: Parameters<typeof toFlat>[0]) => Array.from(toFlat(t), Number)

/** Run a program: define its functions with the prelude in scope, then call `make(...args)`. */
export function runProgram(input: ProgramInput): ProgramResult {
  const base = key(input.seed)
  let current: Key = base
  const next = (): Key => {
    const [a, b] = split(current)
    current = a ?? current
    return b ?? current
  }
  const prelude = {
    seed: (s: number) => {
      current = foldIn(base, Math.abs(Math.trunc(s)) >>> 0)
    },
    math: Math,
    random: {
      normal: (n: number, loc = 0, scale = 1) => flat(normal(next(), [n], { loc, scale })),
      uniform: (n: number, low = 0, high = 1) => flat(uniform(next(), [n], { low, high })),
      bernoulli: (p: number, n: number) => flat(bernoulli(next(), p, [n])),
    },
    array: {
      linspace: (start: number, stop: number, n: number) => flat(linspace(start, stop, n)),
      arange: (start: number, stop: number, step = 1) => flat(arange(start, stop, step)),
      stack: (columns: readonly (readonly number[])[], axis = 0) =>
        toArray(
          stack(
            columns.map((c) => tensor([...c])),
            axis,
          ),
        ),
    },
    stats: {
      mean: (xs: readonly number[]) => mean(tensor([...xs])),
      median: (xs: readonly number[]) => median(tensor([...xs])),
      std: (xs: readonly number[]) => std(tensor([...xs])),
      variance: (xs: readonly number[]) => variance(tensor([...xs])),
      quantile: (xs: readonly number[], q: number) => quantile(tensor([...xs]), q),
    },
  }
  try {
    const names = Object.keys(prelude)
    const body = `"use strict";\n${input.code}\nif (typeof make !== 'function') throw new Error('define a function make(...)');\nreturn make(...__args);`
    // eslint-disable-next-line @typescript-eslint/no-implied-eval
    const program = new Function(...names, '__args', body) as (...xs: unknown[]) => unknown
    const value = program(...names.map((n) => prelude[n as keyof typeof prelude]), input.args)
    return { ok: true, value }
  } catch (err) {
    return { ok: false, error: err instanceof Error ? err.message : String(err) }
  }
}
