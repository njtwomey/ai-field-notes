/**
 * One dataset and task selector for training pages, on omai-engine's datasets: the cases are registered generators of
 * `datasetRegistry` (generated with `generate`, their size and noise knobs read with `describeGenerator`) or
 * one-dimensional regression curves (`fn:<name>`, omai-engine's `curve` with the function written in tensor ops),
 * each with a size and a noise level. The choice is plain values (`DatasetValue`), so a page holds it in `useParams`
 * and draws a `Select` over `options` and `NumberField`s from `fields`. The same value and seed build the dataset in
 * the page (`make`) and, from the plain JSON `spec`, in a worker (`fromSpec`), so the two always agree.
 *
 *   const DATA = datasetChoice({ moons: { n: 200, noise: 0.15 }, circles: {}, 'fn:sine': {} })
 *   const { values, set } = useParams({ data: DATA.initial() })
 *   const data = DATA.make(values.data, 'my-page-data')     // a ClassificationData or RegressionData
 *   const job = DATA.spec(values.data, 'my-page-data')      // JSON for a worker, which calls DATA.fromSpec(job)
 */
import { lookup } from 'omai-engine/base'
import { describeGenerator, generate } from 'omai-engine/data'
import { curve, datasetRegistry } from 'omai-engine/datasets'
import { keyFromPath, type Key } from 'omai-engine/random'
import { add, div, equal, exp, mul, sign, sin, sqrt, square, sub, where, type Value } from 'omai-engine/tensor'
import type { TabularData } from './class-table'

/** The chosen size and noise of a case. */
export type DatasetKnobs = { n: number; noise: number }

/** A case of the choice: a registered generator with page defaults, a regression curve, or a page's own generator. */
export type DatasetCase = {
  /** The registry name (default: the case's own key; `fn:<name>` cases are curves). */
  generator?: string
  label?: string
  /** Default size (else the registry's). */
  n?: number
  /** Default noise (else the registry's); `false` offers no noise control. */
  noise?: number | false
  /** Fixed knobs passed through: registry knobs (`{ factor: 0.5 }`, `{ arms: 2 }`), or a curve's `{ range: [-3, 3] }`. */
  knobs?: Readonly<Record<string, number | string | boolean | readonly [number, number]>>
  /** A generator outside the registry (e.g. a model's own toy data), from a random key and the chosen size and noise. */
  custom?: { make: (key: Key, knobs: DatasetKnobs) => TabularData; task?: 'classification' | 'regression' }
}

/** What the selector holds: the chosen case and its values. */
export type DatasetValue = { key: string; values: DatasetKnobs }

/** A dataset as plain JSON for a worker: the case, its values and the seed. */
export type DatasetSpec = { case: string; values: DatasetKnobs; seed: string | number }

/** The one-dimensional regression functions (sine, line, cubic, step, sinc, bump, Doppler), in tensor ops, with their input ranges. */
const FUNCTIONS: Record<string, { f: (x: Value) => Value; range: [number, number]; label: string }> = {
  sine: { f: (x) => sin(x), range: [0, 2 * Math.PI], label: 'sin x' },
  linear: { f: (x) => add(mul(x, 0.8), 0.5), range: [-2, 2], label: '0.5 + 0.8x' },
  cubic: { f: (x) => sub(mul(square(x), x), x), range: [-1.5, 1.5], label: 'x³ − x' },
  step: { f: (x) => where(equal(x, 0), 1, sign(x)), range: [-2, 2], label: 'sign x' },
  sinc: {
    f: (x) => {
      const px = mul(x, Math.PI)
      return where(equal(x, 0), 1, div(sin(px), px))
    },
    range: [-4, 4],
    label: 'sin(πx)/(πx)',
  },
  bump: { f: (x) => exp(mul(square(x), -8)), range: [-1, 1], label: 'exp(−8x²)' },
  doppler: {
    f: (x) => mul(sqrt(mul(x, sub(1, x))), sin(div(2.1 * Math.PI, add(x, 0.05)))),
    range: [0, 1],
    label: 'Doppler',
  },
}

/** A number field's bounds and suggestions. */
export type KnobField = { label: string; min: number; max: number; ladder?: readonly number[] }

type Resolved = {
  key: string
  label: string
  task: string
  defaults: DatasetKnobs
  n: KnobField
  noise: KnobField | null
  make: (key: Key, knobs: DatasetKnobs) => TabularData
}

/** The random key of a dataset seed. */
const keyOf = (seed: string | number): Key =>
  typeof seed === 'number' ? keyFromPath(seed, 'lab/dataset') : keyFromPath(0, 'lab/dataset', seed)

function resolve(key: string, c: DatasetCase): Resolved {
  const fn = key.startsWith('fn:') ? key.slice(3) : null
  if (c.custom) {
    const noise = c.noise === false ? null : { label: 'noise', min: 0, max: Math.max(1, c.noise ?? 0.1) }
    return {
      key,
      label: c.label ?? key,
      task: c.custom.task ?? 'classification',
      defaults: { n: c.n ?? 200, noise: typeof c.noise === 'number' ? c.noise : 0.1 },
      n: { label: 'points n', min: 2, max: 5000, ladder: [50, 100, 200, 400] },
      noise,
      make: c.custom.make,
    }
  }
  if (fn) {
    const named = FUNCTIONS[fn]
    if (!named) throw new Error(`datasetChoice: no regression function '${fn}'`)
    const r = c.knobs?.['range']
    const range: [number, number] = Array.isArray(r) ? [r[0], r[1]] : named.range
    const initial = typeof c.noise === 'number' ? c.noise : 0.1
    return {
      key,
      label: c.label ?? named.label,
      task: 'regression',
      defaults: { n: c.n ?? 80, noise: initial },
      n: { label: 'points n', min: 2, max: 100_000, ladder: [50, 100, 200, 400] },
      noise: c.noise === false ? null : { label: 'noise (sd)', min: 0, max: Math.max(1, initial) },
      make: (k, { n, noise }) =>
        curve(k, { fn: named.f, range, n, noise: c.noise === false ? 0 : noise, design: 'sorted', name: named.label })
          .data,
    }
  }
  const entry = lookup(datasetRegistry, c.generator ?? key)
  if (entry.form !== 'generator') throw new Error(`datasetChoice: '${c.generator ?? key}' is not a generator`)
  const generator = entry.generator
  const knobs = describeGenerator(generator).knobs
  const nKnob = knobs.find((k) => k.name === 'n')
  const noiseKnob = c.noise === false ? undefined : knobs.find((k) => k.name === 'noise' || k.name === 'sd')
  const num = (v: unknown, fallback: number) => (typeof v === 'number' ? v : fallback)
  const initialNoise = typeof c.noise === 'number' ? c.noise : num(noiseKnob?.default, 0.1)
  return {
    key,
    label: c.label ?? entry.title ?? entry.name,
    task: entry.kind,
    defaults: { n: c.n ?? num(nKnob?.default, 200), noise: initialNoise },
    n: { label: 'points n', min: 2, max: num(nKnob?.high, 5000), ladder: [50, 100, 200, 400] },
    noise: noiseKnob
      ? {
          label: noiseKnob.name === 'sd' ? 'noise (sd)' : 'noise',
          min: num(noiseKnob.low, 0),
          max: Math.max(Math.min(num(noiseKnob.high, 1), 1), initialNoise),
        }
      : null,
    make: (k, { n, noise }) => {
      const data = generate(generator, {
        knobs: { ...(c.knobs ?? {}), n, ...(noiseKnob ? { [noiseKnob.name]: noise } : {}) },
        key: k,
      }).data as { kind?: string }
      if (data.kind !== 'classification' && data.kind !== 'regression')
        throw new Error(`datasetChoice: '${key}' does not make a tabular dataset`)
      return data as TabularData
    },
  }
}

/**
 * The selector over `cases` (keys are registry generator names, or `fn:<name>` for a regression curve: sine,
 * linear, cubic, step, sinc, bump, doppler). Case order is the picker's order; classification and regression cases
 * may share one picker (`taskOf`).
 */
export function datasetChoice(cases: Readonly<Record<string, DatasetCase>>) {
  const resolved = new Map(Object.entries(cases).map(([key, c]) => [key, resolve(key, c)]))
  const first = [...resolved.keys()][0] ?? ''
  const get = (key: string): Resolved => {
    const r = resolved.get(key)
    if (!r) throw new Error(`datasetChoice: no case '${key}'`)
    return r
  }
  const make = (v: DatasetValue, seed: string | number): TabularData => {
    const r = get(v.key)
    return r.make(keyOf(seed), { n: Math.round(v.values.n), noise: r.noise ? v.values.noise : 0 })
  }
  return {
    /** The cases for a `Select`, in order. */
    options: [...resolved.values()].map((r) => ({ value: r.key, label: r.label })),
    /** The number fields of a case: its size, and its noise when it has one. */
    fields: (key: string): { n: KnobField; noise: KnobField | null } => {
      const r = get(key)
      return { n: r.n, noise: r.noise }
    },
    /** A case at its defaults (the first case when none is named). */
    initial: (key: string = first): DatasetValue => ({ key, values: { ...get(key).defaults } }),
    /** The chosen case's task ('classification', 'regression', …): one picker can mix tasks. */
    taskOf: (v: DatasetValue) => get(v.key).task,
    /** A one-line description, e.g. "two moons, n = 200, noise 0.15". */
    describe: (v: DatasetValue) => {
      const r = get(v.key)
      return `${r.label}, n = ${v.values.n}${r.noise ? `, noise ${v.values.noise}` : ''}`
    },
    /** A key that changes exactly when the dataset does (for memos and seeds). */
    key: (v: DatasetValue) => JSON.stringify([v.key, v.values.n, get(v.key).noise ? v.values.noise : 0]),
    /** The dataset as plain JSON for a worker (rebuilt there by `fromSpec`). */
    spec: (v: DatasetValue, seed: string | number): DatasetSpec => ({ case: v.key, values: { ...v.values }, seed }),
    /** The dataset of a spec: the same rows `make` gives for its value and seed. */
    fromSpec: (s: DatasetSpec): TabularData => make({ key: s.case, values: s.values }, s.seed),
    /** The dataset, built in the page from the key of `seed`. */
    make,
  }
}

export type DatasetChoice = ReturnType<typeof datasetChoice>

/** The common classification sets (two moons, circles, XOR, spirals) with sizes and noise for small networks. */
export const CLASSIFICATION_CASES = {
  moons: { label: 'two moons', n: 200, noise: 0.15 },
  circles: { label: 'two circles', n: 200, noise: 0.08, knobs: { factor: 0.5 } },
  // omai-engine's XOR is four Gaussian blobs; its noise is their standard deviation.
  xor: { label: 'XOR', n: 200, noise: 0.45 },
  spirals: { label: 'two spirals', n: 200, noise: 0.03, knobs: { arms: 2 } },
} as const satisfies Record<string, DatasetCase>

/** The common one-dimensional regression curves. */
export const REGRESSION_CASES = {
  'fn:sine': { n: 80, noise: 0.1, knobs: { range: [-3, 3] } },
  'fn:sinc': { n: 80, noise: 0.05, knobs: { range: [-3, 3] } },
  'fn:cubic': { n: 80, noise: 0.1, knobs: { range: [-1.5, 1.5] } },
  'fn:step': { n: 80, noise: 0.1 },
  'fn:bump': { n: 80, noise: 0.05 },
} as const satisfies Record<string, DatasetCase>
