/**
 * The tables the subgroup pages search, made with omai-engine: two synthetic tables with planted subgroups (drawn with
 * omai-engine/random from fixed key paths) and the Titanic table of omai-engine/datasets. The planted descriptions are
 * the truth a search should recover. omai-engine/datasets has no planted-subgroup generators: recorded as an engine gap.
 */
import { titanic } from 'omai-engine/datasets'
import { categorical, Generator, keyFromPath } from 'omai-engine/random'
import { toFlat } from 'omai-engine/tensor'
import type { Description, Table } from './language'

/** A planted pattern: its description, the targets it moves and how. */
export interface PlantedPattern {
  readonly description: Description
  readonly targets: readonly string[]
  readonly effect: string
}

/** A table with its target columns and the planted patterns (none for real data). */
export interface SubgroupTable {
  readonly table: Table
  readonly targets: readonly string[]
  readonly planted: readonly PlantedPattern[]
}

const round1 = (v: number) => Math.round(v * 10) / 10
const rng = (seed: string, part: string) => new Generator(keyFromPath(0, seed, part))
/** n draws of the levels with the given weights (omai-engine's `categorical`). */
const levelsOf = <T>(g: Generator, levels: readonly T[], n: number, weights?: readonly number[]): T[] =>
  toFlat(categorical(g.nextKey(), weights ?? levels.map(() => 1), [n])).map((k) => levels[k] as T)

export const PLANTED_MAIN: Description = [
  { attribute: 'age', op: '≥', value: 50 },
  { attribute: 'smoker', op: '=', value: 'yes' },
]
export const PLANTED_SECONDARY: Description = [
  { attribute: 'region', op: '=', value: 'north' },
  { attribute: 'exercise', op: '=', value: 'none' },
]

/**
 * 800 people with seven independent attributes; the outcome rate is 0.7 when age ≥ 50 and smoker = yes, 0.45 when
 * region = north and exercise = none, and 0.2 otherwise; cost is higher by 1.5 sd in the first group.
 */
export function plantedSubgroups(seed: string, n = 800): SubgroupTable {
  const [baseRate, rate, secondaryRate, costShift] = [0.2, 0.7, 0.45, 1.5]
  const g = rng(seed, 'attributes')
  const u = toFlat(g.uniform([3 * n]))
  const z = toFlat(rng(seed, 'noise').normal([2 * n]))
  const v = toFlat(rng(seed, 'outcome').uniform([n]))
  const age = Array.from({ length: n }, (_, i) => 18 + Math.floor(68 * (u[i] ?? 0)))
  const smoker = levelsOf(g, ['yes', 'no'], n, [0.3, 0.7])
  const sex = levelsOf(g, ['female', 'male'], n)
  const region = levelsOf(g, ['north', 'south', 'east', 'west'], n)
  const exercise = levelsOf(g, ['none', 'weekly', 'daily'], n, [0.3, 0.4, 0.3])
  const bmi = Array.from({ length: n }, (_, i) => round1(27 + 4 * (z[i] ?? 0)))
  const income = Array.from({ length: n }, (_, i) => round1(15 + 85 * (u[n + i] ?? 0) ** 1.5))
  const main = age.map((a, i) => a >= 50 && smoker[i] === 'yes')
  const second = region.map((r, i) => r === 'north' && exercise[i] === 'none')
  const outcome = main.map((m, i) =>
    (v[i] ?? 1) < Math.max(m ? rate : baseRate, second[i] ? secondaryRate : baseRate) ? 1 : 0,
  )
  const cost = main.map((m, i) => Math.round(1000 + 250 * (z[n + i] ?? 0) + (m ? 250 * costShift : 0)))
  return {
    table: { age, smoker, sex, region, exercise, bmi, income, outcome, cost },
    targets: ['outcome', 'cost'],
    planted: [
      {
        description: PLANTED_MAIN,
        targets: ['outcome', 'cost'],
        effect: `outcome rate ${rate} (elsewhere ${baseRate}); cost higher by ${costShift} sd`,
      },
      {
        description: PLANTED_SECONDARY,
        targets: ['outcome'],
        effect: `outcome rate ${secondaryRate} (elsewhere ${baseRate})`,
      },
    ],
  }
}

export const PLANTED_CORRELATION: Description = [
  { attribute: 'group', op: '=', value: 'b' },
  { attribute: 'level', op: '≥', value: 5 },
]
export const PLANTED_CLASSIFIER: Description = [
  { attribute: 'flag', op: '=', value: 'yes' },
  { attribute: 'region', op: '=', value: 'east' },
]

/**
 * 600 rows; x and y correlate at +0.7 except inside group = b ∧ level ≥ 5 (−0.7); the label's logistic dependence on x
 * (slope ±2.5) and the association of a and b flip inside flag = yes ∧ region = east.
 */
export function plantedModelFlip(seed: string, n = 600): SubgroupTable {
  const [rho, slope] = [0.7, 2.5]
  const g = rng(seed, 'attributes')
  const z = toFlat(rng(seed, 'targets').normal([2 * n]))
  const w = toFlat(rng(seed, 'labels').uniform([3 * n]))
  const group = levelsOf(g, ['a', 'b', 'c', 'd'], n)
  const level = toFlat(g.uniform([n], 0, 10)).map(round1)
  const flag = levelsOf(g, ['yes', 'no'], n, [0.4, 0.6])
  const region = levelsOf(g, ['north', 'south', 'east'], n)
  const first = group.map((v, i) => v === 'b' && (level[i] ?? 0) >= 5)
  const second = flag.map((f, i) => f === 'yes' && region[i] === 'east')
  const x = z.slice(0, n)
  const y = x.map((xi, i) => (first[i] ? -rho : rho) * xi + Math.sqrt(1 - rho * rho) * (z[n + i] ?? 0))
  const label = x.map((xi, i) => ((w[i] ?? 1) < 1 / (1 + Math.exp(-(second[i] ? -slope : slope) * xi)) ? 1 : 0))
  const a = Array.from({ length: n }, (_, i) => ((w[n + i] ?? 1) < 0.5 ? 1 : 0))
  const b = a.map((ai, i) => ((w[2 * n + i] ?? 1) < 0.85 !== second[i] ? ai : 1 - ai))
  return {
    table: { group, level, flag, region, x, y, label, a, b },
    targets: ['x', 'y', 'label', 'a', 'b'],
    planted: [
      {
        description: PLANTED_CORRELATION,
        targets: ['x', 'y'],
        effect: `correlation of x and y is −${rho} inside, +${rho} outside`,
      },
      {
        description: PLANTED_CLASSIFIER,
        targets: ['x', 'label', 'a', 'b'],
        effect: `logistic slope of label on x is −${slope} inside, +${slope} outside; a and b disagree inside`,
      },
    ],
  }
}

/** The 2201 people aboard the Titanic (omai-engine/datasets `titanic`): class, sex, age, and survived as 1 or 0. */
export function titanicTable(): SubgroupTable {
  const data = titanic()
  const column = (name: string): string[] => {
    const c = data.columns[name]
    if (c === undefined) return []
    if (c.kind === 'categorical') return toFlat(c.codes).map((k) => c.levels[k] ?? '')
    if (c.kind === 'text') return c.values.map((v) => v ?? '')
    return toFlat(c.values).map(String)
  }
  return {
    table: {
      class: column('class'),
      sex: column('sex'),
      age: column('age'),
      survived: column('survived').map((s) => (s === 'yes' ? 1 : 0)),
    },
    targets: ['survived'],
    planted: [],
  }
}
