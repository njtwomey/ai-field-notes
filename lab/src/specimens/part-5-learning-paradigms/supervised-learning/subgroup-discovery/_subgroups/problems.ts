/**
 * The tables the subgroup pages search, and the quality measures and model classes they offer: data from ./data
 * (omai-engine random draws and its Titanic table), measures from ./measures (composed on omai-engine/patterns and
 * omai-engine/stats). The lab picks a dataset and a measure, and draws.
 */
import { plantedModelFlip, plantedSubgroups, titanicTable, type PlantedPattern, type SubgroupTable } from './data'
import type { Discretisation } from './language'
import {
  associationModel,
  binomialQuality,
  chiSquareQuality,
  correlationModel,
  coverageQuality,
  liftQuality,
  logisticModel,
  meanShiftQuality,
  regressionModel,
  wraccQuality,
  type AssociationFit,
  type BivariateFit,
  type Direction,
  type LogisticFit,
  type ModelMeasure,
  type QualityMeasure,
} from './measures'
import type { Redundancy, Strategy } from './run'

const cache = new Map<string, SubgroupTable>()
const once = (key: string, make: () => SubgroupTable) => {
  let d = cache.get(key)
  if (!d) cache.set(key, (d = make()))
  return d
}

const numbers = (t: SubgroupTable, k: string) => (t.table[k] ?? []).map(Number)

// ── Subgroup discovery ───────────────────────────────────────────────────────────────────────────────────────────

export type SdProblemKey = 'planted-outcome' | 'planted-cost' | 'titanic'
export const SD_PROBLEMS: { value: SdProblemKey; label: string }[] = [
  { value: 'planted-outcome', label: 'planted · outcome (binary)' },
  { value: 'planted-cost', label: 'planted · cost (numeric)' },
  { value: 'titanic', label: 'Titanic · survived' },
]

export type SdProblem = {
  data: SubgroupTable
  target: string
  kind: 'binary' | 'numeric'
  /** The planted patterns that move this target. */
  planted: readonly PlantedPattern[]
  values: number[]
}

export function sdProblem(key: SdProblemKey): SdProblem {
  const data =
    key === 'titanic' ? once('titanic', titanicTable) : once('planted', () => plantedSubgroups('lab/subgroups'))
  const target = key === 'titanic' ? 'survived' : key === 'planted-cost' ? 'cost' : 'outcome'
  return {
    data,
    target,
    kind: key === 'planted-cost' ? 'numeric' : 'binary',
    planted: data.planted.filter((p) => p.targets.includes(target)),
    values: numbers(data, target),
  }
}

export type MeasureKey = 'wracc' | 'binomial' | 'lift' | 'chiSquare' | 'coverage' | 'meanShift'
export const BINARY_MEASURES: { value: MeasureKey; label: string }[] = [
  { value: 'wracc', label: 'WRAcc' },
  { value: 'binomial', label: 'binomial test z' },
  { value: 'lift', label: 'lift' },
  { value: 'chiSquare', label: 'χ²' },
  { value: 'coverage', label: 'coverage' },
  { value: 'meanShift', label: 'mean shift z' },
]

export const DIRECTIONS: { value: Direction; label: string }[] = [
  { value: 'higher', label: 'higher' },
  { value: 'lower', label: 'lower' },
  { value: 'both', label: 'both' },
]

/** The measure of `key` over the problem's target (a numeric target always uses the mean shift). */
export function sdMeasure(p: SdProblem, key: MeasureKey, direction: Direction, minSupport: number): QualityMeasure {
  if (p.kind === 'numeric' || key === 'meanShift') return meanShiftQuality(p.values, { direction })
  if (key === 'wracc') return wraccQuality(p.values, { direction })
  if (key === 'binomial') return binomialQuality(p.values, { direction })
  if (key === 'lift') return liftQuality(p.values, { minSupport })
  if (key === 'chiSquare') return chiSquareQuality(p.values, { direction })
  return coverageQuality(p.values)
}

/** The measure's formula, for the equation band. */
export const MEASURE_TEX: Record<MeasureKey, string> = {
  wracc: String.raw`q = \tfrac{n}{N}(p - p_0),\ \ \hat q = \tfrac{tp}{N}(1 - p_0)`,
  binomial: String.raw`q = \sqrt{n}\,(p - p_0)/\sqrt{p_0(1-p_0)}`,
  lift: String.raw`q = p/p_0,\ \ \hat q = \min(1, tp/m)/p_0`,
  chiSquare: String.raw`q = \chi^2,\ \ \hat q = \max\{\chi^2(\text{positives}), \chi^2(\text{negatives})\}`,
  coverage: String.raw`q = n/N`,
  meanShift: String.raw`q = \sqrt{n}\,(\mu - \mu_0)/\sigma_0,\ \ \hat q = \max_j \sqrt{j}\,(\bar y_{(1..j)} - \mu_0)/\sigma_0`,
}

// ── Exceptional model mining ─────────────────────────────────────────────────────────────────────────────────────

export type EmmModelKey = 'correlation' | 'regression' | 'classification' | 'association'
export const EMM_MODELS: { value: EmmModelKey; label: string }[] = [
  { value: 'correlation', label: 'correlation (x, y)' },
  { value: 'regression', label: 'regression slope (y on x)' },
  { value: 'classification', label: 'logistic classifier (label on x)' },
  { value: 'association', label: 'association (a, b)' },
]

export type CorrelationMeasure = 'fisher-z' | 'absolute' | 'entropy'
export type RegressionMeasure = 'slope-difference' | 'entropy' | 'cook'
export type ClassificationMeasure = 'wald' | 'entropy'
export type AssociationMeasure = 'entropy' | 'absolute'

export const EMM_MEASURES = {
  correlation: [
    { value: 'fisher-z', label: 'Fisher z test' },
    { value: 'absolute', label: '|ρ_G − ρ_Ḡ|' },
    { value: 'entropy', label: 'entropy × |ρ_G − ρ_Ḡ|' },
  ] as { value: CorrelationMeasure; label: string }[],
  regression: [
    { value: 'slope-difference', label: 'slope t test' },
    { value: 'entropy', label: 'entropy × |b_G − b_Ḡ|' },
    { value: 'cook', label: 'Cook’s distance' },
  ] as { value: RegressionMeasure; label: string }[],
  classification: [
    { value: 'wald', label: 'Wald test of the interaction' },
    { value: 'entropy', label: 'entropy × |b_G − b_Ḡ|' },
  ] as { value: ClassificationMeasure; label: string }[],
  association: [
    { value: 'entropy', label: 'entropy × |Q_G − Q_Ḡ|' },
    { value: 'absolute', label: '|Q_G − Q_Ḡ|' },
  ] as { value: AssociationMeasure; label: string }[],
}

export const EMM_TARGETS: Record<EmmModelKey, readonly [string, string]> = {
  correlation: ['x', 'y'],
  regression: ['x', 'y'],
  classification: ['x', 'label'],
  association: ['a', 'b'],
}

export function emmData(): SubgroupTable {
  return once('flip', () => plantedModelFlip('lab/emm'))
}

/** A model measure of any class; the page reads its fits by `model`. */
export type AnyModel =
  | ModelMeasure<BivariateFit, 'correlation'>
  | ModelMeasure<BivariateFit, 'regression'>
  | ModelMeasure<LogisticFit, 'classification'>
  | ModelMeasure<AssociationFit, 'association'>

/** The measure settings of each model class. */
export interface EmmMeasures {
  readonly correlation: CorrelationMeasure
  readonly regression: RegressionMeasure
  readonly classification: ClassificationMeasure
  readonly association: AssociationMeasure
}

export function emmMeasure(model: EmmModelKey, m: EmmMeasures): AnyModel {
  const d = emmData()
  const [a, b] = EMM_TARGETS[model].map((k) => numbers(d, k)) as [number[], number[]]
  if (model === 'correlation') return correlationModel(a, b, { measure: m.correlation })
  if (model === 'regression') return regressionModel(a, b, { measure: m.regression })
  if (model === 'classification') return logisticModel(a, b, { measure: m.classification })
  return associationModel(a, b, { measure: m.association })
}

// ── The search and language settings both pages share ───────────────────────────────────────────────────────────

export const STRATEGIES: { value: Strategy; label: string }[] = [
  { value: 'beam', label: 'beam' },
  { value: 'best-first', label: 'best-first' },
  { value: 'depth-first', label: 'depth-first' },
  { value: 'breadth-first', label: 'breadth-first' },
]
export const REDUNDANCIES: { value: Redundancy; label: string }[] = [
  { value: 'none', label: 'none' },
  { value: 'cover', label: 'cover' },
  { value: 'description', label: 'description' },
]
export const DISCRETISATIONS: { value: Discretisation; label: string }[] = [
  { value: 'equal-frequency', label: 'equal-frequency' },
  { value: 'equal-width', label: 'equal-width' },
  { value: 'on-the-fly', label: 'on-the-fly' },
]

export type SearchParams = {
  strategy: Strategy
  beamWidth: number
  depth: number
  k: number
  prune: boolean
  redundancy: Redundancy
}
export const SEARCH_DEFAULTS: SearchParams = {
  strategy: 'best-first',
  beamWidth: 5,
  depth: 3,
  k: 8,
  prune: true,
  redundancy: 'none',
}

export type LanguageParams = {
  discretisation: Discretisation
  bins: number
  negations: boolean
  minSupport: number
}
export const LANGUAGE_DEFAULTS: LanguageParams = {
  discretisation: 'equal-frequency',
  bins: 4,
  negations: false,
  minSupport: 15,
}
