/**
 * Planted concept directions for the linear-representation-hypothesis figure, composed from omai-engine calls. Two
 * binary concepts c1 and c2 are added to two-dimensional activations along unit directions u1 and u2, with correlated
 * Gaussian noise (`normal`); a third concept is their exclusive-or. Each concept gets a difference-of-means direction
 * and a linear probe, the linear discriminant (`learn.fitDiscriminant` with a pooled covariance), whose normal is the
 * inverse within-class covariance times the difference of means.
 */
import { fitDiscriminant, matrixView } from 'omai-engine/learn'
import { keyFromPath, normal } from 'omai-engine/random'
import { toArray } from 'omai-engine/tensor'

/** The concepts the figure can colour and probe. */
export type Concept = 'c1' | 'c2' | 'xor'

/** The input of {@link plantConcepts}. */
export interface ConceptInput {
  /** Angles of u1 and u2 in degrees. */
  readonly theta1: number
  readonly theta2: number
  /** The distance between the two values of each concept along its direction. */
  readonly separation: number
  /** The noise standard deviation and the correlation between its two coordinates. */
  readonly noise: number
  readonly correlation: number
  readonly seed: number
}

/** A concept's labels, difference of means and probe: the weights and bias of its logit, and its accuracy. */
export interface ConceptReading {
  readonly labels: number[]
  readonly meanDifference: [number, number]
  readonly weights: [number, number]
  readonly bias: number
  readonly accuracy: number
}

export interface PlantedConcepts {
  readonly x: number[]
  readonly y: number[]
  readonly readings: Record<Concept, ConceptReading>
}

/** A plain linear discriminant: pooled maximum-likelihood covariance, no shrinkage. */
const DISCRIMINANT = {
  covariance: 'pooled',
  shrinkage: 0,
  regParam: 0,
  mix: 1,
  unbiased: false,
  rankTolerance: 1e-10,
} as const

/** Points per combination of the two concepts. */
const PER_CELL = 60

/** Unit vector at an angle in degrees. */
export const direction = (degrees: number): [number, number] => [
  Math.cos((degrees * Math.PI) / 180),
  Math.sin((degrees * Math.PI) / 180),
]

/** Draw the activations and read every concept from them. */
export function plantConcepts(input: ConceptInput): PlantedConcepts {
  const u1 = direction(input.theta1)
  const u2 = direction(input.theta2)
  const eps = toArray(normal(keyFromPath(input.seed, 1), [4 * PER_CELL, 2])) as number[][]
  const rho = Math.max(-0.95, Math.min(0.95, input.correlation))
  const lower = Math.sqrt(1 - rho * rho)
  const x: number[] = []
  const y: number[] = []
  const c1: number[] = []
  const c2: number[] = []
  eps.forEach((e, i) => {
    const a = Math.floor(i / PER_CELL) % 2
    const b = Math.floor(i / (2 * PER_CELL))
    const s1 = input.separation * (a - 0.5)
    const s2 = input.separation * (b - 0.5)
    // Correlated noise: the Cholesky factor of [[1, rho], [rho, 1]] times standard normal draws.
    const n1 = input.noise * e[0]
    const n2 = input.noise * (rho * e[0] + lower * e[1])
    x.push(s1 * u1[0] + s2 * u2[0] + n1)
    y.push(s1 * u1[1] + s2 * u2[1] + n2)
    c1.push(a)
    c2.push(b)
  })
  const rows = x.map((v, i) => [v, y[i]])
  const read = (labels: number[]): ConceptReading => {
    const mean = (value: number, k: 0 | 1) => {
      const chosen = rows.filter((_, i) => labels[i] === value)
      return chosen.reduce((s, r) => s + r[k], 0) / Math.max(1, chosen.length)
    }
    const fitted = fitDiscriminant(matrixView(rows, 'activations'), labels, [0, 1], DISCRIMINANT)
    const weights: [number, number] = [fitted.coef[1][0] - fitted.coef[0][0], fitted.coef[1][1] - fitted.coef[0][1]]
    const bias = fitted.intercept[1] - fitted.intercept[0]
    const hits = rows.filter((r, i) => (weights[0] * r[0] + weights[1] * r[1] + bias > 0 ? 1 : 0) === labels[i]).length
    return {
      labels,
      meanDifference: [mean(1, 0) - mean(0, 0), mean(1, 1) - mean(0, 1)],
      weights,
      bias,
      accuracy: hits / rows.length,
    }
  }
  return {
    x,
    y,
    readings: { c1: read(c1), c2: read(c2), xor: read(c1.map((v, i) => (v + c2[i]) % 2)) },
  }
}

/** The probe's logit at a point. */
export const logit = (r: ConceptReading, p: readonly [number, number]) =>
  r.weights[0] * p[0] + r.weights[1] * p[1] + r.bias

/** The cosine of the angle between two vectors under the inner product of the inverse noise covariance. */
export function inverseCovarianceCosine(u: readonly number[], v: readonly number[], correlation: number): number {
  const rho = Math.max(-0.95, Math.min(0.95, correlation))
  // [[1, rho], [rho, 1]]^-1 is proportional to [[1, -rho], [-rho, 1]]; the factor cancels in the cosine.
  const dot = (a: readonly number[], b: readonly number[]) =>
    a[0] * b[0] + a[1] * b[1] - rho * (a[0] * b[1] + a[1] * b[0])
  return dot(u, v) / Math.sqrt(dot(u, u) * dot(v, v))
}
