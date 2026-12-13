/**
 * The Koopman figure's system and fits (figure-specific code composed from engine calls): the slow-manifold system of
 * Brunton et al. (2016), dx₁/dt = μx₁, dx₂/dt = λ(x₂ − x₁²), sampled from its exact solution, and the engine's
 * `edmd` on a chosen dictionary of observables.
 */
import { edmd, polynomialLibrary } from 'omai-engine/dynamics'
import { Generator, keyFromPath } from 'omai-engine/random'
import { concat, matmul, mul, reshape, sliceAxis, tensor, toFlat, type Value } from 'omai-engine/tensor'

export type DictionaryName = 'states' | 'slow' | 'poly2' | 'poly3'

export const DICTIONARIES: readonly {
  readonly value: DictionaryName
  readonly label: string
  readonly names: readonly string[]
  /** The positions of x₁ and x₂ among the observables. */
  readonly read: readonly [number, number]
}[] = [
  { value: 'states', label: '$x_1, x_2$ (plain DMD)', names: ['x₁', 'x₂'], read: [0, 1] },
  { value: 'slow', label: '$x_1, x_2, x_1^2$', names: ['x₁', 'x₂', 'x₁²'], read: [0, 1] },
  { value: 'poly2', label: 'monomials up to degree 2', names: polynomialLibrary(2, 2).names, read: [1, 2] },
  { value: 'poly3', label: 'monomials up to degree 3', names: polynomialLibrary(2, 3).names, read: [1, 2] },
]

const POLY2 = polynomialLibrary(2, 2).features
const POLY3 = polynomialLibrary(2, 3).features

/** The observables of a dictionary on one state `[2]`. */
export function observables(name: DictionaryName): (x: Value) => Value {
  if (name === 'states') return (x) => x
  if (name === 'slow') return (x) => concat([x, mul(sliceAxis(x, -1, 0, 1), sliceAxis(x, -1, 0, 1))], -1)
  return name === 'poly2' ? POLY2 : POLY3
}

/** The exact state at time t from (a, b): x₁ = a e^{μt}, x₂ = (b − c a²) e^{λt} + c a² e^{2μt}, c = λ/(λ − 2μ). */
export function exactState(mu: number, lambda: number, start: readonly [number, number], t: number): [number, number] {
  const [a, b] = start
  const c = lambda / (lambda - 2 * mu)
  return [a * Math.exp(mu * t), (b - c * a * a) * Math.exp(lambda * t) + c * a * a * Math.exp(2 * mu * t)]
}

export interface KoopmanData {
  /** Training trajectories, one array of [x₁, x₂] per start. */
  readonly paths: [number, number][][]
  readonly x: number[][]
  readonly y: number[][]
}

/** `count` trajectories from starts uniform in [−2, 2]², sampled every dt for `steps` steps, with noise on every sample. */
export function koopmanData(options: {
  readonly mu: number
  readonly lambda: number
  readonly dt: number
  readonly steps: number
  readonly count: number
  readonly noise: number
  readonly seed: number
}): KoopmanData {
  const { mu, lambda, dt, steps, count, noise, seed } = options
  const starts = toFlat(new Generator(keyFromPath(seed, 50)).uniform([count, 2]))
  const z = toFlat(new Generator(keyFromPath(seed, 51)).normal([count, steps + 1, 2]))
  const paths: [number, number][][] = []
  const x: number[][] = []
  const y: number[][] = []
  for (let i = 0; i < count; i++) {
    const start: [number, number] = [4 * (starts[2 * i] ?? 0.5) - 2, 4 * (starts[2 * i + 1] ?? 0.5) - 2]
    const path = Array.from({ length: steps + 1 }, (_, k): [number, number] => {
      const [u, v] = exactState(mu, lambda, start, k * dt)
      const o = 2 * (i * (steps + 1) + k)
      return [u + noise * (z[o] ?? 0), v + noise * (z[o + 1] ?? 0)]
    })
    paths.push(path)
    for (let k = 0; k < steps; k++) {
      x.push(path[k] ?? [0, 0])
      y.push(path[k + 1] ?? [0, 0])
    }
  }
  return { paths, x, y }
}

export interface KoopmanFit {
  readonly koopman: Value
  /** Continuous-time eigenvalues log(ν)/dt of the Koopman matrix, as real and imaginary parts. */
  readonly rates: { readonly re: number[]; readonly im: number[] }
}

/** EDMD on a dictionary, with the eigenvalues turned into continuous-time rates. */
export function fitKoopman(data: KoopmanData, name: DictionaryName, dt: number): KoopmanFit {
  const fit = edmd(data.x, data.y, observables(name))
  const re: number[] = []
  const im: number[] = []
  fit.eigenvalues.re.forEach((r, i) => {
    const m = fit.eigenvalues.im[i] ?? 0
    re.push(Math.log(Math.hypot(r, m)) / dt)
    im.push(Math.atan2(m, r) / dt)
  })
  return { koopman: fit.koopman, rates: { re, im } }
}

/** Iterate the lifted state ψ(x₀) K^k and read x₁, x₂ back; rows past |100| become NaN. */
export function predictKoopman(
  fit: KoopmanFit,
  name: DictionaryName,
  start: readonly [number, number],
  steps: number,
): [number, number][] {
  const read = DICTIONARIES.find((d) => d.value === name)?.read ?? [0, 1]
  let lifted = reshape(observables(name)(tensor([...start])), [1, -1])
  const out: [number, number][] = []
  let gone = false
  for (let k = 0; k <= steps; k++) {
    const row = toFlat(lifted)
    const u = row[read[0]] ?? Number.NaN
    const v = row[read[1]] ?? Number.NaN
    if (!gone && !(Math.abs(u) < 100 && Math.abs(v) < 100)) gone = true
    out.push(gone ? [Number.NaN, Number.NaN] : [u, v])
    lifted = matmul(lifted, fit.koopman)
  }
  return out
}
