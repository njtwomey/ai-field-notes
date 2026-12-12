/**
 * Stein's paradox as a small study composed from engine calls: the exact risk of the James–Stein estimator from the
 * noncentral chi-squared formula (Poisson weights from `dists.poisson`), and the simulated risk of the observations,
 * the James–Stein estimator and its positive part (`stats.jamesStein` on each draw, common noise from
 * `random.normal`).
 */
import { poisson } from 'omai-engine/dists'
import { normal, type Key } from 'omai-engine/random'
import { jamesStein } from 'omai-engine/stats'
import { toFlat } from 'omai-engine/tensor'

/**
 * E[1/χ²_ν(λ)], the mean of the inverse of a noncentral chi-squared variable with ν degrees of freedom and
 * noncentrality λ: Σⱼ Poisson(j; λ/2) / (ν + 2j − 2), the mixture of central chi-squared laws.
 */
export function inverseChiSquareMean(nu: number, lambda: number): number {
  if (lambda === 0) return 1 / (nu - 2)
  const half = lambda / 2
  const terms = Math.ceil(half + 12 * Math.sqrt(half) + 30)
  const j = Array.from({ length: terms }, (_, k) => k)
  const w = toFlat(poisson(half).prob(j))
  return j.reduce((a, k) => a + w[k] / (nu + 2 * k - 2), 0)
}

/**
 * The exact risk E‖θ̂ − θ‖² of the James–Stein estimator in p dimensions at distance ‖θ − target‖ = distance:
 * σ²(p − k² E[1/χ²_ν(‖θ − t‖²/σ²)]), with k = p − 2 and ν = p towards a fixed target, k = p − 3 and ν = p − 1 towards
 * the grand mean.
 */
export function jamesSteinExactRisk(p: number, distance: number, target: 'zero' | 'mean', sigma2 = 1): number {
  const mean = target === 'mean'
  const k = mean ? p - 3 : p - 2
  const nu = mean ? p - 1 : p
  return sigma2 * (p - k * k * inverseChiSquareMean(nu, (distance * distance) / sigma2))
}

/** The simulated and exact risks of {@link jamesSteinRisk}, one value per distance. */
export interface JamesSteinRisk {
  readonly norms: readonly number[]
  readonly mle: number[]
  readonly jamesStein: number[]
  readonly positivePart: number[]
  readonly exact: number[]
}

/**
 * The risk of the observations, the James–Stein estimator and its positive part at each distance of the means from
 * the target, by simulation with common noise (`repeats` draws of p unit normals, the same for every distance), and the
 * exact James–Stein risk. The means at distance r are θ = (r/√2, −r/√2, 0, …), whose grand mean is zero, so r is the
 * distance from either target.
 */
export function jamesSteinRisk(
  key: Key,
  options: {
    readonly p: number
    readonly norms: readonly number[]
    readonly repeats: number
    readonly target: 'zero' | 'mean'
  },
): JamesSteinRisk {
  const { p, norms, repeats, target } = options
  const z = toFlat(normal(key, [repeats, p]))
  const mle: number[] = []
  const js: number[] = []
  const pp: number[] = []
  const x = new Float64Array(p)
  for (const r of norms) {
    const theta = new Float64Array(p)
    theta[0] = r / Math.SQRT2
    theta[1] = -r / Math.SQRT2
    let lMle = 0
    let lJs = 0
    let lPp = 0
    for (let k = 0; k < repeats; k++) {
      for (let i = 0; i < p; i++) x[i] = theta[i] + z[k * p + i]
      const fit = jamesStein(x, { target: target === 'mean' ? 'grand-mean' : 'zero', positivePart: false })
      const t = toFlat(fit.target)
      const keep = 1 - fit.rawShrinkageFactor
      const clipped = Math.max(0, keep)
      for (let i = 0; i < p; i++) {
        const d = x[i] - t[i]
        lMle += (x[i] - theta[i]) ** 2
        lJs += (t[i] + keep * d - theta[i]) ** 2
        lPp += (t[i] + clipped * d - theta[i]) ** 2
      }
    }
    mle.push(lMle / repeats)
    js.push(lJs / repeats)
    pp.push(lPp / repeats)
  }
  return { norms, mle, jamesStein: js, positivePart: pp, exact: norms.map((r) => jamesSteinExactRisk(p, r, target)) }
}
