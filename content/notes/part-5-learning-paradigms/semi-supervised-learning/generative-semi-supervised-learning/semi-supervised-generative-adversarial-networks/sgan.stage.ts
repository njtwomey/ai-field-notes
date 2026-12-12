/**
 * The semi-supervised GAN of Salimans et al. (NeurIPS 2016, §3.1 and §5) on two-dimensional data, trained with the
 * engine's `alternatingAlgorithm` in the site's stage worker. The discriminator is a trunk of two leaky-ReLU layers of
 * 32 units (its last hidden layer f(x)) and a linear head of K logits; a (K + 1)-th logit fixed at 0 stands for
 * "generated", so log D(x) = −softplus(−log Z) and log(1 − D(x)) = −softplus(log Z) with Z = Σ_k e^(l_k). Its loss is
 * the labelled cross-entropy over the K real classes plus the game value on a batch of unlabelled and a batch of
 * generated points. The generator (two ReLU layers of 32 units from a 2-d Gaussian latent) is trained by feature
 * matching ‖mean f(real) − mean f(G(z))‖² or by the non-saturating loss −mean log D(G(z)); the complement source (Dai et
 * al. 2017) draws fixed points uniformly from the box away from the data, and `none` trains on the labels alone.
 */
import { alternatingAlgorithm, LeakyReLU, Linear, mlp, type Params, ReLU, Sequential } from 'omai-engine/nn'
import { adam } from 'omai-engine/optim'
import { foldIn, type Key, keyFromPath, normal, randint, uniform } from 'omai-engine/random'
import {
  add,
  logSoftmax,
  logsumexp,
  mean,
  mul,
  neg,
  oneHot,
  softplus,
  square,
  sub,
  sum,
  tensor,
  toArray,
  toFlat,
  type Value,
} from 'omai-engine/tensor'
import { runAlgorithm } from 'omai-engine/trace'

const K = 2
const LATENT = 2
const BATCH = 64

/** Where the "generated" points come from. */
export type FakeSourceKind = 'feature-matching' | 'non-saturating' | 'complement' | 'none'

/** What one run needs. */
export interface SganInput {
  readonly labelledX: number[][]
  readonly labelledY: number[]
  readonly unlabelledX: number[][]
  readonly truth: number[]
  /** The points the complement sampler keeps away from (all the data). */
  readonly avoid: number[][]
  readonly box: { readonly x: readonly [number, number]; readonly y: readonly [number, number] }
  readonly source: FakeSourceKind
  readonly radius: number
  readonly steps: number
  readonly rate: number
  readonly seed: number
  /** Points whose K + 1 probabilities each checkpoint holds. */
  readonly grid: number[][]
  readonly shown: number
  readonly every: number
}

/** One checkpoint, plain arrays only. */
export interface SganCheckpoint {
  readonly step: number
  readonly accuracy: number
  /** The arg max of the K + 1 probabilities on the grid (2 = generated). */
  readonly regions: number[]
  /** The shown generated points (empty for `none`). */
  readonly fakes: number[][]
  /** The share of the shown generated points that the discriminator calls generated. */
  readonly fakeShare: number
}

/**
 * Dai et al.'s complement generator in two dimensions: uniform draws from the box, keeping those farther than
 * `radius` from every data point, by rejection in rounds of 4n candidates.
 */
export function complementSample(input: Pick<SganInput, 'avoid' | 'box' | 'radius'>, key: Key, n: number): number[][] {
  const out: number[][] = []
  const r2 = input.radius * input.radius
  for (let round = 0; round < 50 && out.length < n; round++) {
    const u = toFlat(uniform(foldIn(key, round), [4 * n, 2]))
    for (let i = 0; i < 4 * n && out.length < n; i++) {
      const p = [
        input.box.x[0] + (input.box.x[1] - input.box.x[0]) * u[2 * i],
        input.box.y[0] + (input.box.y[1] - input.box.y[0]) * u[2 * i + 1],
      ]
      if (input.avoid.every((a) => (a[0] - p[0]) ** 2 + (a[1] - p[1]) ** 2 > r2)) out.push(p)
    }
  }
  return out
}

/** Trains the semi-supervised GAN and returns a checkpoint at step 0, every `every` steps and at the end. */
export function trainSgan(input: SganInput, progress: (fraction: number) => void): SganCheckpoint[] {
  const key = (...path: (string | number)[]) => keyFromPath(0, input.seed, 'sgan', ...path)
  const trunk = mlp([2, 32, 32], { activation: () => new LeakyReLU(), key: key('features') })
  const generator = mlp([LATENT, 32, 32, 2], { activation: () => new ReLU(), key: key('generator') })
  const xl = tensor(input.labelledX)
  const yHot = oneHot(tensor(input.labelledY, { dtype: 'int32' }), K)
  const u = input.unlabelledX.length
  const B = Math.min(BATCH, u)
  const leaky = new LeakyReLU()
  const head = new Linear(32, K, { key: key('head') })
  // The critic is the trunk, a leaky ReLU on its last layer (the features f(x)) and the head.
  const critic = new Sequential(trunk, leaky, head)
  const feat = (p: Params, x: Value): Value => leaky.apply({}, trunk.apply(p['0'] as Params, x))
  const logits = (p: Params, x: Value): Value => head.apply(p['2'] as Params, feat(p, x))
  const logZ = (p: Params, x: Value): Value => logsumexp(logits(p, x), -1)
  type Batch = { real: Value; fake: Value | null; z: Value }
  const fixedFakes = (k: Key, n: number) => tensor(complementSample(input, k, n))
  const fakesOf = (all: Readonly<Record<string, Params>>, b: Batch): Value | null =>
    input.source === 'none'
      ? null
      : input.source === 'complement'
        ? b.fake
        : generator.apply(all['generator'] as Params, b.z)
  const learns = input.source === 'feature-matching' || input.source === 'non-saturating'
  const alg = alternatingAlgorithm<Batch, 'critic' | 'generator'>({
    players: [
      {
        name: 'critic',
        module: critic,
        optimizer: adam({ learningRate: input.rate, b1: 0.5 }),
        loss: (own, all, b) => {
          const ce = neg(mean(sum(mul(logSoftmax(logits(own, xl), -1), yHot), 1)))
          const fake = fakesOf(all, b)
          if (fake === null) return ce
          const real = mean(softplus(neg(logZ(own, b.real))))
          const gen = mean(softplus(logZ(own, fake)))
          return add(ce, add(real, gen))
        },
      },
      ...(learns
        ? [
            {
              name: 'generator' as const,
              module: generator,
              optimizer: adam({ learningRate: input.rate, b1: 0.5 }),
              loss: (own: Params, all: Readonly<Record<string, Params>>, b: Batch) => {
                const fake = generator.apply(own, b.z)
                const c = all['critic'] as Params
                if (input.source === 'non-saturating') return mean(softplus(neg(logZ(c, fake))))
                return sum(square(sub(mean(feat(c, b.real), 0), mean(feat(c, fake), 0))))
              },
            },
          ]
        : []),
    ],
    batch: (k) => ({
      real: tensor(toFlat(randint(foldIn(k, 0), [B], 0, u)).map((i) => input.unlabelledX[i])),
      fake: input.source === 'complement' ? fixedFakes(foldIn(k, 1), B) : null,
      z: normal(foldIn(k, 2), [B, LATENT]),
    }),
    rounds: input.steps,
  })
  const shownZ = normal(key('shown'), [input.shown, LATENT])
  const shownFixed = input.source === 'complement' ? complementSample(input, key('shown'), input.shown) : null
  const grid = tensor(input.grid)
  const unlabelled = tensor(input.unlabelledX)
  const checkpoint = (params: Readonly<Record<string, Params>>, step: number): SganCheckpoint => {
    const c = params['critic'] as Params
    // The K + 1 probabilities' arg max from the logits (l_1, ..., l_K, 0).
    const argmax3 = (x: Value) => {
      const l = toArray(logits(c, x)) as number[][]
      return l.map((r) => {
        const all = [...r, 0]
        return all.indexOf(Math.max(...all))
      })
    }
    const lu = toArray(logits(c, unlabelled)) as number[][]
    let right = 0
    input.truth.forEach((t, i) => {
      if ((lu[i][1] > lu[i][0] ? 1 : 0) === t) right++
    })
    const fakes =
      input.source === 'none'
        ? []
        : (shownFixed ?? (toArray(generator.apply(params['generator'] as Params, shownZ)) as number[][]))
    const fr = fakes.length ? argmax3(tensor(fakes)) : []
    return {
      step,
      accuracy: right / input.truth.length,
      regions: argmax3(grid),
      fakes,
      fakeShare: fr.length ? fr.filter((v) => v === 2).length / fr.length : NaN,
    }
  }
  const out: SganCheckpoint[] = []
  runAlgorithm(
    {
      ...alg,
      init: (k) => {
        const s = alg.init(k)
        out.push(checkpoint(s.params, 0))
        return s
      },
      step: (s, ctx) => {
        const next = alg.step(s, ctx)
        if (next.round % input.every === 0 || next.round === input.steps) {
          out.push(checkpoint(next.params, next.round))
          progress(next.round / input.steps)
        }
        return next
      },
    },
    { maxSteps: input.steps, key: key('run') },
  )
  return out
}
