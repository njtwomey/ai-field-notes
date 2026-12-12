/**
 * Blum and Hardt's boosting attack (2015, Section 5) on a leaderboard, reported after every submission, composed from
 * omai's random draws, its Ladder (`ladderAlgorithm`) and its statistics: a holdout of n random labels, k random label
 * vectors as submissions (each of true loss exactly ½), and after each submission t the majority vote of the
 * submissions the attacker has kept. Against a full-precision or rounded leaderboard the attacker keeps the submissions
 * scored at ½ or less; against the Ladders, those that moved the leaderboard; against Thresholdout (which also holds a
 * training set of n random labels), those whose answer was ½ or less. Every mechanism sees the same labels and the same
 * submissions. Run in the stage worker.
 */
import { ladderAlgorithm } from 'omai-engine/learn/model-selection'
import { keyFromPath, laplace, randint } from 'omai-engine/random'
import { std } from 'omai-engine/stats'
import { toFlat } from 'omai-engine/tensor'
import { runAlgorithm } from 'omai-engine/trace'

/** How the leaderboard answers. */
export type AttackMechanism = 'exact' | 'rounded' | 'ladder' | 'parameter-free' | 'thresholdout'

export interface AttackInput {
  /** Holdout size. */
  readonly n: number
  /** Number of random submissions. */
  readonly k: number
  /** The Ladder's step η. */
  readonly eta: number
  /** Decimals of a rounded leaderboard. */
  readonly digits: number
  /** Thresholdout's threshold T and noise scale σ. */
  readonly threshold: number
  readonly sigma: number
  readonly mechanisms: readonly AttackMechanism[]
  readonly seed: number
}

/** One leaderboard's attack after each submission t = 1, …, k. */
export interface AttackSeries {
  /** What the leaderboard would report for the vote. */
  readonly reported: number[]
  /** The vote's loss on fresh labels (½ in expectation). */
  readonly fresh: number[]
  /** Submissions kept among the first t. */
  readonly kept: number[]
  /** Thresholdout's holdout releases (0 for the others). */
  readonly spent: number
}

/** One step of omai's Ladder from the score `best`: what it reports for a submission of mean loss `loss`. */
function ladderStep(loss: number, best: number, eta: number): number {
  return runAlgorithm(ladderAlgorithm([loss], { step: eta, initial: best }), { maxSteps: 1 }).state.reported[0] ?? best
}

interface Board {
  /** Record a submission; whether the attacker keeps it. */
  submit(losses: Float64Array, loss: number, trainLoss: number): boolean
  /** What the board would report for the vote, leaving it unchanged. */
  peek(losses: Float64Array, loss: number, trainLoss: number, t: number): number
  readonly spent: number
}

function boardOf(mechanism: AttackMechanism, input: AttackInput, n: number): Board {
  const scale = 10 ** input.digits
  switch (mechanism) {
    case 'exact':
      return { submit: (_, loss) => loss <= 0.5, peek: (_, loss) => loss, spent: 0 }
    case 'rounded': {
      const round = (x: number) => Math.round(x * scale) / scale
      return { submit: (_, loss) => round(loss) <= 0.5, peek: (_, loss) => round(loss), spent: 0 }
    }
    case 'ladder': {
      // R_0 = ∞: the first submission always moves the board.
      let best = Number.POSITIVE_INFINITY
      return {
        submit: (_, loss) => {
          const next = ladderStep(loss, best, input.eta)
          const moved = next !== best
          best = next
          return moved
        },
        peek: (_, loss) => ladderStep(loss, best, input.eta),
        spent: 0,
      }
    }
    case 'parameter-free': {
      // Blum and Hardt's Figure 2: beat the best by s/√n, s the sample sd of the loss differences from the best's
      // losses (all zeros at the start); report the mean to precision 1/n.
      let best = Number.POSITIVE_INFINITY
      let previous = new Float64Array(n)
      const decide = (losses: Float64Array, loss: number): number | undefined => {
        const s = std(
          losses.map((v, i) => v - previous[i]),
          { ddof: 1 },
        )
        return loss < best - s / Math.sqrt(n) ? Math.round(loss * n) / n : undefined
      }
      return {
        submit: (losses, loss) => {
          const r = decide(losses, loss)
          if (r === undefined) return false
          best = r
          previous = Float64Array.from(losses)
          return true
        },
        peek: (losses, loss) => decide(losses, loss) ?? best,
        spent: 0,
      }
    }
    case 'thresholdout': {
      // Dwork et al. (2015): answer from the training set unless the holdout disagrees by more than T + γ + η.
      const T = input.threshold
      const sigma = input.sigma
      const lap = (b: number, ...path: (string | number)[]) =>
        toFlat(laplace(keyFromPath(input.seed, 'reusable-holdout', 'thresholdout', ...path), [1], 0, b))[0] ?? 0
      let noisy = T + lap(2 * sigma, 'gamma', -1 >>> 0)
      let spent = 0
      let query = 0
      return {
        submit: (_, loss, trainLoss) => {
          const t = query++
          let answer = trainLoss
          if (Math.abs(loss - trainLoss) > noisy + lap(4 * sigma, 'eta', t)) {
            answer = loss + lap(sigma, 'xi', t)
            noisy = T + lap(2 * sigma, 'gamma', t)
            spent += 1
          }
          return answer <= 0.5
        },
        peek: (_, loss, trainLoss, t) =>
          Math.abs(loss - trainLoss) > noisy + lap(4 * sigma, 'vote-eta', t)
            ? loss + lap(sigma, 'vote-xi', t)
            : trainLoss,
        get spent() {
          return spent
        },
      }
    }
  }
}

/** n random bits from the key at `path`. */
function bits(seed: number, n: number, ...path: (string | number)[]): Uint8Array {
  return Uint8Array.from(toFlat(randint(keyFromPath(seed, 'reusable-holdout', ...path), [n], 0, 2)))
}

/** The 0/1 losses of `u` against `y` into `out`, and their mean. */
function zeroOne(u: Uint8Array, y: Uint8Array, out: Float64Array): number {
  let s = 0
  for (let j = 0; j < y.length; j++) {
    out[j] = u[j] === y[j] ? 0 : 1
    s += out[j]
  }
  return s / y.length
}

/** The attack against each mechanism, on the same labels and submissions. */
export function boostingAttack(input: AttackInput, progress: (fraction: number) => void): AttackSeries[] {
  const { n, k, seed } = input
  const withTrain = input.mechanisms.includes('thresholdout')
  const y = bits(seed, n, 'labels')
  const yFresh = bits(seed, n, 'fresh')
  const yTrain = withTrain ? bits(seed, n, 'train-labels') : new Uint8Array(0)
  const ties = bits(seed, 2 * n, 'ties')
  const runs = input.mechanisms.map((m) => ({
    board: boardOf(m, input, n),
    train: m === 'thresholdout',
    counts: new Int32Array(n),
    countsTrain: new Int32Array(n),
    vote: new Uint8Array(n),
    voteTrain: new Uint8Array(n),
    voteLosses: new Float64Array(n),
    voteLoss: Number.NaN,
    voteFresh: Number.NaN,
    voteTrainLoss: Number.NaN,
    kept: 0,
    out: { reported: [] as number[], fresh: [] as number[], kept: [] as number[] },
  }))
  const scratch = new Float64Array(n)
  const losses = new Float64Array(n)
  const recount = (r: (typeof runs)[number]) => {
    for (let j = 0; j < n; j++) r.vote[j] = r.counts[j] > 0 ? 1 : r.counts[j] < 0 ? 0 : ties[j]
    r.voteLoss = zeroOne(r.vote, y, r.voteLosses)
    r.voteFresh = zeroOne(r.vote, yFresh, scratch)
    if (r.train) {
      for (let j = 0; j < n; j++) r.voteTrain[j] = r.countsTrain[j] > 0 ? 1 : r.countsTrain[j] < 0 ? 0 : ties[n + j]
      r.voteTrainLoss = zeroOne(r.voteTrain, yTrain, scratch)
    }
  }
  runs.forEach(recount)
  for (let t = 0; t < k; t++) {
    const u = bits(seed, n, 'submission', t)
    const uTrain = withTrain ? bits(seed, n, 'submission-train', t) : u
    const loss = zeroOne(u, y, losses)
    const trainLoss = withTrain ? zeroOne(uTrain, yTrain, scratch) : Number.NaN
    for (const r of runs) {
      if (r.board.submit(losses, loss, trainLoss)) {
        r.kept++
        for (let j = 0; j < n; j++) r.counts[j] += u[j] === 1 ? 1 : -1
        if (r.train) for (let j = 0; j < n; j++) r.countsTrain[j] += uTrain[j] === 1 ? 1 : -1
        recount(r)
      }
      r.out.kept.push(r.kept)
      r.out.fresh.push(r.voteFresh)
      r.out.reported.push(r.board.peek(r.voteLosses, r.voteLoss, r.voteTrainLoss, t))
    }
    if (t % 50 === 0) progress(t / k)
  }
  return runs.map((r) => ({ ...r.out, spent: r.board.spent }))
}
