/**
 * Offline Q-learning from a fixed log, with and without CQL's conservative term, on omai-engine: an ε-noisy threshold
 * policy on CartPole-v1 (push towards the pole's lean, a random push with probability ε) is logged with
 * `collectDataset`; the same Q-learner (`cqlLearner`, Huber TD loss, target copied every 100 updates, Adam, batches of
 * 64) is trained on the log by `offlineAlgorithm` twice, with weight α and without the term (offline DQN); at 21
 * checkpoints the greedy policy plays five fresh episodes (`evaluatePolicy`). The learner reports its regulariser only
 * when α > 0, so offline DQN runs with α = 1e-9 (no effect on training): batch mean Q(o, a_logged) plus the regulariser
 * is then the batch mean of log Σₐ exp Q(o, a), a soft max over actions on the logged states (omai's offline learners
 * have no Q readout). Run by ./offline.worker.ts.
 */
import { collectDataset, cqlLearner, offlineAlgorithm } from 'omai-engine/agents'
import { cartPole } from 'omai-engine/environments'
import { keyFromPath, uniform } from 'omai-engine/random'
import { evaluatePolicy, timeLimit, type Policy } from 'omai-engine/rl'
import { toFlat } from 'omai-engine/tensor'
import { iterate } from 'omai-engine/trace'

export interface OfflineSettings {
  readonly episodes: number
  readonly epsilon: number
  readonly steps: number
  readonly alpha: number
  readonly seed: number
}

/** The learner at one checkpoint. */
export interface OfflineCheckpoint {
  readonly step: number
  /** Mean return of the greedy policy over five fresh episodes. */
  readonly greedyReturn: number
  /** Mean log Σₐ exp Q(o, a) (a soft max_a Q) on the logged states of the batches since the last checkpoint. */
  readonly softMaxQ: number
  /** Mean of CQL's regulariser E[log Σₐ exp Q(o, a) − Q(o, a_logged)] over those batches. */
  readonly cqlTerm: number
}

export interface OfflineRun {
  readonly log: { readonly n: number; readonly returns: readonly number[] }
  readonly cql: readonly OfflineCheckpoint[]
  readonly dqn: readonly OfflineCheckpoint[]
}

export const CHECKPOINTS = 20
const EVAL_EPISODES = 5
/** The weight that makes the learner report its regulariser without changing what it learns. */
const REPORT_ONLY = 1e-9

/** Train both learners on one log (the worker's job). */
export function offlineComparison(s: OfflineSettings, progress: (fraction: number) => void): OfflineRun {
  const env = timeLimit(cartPole.create(), 500)
  const behaviour: Policy<readonly number[], number> = (o, k) => {
    const u = toFlat(uniform(k, [2]))
    if ((u[0] ?? 1) < s.epsilon) return (u[1] ?? 0) < 0.5 ? 0 : 1
    return (o[2] ?? 0) > 0 ? 1 : 0
  }
  const data = collectDataset(env, behaviour, { episodes: s.episodes, key: keyFromPath(s.seed, 'lab/offline/log') })
  const returns: number[] = []
  let acc = 0
  for (const t of data) {
    acc += t.reward
    if (t.terminated || t.truncated) {
      returns.push(acc)
      acc = 0
    }
  }
  const every = Math.max(1, Math.round(s.steps / CHECKPOINTS))
  const train = (alpha: number, index: number): OfflineCheckpoint[] => {
    const learner = cqlLearner<readonly number[]>(env, { alpha: Math.max(alpha, REPORT_ONLY) })
    const alg = offlineAlgorithm(learner, data, { steps: s.steps, batchSize: 64 })
    const out: OfflineCheckpoint[] = []
    let q = 0
    let reg = 0
    let n = 0
    for (const { state } of iterate(alg, { key: keyFromPath(s.seed, 'lab/offline/train'), maxSteps: s.steps + 1 })) {
      const l = state.learner
      if (state.step > 0) {
        q += l.qValue
        reg += l.regulariser
        n += 1
      }
      if (state.step % every === 0 || state.step === s.steps) {
        const greedy = evaluatePolicy(env, (o) => learner.greedy(l, o), {
          episodes: EVAL_EPISODES,
          key: keyFromPath(s.seed, `lab/offline/evaluate/${state.step}`),
        })
        out.push({
          step: state.step,
          greedyReturn: greedy.meanReturn,
          softMaxQ: n > 0 ? (q + reg) / n : Number.NaN,
          cqlTerm: n > 0 ? reg / n : Number.NaN,
        })
        q = 0
        reg = 0
        n = 0
        progress((index + state.step / s.steps) / 2)
      }
    }
    return out
  }
  return { log: { n: data.length, returns }, cql: train(s.alpha, 0), dqn: train(0, 1) }
}
