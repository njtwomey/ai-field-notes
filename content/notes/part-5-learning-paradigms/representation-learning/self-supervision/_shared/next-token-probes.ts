/**
 * The study of the autoregressive-pretraining figure, composed from engine calls. Sequences come from a hidden Markov
 * model (`hiddenMarkovModel`, `hmmSample`) whose four states run round a cycle s0 → s1 → s2 → s3 → s0: each step
 * advances with probability `advance` and otherwise jumps to one of the other three states. States s0 and s1 emit
 * the token x, and s2 and s3 the token y, each flipped with probability `noise`. A token alone cannot tell s0 from s1,
 * so predicting the next token needs the position in the cycle, which only the history reveals.
 *
 * A small causal transformer (`Embedding`, `blocks.TransformerBlock`, a `Linear` head) is trained with Adam on
 * next-token cross-entropy. Every few steps the run records the held-out next-token loss. At the end, a linear probe is
 * fitted on each layer's hidden states, of the trained network and of the same network at initialisation, to read off
 * the hidden state: a softmax probe with a small ridge penalty, fitted by L-BFGS (`explain.trainProbe`). The forward
 * filter (`forwardFilter`) gives the two references: the best possible next-token loss (the entropy rate) and the best
 * possible state accuracy from the tokens seen so far.
 */
import { valueAndGrad } from 'omai-engine/autodiff'
import { trainProbe } from 'omai-engine/explain'
import { crossEntropy } from 'omai-engine/losses'
import { blocks, Embedding, functional, Linear, type Params } from 'omai-engine/nn'
import { adam, applyUpdates } from 'omai-engine/optim'
import { forwardFilter, hiddenMarkovModel, hmmChain, hmmSample } from 'omai-engine/pgm'
import { foldIn, keyFromPath } from 'omai-engine/random'
import { reshape, tensor, toArray, toFlat, type Value } from 'omai-engine/tensor'

/** The number of hidden states. */
export const STATES = 4
/** The tokens: x for states s0 and s1, y for s2 and s3. */
export const TOKENS = ['x', 'y']
/** The sequence length the model is trained and probed on. */
export const LENGTH = 16
/** The width of the model. */
export const WIDTH = 16
const BATCH = 16
const TRAIN_SEQUENCES = 1024
const PROBE_SEQUENCES = 192
const PROBE_TRAIN_SHARE = 0.7
const EVERY = 10
/** The ridge penalty of the probes. */
const PROBE_PENALTY = 1e-3

/** The input of {@link nextTokenStudy}. */
export interface NextTokenInput {
  /** The probability of moving one step round the cycle, in [0, 1]. */
  readonly advance: number
  /** The probability that a state emits the other token, in [0, 0.5]. */
  readonly noise: number
  /** The number of transformer blocks. */
  readonly layers: number
  readonly steps: number
  readonly learningRate: number
  readonly seed: number
}

/** The held-out next-token loss at one training step, in nats per token. */
export interface LossCheckpoint {
  readonly step: number
  readonly loss: number
}

/** A finished study. */
export interface NextTokenResult {
  readonly input: NextTokenInput
  readonly losses: LossCheckpoint[]
  /** The best possible next-token loss from the history (the forward filter's predictive cross-entropy). */
  readonly entropyRate: number
  /** The loss of predicting the token frequencies without the history. */
  readonly unigramLoss: number
  /** Held-out probe accuracy for the hidden state, per layer: index 0 is the token embedding, l the output of block l. */
  readonly trained: number[]
  readonly untrained: number[]
  /** The accuracy of the forward filter's most probable state: the best any probe can do. */
  readonly filterAccuracy: number
  /** The accuracy of the most probable state given the current token alone. */
  readonly tokenAccuracy: number
  /** Seconds spent training. */
  readonly seconds: number
}

/** The emission probabilities, one row per state: s0 and s1 emit x, s2 and s3 emit y, each flipped with probability noise. */
export const emissions = (noise: number): number[][] =>
  Array.from({ length: STATES }, (_, i) => (i < STATES / 2 ? [1 - noise, noise] : [noise, 1 - noise]))

/** The cyclic four-state model for the given advance and noise probabilities. */
export function cyclicModel(advance: number, noise: number) {
  const states = Array.from({ length: STATES }, (_, i) => `s${i}`)
  const transition = states.map((_, i) =>
    states.map((_, j) => (j === (i + 1) % STATES ? advance : (1 - advance) / (STATES - 1))),
  )
  return hiddenMarkovModel({
    states,
    initial: states.map(() => 1 / STATES),
    transition,
    emission: { kind: 'categorical', symbols: TOKENS, probabilities: emissions(noise) },
  })
}

interface Model {
  readonly embed: Params
  readonly blocks: Params[]
  readonly head: Params
}

/** Train the model and probe its layers. */
export function nextTokenStudy(
  input: NextTokenInput,
  progress: (fraction: number) => void = () => {},
): NextTokenResult {
  const { advance, noise, layers, steps, learningRate, seed } = input
  const root = keyFromPath(seed, 7)
  const hmm = cyclicModel(advance, noise)
  const train = Array.from({ length: TRAIN_SEQUENCES }, (_, i) =>
    hmmSample(hmm, foldIn(foldIn(root, 1), i), LENGTH + 1),
  )
  const held = Array.from({ length: PROBE_SEQUENCES }, (_, i) => hmmSample(hmm, foldIn(foldIn(root, 2), i), LENGTH + 1))

  const embed = functional(new Embedding(TOKENS.length, WIDTH))
  const stack = Array.from({ length: layers }, (_, l) =>
    functional(new blocks.TransformerBlock(WIDTH, 2, { gated: false, hidden: 2 * WIDTH, key: foldIn(root, 100 + l) })),
  )
  const head = functional(new Linear(WIDTH, TOKENS.length))
  const init: Model = {
    embed: embed.init(foldIn(root, 3)),
    blocks: stack.map((b, l) => b.init(foldIn(root, 10 + l))),
    head: head.init(foldIn(root, 4)),
  }
  /** The residual stream after the embedding and after each block, each [B, T, D]. */
  const hidden = (p: Model, ids: Value): Value[] => {
    const out: Value[] = [embed.apply(p.embed, ids)]
    for (let l = 0; l < layers; l++)
      out.push((stack[l]!.apply(p.blocks[l]!, out[l]!) as unknown as { output: Value }).output)
    return out
  }
  const batchOf = (seqs: { observations: number[] }[]) => ({
    ids: tensor(
      seqs.map((s) => s.observations.slice(0, LENGTH)),
      { dtype: 'int32' },
    ),
    next: tensor(
      seqs.flatMap((s) => s.observations.slice(1, LENGTH + 1)),
      { dtype: 'int32' },
    ),
    n: seqs.length,
  })
  const lossOf = (p: Model, b: ReturnType<typeof batchOf>): Value =>
    crossEntropy(reshape(head.apply(p.head, hidden(p, b.ids)[layers]!), [b.n * LENGTH, TOKENS.length]), b.next)
  const heldBatch = batchOf(held as { observations: number[] }[])

  const opt = adam({ learningRate })
  let params = init
  let state = opt.init(params)
  const losses: LossCheckpoint[] = [{ step: 0, loss: toFlat(lossOf(params, heldBatch))[0] as number }]
  const start = performance.now()
  for (let step = 1; step <= steps; step++) {
    const seqs = Array.from(
      { length: BATCH },
      (_, b) => train[((step - 1) * BATCH + b) % TRAIN_SEQUENCES] as { observations: number[] },
    )
    const batch = batchOf(seqs)
    const { grad } = valueAndGrad((p: Model) => lossOf(p, batch))(params)
    const u = opt.update(grad, state, params)
    state = u.state
    params = applyUpdates(params, u.updates) as Model
    if (step % EVERY === 0 || step === steps)
      losses.push({ step, loss: toFlat(lossOf(params, heldBatch))[0] as number })
    progress((0.85 * step) / steps)
  }
  const seconds = (performance.now() - start) / 1000

  // The references from the forward filter, on the positions the probes are scored on.
  const E = emissions(noise)
  let predictive = 0
  let filterHits = 0
  let tokenHits = 0
  let count = 0
  const nTrain = Math.round(PROBE_TRAIN_SHARE * PROBE_SEQUENCES)
  const first = TOKENS.map((_, o) => E.reduce((a, row) => a + (row[o] ?? 0) / STATES, 0))
  for (const [i, s] of held.entries()) {
    const obs = s.observations as number[]
    const f = forwardFilter(hmmChain(hmm, obs))
    predictive += -(f.logLikelihood - Math.log(first[obs[0]!]!))
    if (i < nTrain) continue
    for (let t = 0; t < LENGTH; t++) {
      const z = s.states[t]
      const belief = f.filtered[t] as number[]
      if (belief.indexOf(Math.max(...belief)) === z) filterHits += 1
      const column = E.map((row) => row[obs[t]!] ?? 0)
      // Ties between the two states of a token are split evenly.
      const best = Math.max(...column)
      const ties = column.flatMap((v, k) => (v === best ? [k] : []))
      if (ties.includes(z as number)) tokenHits += 1 / ties.length
      count += 1
    }
  }
  const p = TOKENS.map((_, o) =>
    held.reduce((a, s) => a + (s.observations as number[]).slice(1).filter((v) => v === o).length, 0),
  )
  const total = p.reduce((a, b) => a + b, 0)
  const unigramLoss = -p.reduce((a, c) => a + (c > 0 ? (c / total) * Math.log(c / total) : 0), 0)

  // Probes: fit on the first 70% of the held-out sequences, score on the rest.
  const labels = held.flatMap((s) => (s.states as number[]).slice(0, LENGTH))
  const probeKey = foldIn(root, 7)
  const split = nTrain * LENGTH
  const fitRows = Array.from({ length: split }, (_, i) => i)
  const probe = (h: Value, layer: number): number => {
    const rows = (toArray(h) as number[][][]).flat()
    return trainProbe(
      rows,
      labels,
      { classes: STATES, alpha: PROBE_PENALTY, key: foldIn(probeKey, layer) },
      fitRows,
    ).accuracy(rows.slice(split), labels.slice(split))
  }
  const trained = hidden(params, heldBatch.ids).map(probe)
  progress(0.93)
  const untrained = hidden(init, heldBatch.ids).map(probe)
  progress(1)
  return {
    input,
    losses,
    entropyRate: predictive / (PROBE_SEQUENCES * LENGTH),
    unigramLoss,
    trained,
    untrained,
    filterAccuracy: filterHits / count,
    tokenAccuracy: tokenHits / count,
    seconds,
  }
}
