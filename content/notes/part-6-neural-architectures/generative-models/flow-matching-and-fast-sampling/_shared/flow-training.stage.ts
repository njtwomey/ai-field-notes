/**
 * The training runs of the flow-matching and rectified-flow figures, in the site's stage worker. Flow matching trains the
 * velocity network of `velocity-net.ts` by regression onto x₁ − x₀ at x_t = (1 − t) x₀ + t x₁, with x₀ ~ N(0, I) drawn
 * independently of the data point x₁ and t ~ U(0, 1) (`trainFlowMatching`, Adam with cosine decay). Reflow (Liu et al.,
 * 2023) then pairs fresh noise with the current model's own output (`reflowPairs`: RK4, 16 steps) and fine-tunes a copy
 * of the network on those fixed pairs, once per round.
 */
import type { Params } from 'omai-engine/nn'
import { adam, cosineDecay } from 'omai-engine/optim'
import { keyFromPath, normal } from 'omai-engine/random'
import { reflowPairs, trainFlowMatching } from 'omai-engine/stochastic'
import type { TensorLike } from 'omai-engine/tensor'
import { type FlowDataset, flowData, packParams, type PackedParams, velocityNetwork, velocityOf } from './velocity-net'

/** What one run needs. */
export interface FlowTrainInput {
  readonly dataset: FlowDataset
  /** Flow-matching steps (minibatches of 128). */
  readonly steps: number
  /** Adam's peak learning rate. */
  readonly rate: number
  /** Reflow rounds after the first model (0 for flow matching alone). */
  readonly reflowRounds: number
  /** Fine-tuning steps per reflow round. */
  readonly reflowSteps: number
}

/** One trained model: its parameters and its minibatch loss over training. */
export interface TrainedFlow {
  readonly params: PackedParams
  readonly loss: { readonly step: number[]; readonly value: number[] }
}

/** The data and the models: index 0 is the flow-matching model (1-rectified flow), index k the k-th reflow. */
export interface FlowTrainResult {
  readonly data: number[][]
  readonly models: TrainedFlow[]
}

const BATCH = 128
/** Noise samples paired with model outputs in each reflow round. */
const PAIRS = 1024
/** Points of a loss curve: the mean minibatch loss over this many windows. */
const WINDOWS = 40

/**
 * The mean of the per-step losses over windows of steps/40 steps, as the squared norm ‖v − (x₁ − x₀)‖² of the note:
 * the engine's loss is the mean over the two coordinates, so it is doubled.
 */
function windowed(losses: readonly number[]): { step: number[]; value: number[] } {
  const every = Math.max(1, Math.floor(losses.length / WINDOWS))
  const curve = { step: [] as number[], value: [] as number[] }
  let total = 0
  for (let s = 0; s < losses.length; s++) {
    total += losses[s] ?? 0
    if ((s + 1) % every === 0 || s + 1 === losses.length) {
      curve.step.push(s + 1)
      curve.value.push((2 * total) / ((s % every) + 1))
      total = 0
    }
  }
  return curve
}

/** Train the network from `start` (fresh when undefined) by flow matching on `data`, paired with `noise` when given. */
function fit(
  start: Params | undefined,
  data: TensorLike,
  noise: TensorLike | undefined,
  steps: number,
  rate: number,
  round: number,
  onStep: (fraction: number) => void,
): { params: Params; loss: { step: number[]; value: number[] } } {
  const network = velocityNetwork()
  if (start) network.module.setParams(start)
  const run = trainFlowMatching(network, data, {
    steps,
    optimizer: adam({ learningRate: cosineDecay(rate, steps, 0.05) }),
    batch: BATCH,
    key: keyFromPath(0, 9, round),
    ...(noise === undefined ? {} : { noise }),
    onProgress: (step) => {
      if (step % Math.max(1, Math.floor(steps / WINDOWS)) === 0 || step === steps) onStep(step / steps)
    },
  })
  return { params: run.params as Params, loss: windowed(run.losses) }
}

/**
 * Train a flow-matching model, then `reflowRounds` rounds of reflow.
 *
 * @param input - Dataset, steps, rate and reflow settings.
 * @param progress - Reports the fraction done.
 * @returns The data and the packed models.
 */
export function trainFlows(input: FlowTrainInput, progress: (fraction: number) => void): FlowTrainResult {
  const points = flowData(input.dataset)
  const rounds = Math.max(0, Math.min(2, Math.round(input.reflowRounds)))
  const work = input.steps + rounds * input.reflowSteps
  let done = 0
  const report = (steps: number) => (fraction: number) => progress((done + fraction * steps) / work)

  const first = fit(undefined, points, undefined, input.steps, input.rate, 0, report(input.steps))
  done += input.steps
  const models: TrainedFlow[] = [{ params: packParams(first.params), loss: first.loss }]

  let current = first.params
  for (let r = 1; r <= rounds; r++) {
    // Couple fresh noise with the current model's own samples: the ODE from t = 0 to t = 1.
    const { z0, z1 } = reflowPairs(velocityOf(current), normal(keyFromPath(0, 12, r), [PAIRS, 2]), {
      solver: 'rk4',
      steps: 16,
    })
    const next = fit(current, z1, z0, input.reflowSteps, input.rate, r, report(input.reflowSteps))
    done += input.reflowSteps
    models.push({ params: packParams(next.params), loss: next.loss })
    current = next.params
  }
  return { data: points, models }
}
