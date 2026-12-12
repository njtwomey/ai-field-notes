/**
 * The training runs of the flow-matching and rectified-flow figures, in the site's stage worker. Flow matching trains the
 * velocity network of `velocity-net.ts` by regression onto x₁ − x₀ at x_t = (1 − t) x₀ + t x₁, with x₀ ~ N(0, I) drawn
 * independently of the data point x₁ and t ~ U(0, 1), using the engine's `trainStep` and Adam with cosine decay.
 * Reflow (Liu et al., 2023) then pairs fresh noise with the current model's own output (the ODE solved by `odeint`
 * with RK4, 16 steps) and fine-tunes a copy of the network on those fixed pairs, once per round.
 */
import { rk4, odeint } from 'omai-engine/dynamics/ode'
import { trainState, trainStep, type TrainState } from 'omai-engine/nn'
import { adam, cosineDecay } from 'omai-engine/optim'
import { foldIn, keyFromPath, normal, randint, uniform } from 'omai-engine/random'
import {
  add,
  concat,
  mean,
  mul,
  reshape,
  square,
  sub,
  sum,
  take,
  tensor,
  type Tensor,
  toArray,
  type Value,
} from 'omai-engine/tensor'
import {
  DATA_SIZE,
  type FlowDataset,
  flowData,
  packParams,
  type PackedParams,
  timeFeatures,
  velocityNetwork,
  velocityOf,
} from './velocity-net'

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

/** Train one model on pairs drawn by `pairs(step)`, starting from `start`. */
function fit(
  start: TrainState,
  steps: number,
  rate: number,
  pairs: (step: number) => { x0: Value; x1: Value },
  round: number,
  onStep: (fraction: number) => void,
): { state: TrainState; loss: { step: number[]; value: number[] } } {
  const net = velocityNetwork()
  const optimizer = adam({ learningRate: cosineDecay(rate, steps, 0.05) })
  let state: TrainState = { ...start, optState: optimizer.init(start.params) }
  const loss = { step: [] as number[], value: [] as number[] }
  const every = Math.max(1, Math.floor(steps / 40))
  let total = 0
  for (let s = 0; s < steps; s++) {
    const key = keyFromPath(0, 9, round, s)
    const { x0, x1 } = pairs(s)
    const t = uniform(foldIn(key, 0), [BATCH, 1])
    const xt = add(mul(sub(1, t), x0), mul(t, x1))
    const target = sub(x1, x0)
    state = trainStep(
      net,
      state,
      concat([xt, timeFeatures(t)], 1),
      (out) => mean(sum(square(sub(out, target)), -1)),
      optimizer,
    )
    total += state.loss
    if ((s + 1) % every === 0 || s + 1 === steps) {
      loss.step.push(s + 1)
      loss.value.push(total / ((s % every) + 1))
      total = 0
      onStep((s + 1) / steps)
    }
  }
  return { state, loss }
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
  const data = tensor(points)
  const net = velocityNetwork()
  const rounds = Math.max(0, Math.min(2, Math.round(input.reflowRounds)))
  const work = input.steps + rounds * input.reflowSteps
  let done = 0
  const report = (steps: number) => (fraction: number) => progress((done + fraction * steps) / work)

  const first = fit(
    trainState(net, adam({ learningRate: input.rate }), keyFromPath(0, 10)),
    input.steps,
    input.rate,
    (s) => {
      const key = keyFromPath(0, 11, s)
      return {
        x0: normal(foldIn(key, 0), [BATCH, 2]),
        x1: take(data, randint(foldIn(key, 1), [BATCH], 0, DATA_SIZE), 0),
      }
    },
    0,
    report(input.steps),
  )
  done += input.steps
  const models: TrainedFlow[] = [{ params: packParams(first.state.params), loss: first.loss }]

  let current = first.state
  for (let r = 1; r <= rounds; r++) {
    // Couple fresh noise with the current model's own samples: the ODE from t = 0 to t = 1.
    const z = normal(keyFromPath(0, 12, r), [PAIRS, 2])
    const v = velocityOf(current.params)
    const ends = odeint(v, z, [0, 1], { method: rk4({ dt: 1 / 16 }) })
    const image = reshape(take(ends, tensor([1]), 0), [PAIRS, 2]) as Tensor
    const next = fit(
      current,
      input.reflowSteps,
      input.rate,
      (s) => {
        const rows = randint(keyFromPath(0, 13, r, s), [BATCH], 0, PAIRS)
        return { x0: take(z, rows, 0), x1: take(image, rows, 0) }
      },
      r,
      report(input.reflowSteps),
    )
    done += input.reflowSteps
    models.push({ params: packParams(next.state.params), loss: next.loss })
    current = next.state
  }
  return { data: toArray(data) as number[][], models }
}
