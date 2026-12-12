/**
 * The neural ODE figure's training run, in the site's stage worker: a neural ODE, an augmented neural ODE (Dupont,
 * Doucet and Teh, 2019) or a ResNet of Euler steps trained with omai's `fit` on a disc inside a ring (classification) or
 * the reflection g(x) = −x on [−1, 1] (regression), then the flow of the trained field sampled at 61 times for the
 * animation. The field is a two-hidden-layer tanh `mlp`, wrapped in omai's `ODEBlock` or `AugmentedODEBlock` and
 * integrated by `odeSolver` (RK4 or Euler, step 0.1), with gradients through the solver's steps.
 */
import { xy, xyClasses } from 'omai-engine/data'
import { odeSolver } from 'omai-engine/dynamics/ode'
import { crossEntropy, mse } from 'omai-engine/losses'
import { blocks, fit, Lambda, Linear, mlp, Residual, Sequential, Tanh, type Module, type Params } from 'omai-engine/nn'
import { adam } from 'omai-engine/optim'
import { foldIn, keyFromPath, uniform } from 'omai-engine/random'
import { concat, mul, sliceAxis, tensor, toFlat, zeros, type Value } from 'omai-engine/tensor'

export type NeuralOdeData = 'disc' | 'reflection'
export type NeuralOdeKind = 'node' | 'anode' | 'resnet'
export type NeuralOdeSolver = 'rk4' | 'euler'

export interface NeuralOdeInput {
  readonly data: NeuralOdeData
  readonly kind: NeuralOdeKind
  readonly solver: NeuralOdeSolver
  /** Adam steps. */
  readonly steps: number
  /** Adam's learning rate. */
  readonly learningRate: number
}

export interface NeuralOdeRun {
  readonly input: NeuralOdeInput
  /** The data's dimension d (2 for the disc, 1 for the reflection). */
  readonly dim: number
  /** The ODE state's dimension S (d, plus one for the augmented model). */
  readonly stateDim: number
  /** The frame times on [0, 1]. */
  readonly times: number[]
  /** The class of each shown point (zeros for the reflection). */
  readonly labels: number[]
  /** States of the shown points at each frame time, [frames × P × S] row-major. */
  readonly paths: number[]
  /** The minibatch loss at each step. */
  readonly loss: number[]
  /** Field evaluations of one forward pass from t = 0 to 1 (0 for the ResNet, which takes 10 blocks). */
  readonly evaluations: number
}

const HIDDEN = 32
const DEPTH = 10
const FRAMES = 61
const STEP = 0.1
const DISC_N = 240
/** Points whose flow is drawn, evenly spaced through the data. */
const SHOWN = 160

/**
 * A disc inside a ring: n points uniform by area on the disc r ≤ 0.5 (class 0) and on the annulus 1 ≤ r ≤ 1.5 (class 1),
 * split between them in proportion to their areas. A flow of the plane cannot make the two classes linearly separable.
 */
function discInRing(n: number): { x: number[][]; y: number[] } {
  const [r1, r2, r3] = [0.5, 1, 1.5]
  const u = toFlat(uniform(keyFromPath(0, 'neural-ode-explorer', 'disc-in-ring'), [n, 2]))
  const inner = Math.round((n * r1 * r1) / (r1 * r1 + r3 * r3 - r2 * r2))
  const x: number[][] = []
  const y: number[] = []
  for (let i = 0; i < n; i++) {
    const outer = i >= inner
    const [a, b] = outer ? [r2, r3] : [0, r1]
    const r = Math.sqrt(a * a + (u[2 * i] ?? 0) * (b * b - a * a))
    const phi = 2 * Math.PI * (u[2 * i + 1] ?? 0)
    x.push([r * Math.cos(phi), r * Math.sin(phi)])
    y.push(outer ? 1 : 0)
  }
  return { x, y }
}

/** Rows centred per column and scaled by one factor, so the standard deviation over all entries is 1. */
function standardise(x: number[][]): number[][] {
  const d = x[0]?.length ?? 0
  const mean = Array.from({ length: d }, (_, j) => x.reduce((s, row) => s + (row[j] ?? 0), 0) / x.length)
  const centred = x.map((row) => row.map((v, j) => v - (mean[j] ?? 0)))
  const sd = Math.sqrt(centred.reduce((s, row) => s + row.reduce((t, v) => t + v * v, 0), 0) / (x.length * d)) || 1
  return centred.map((row) => row.map((v) => v / sd))
}

export function trainNeuralOde(input: NeuralOdeInput, progress: (fraction: number) => void): NeuralOdeRun {
  const { data, kind, solver, steps, learningRate } = input
  const classify = data === 'disc'
  const set = classify
    ? (() => {
        const d = discInRing(DISC_N)
        return { x: standardise(d.x), y: d.y }
      })()
    : (() => {
        const x = Array.from({ length: 40 }, (_, i) => -1 + (2 * i) / 39)
        return { x: x.map((v) => [v]), y: x.map((v) => -v) }
      })()
  const n = set.x.length
  const dim = set.x[0]?.length ?? 1
  const stateDim = kind === 'anode' ? dim + 1 : dim
  const root = keyFromPath(42, 'neural-ode-explorer', kind)

  // The field's evaluations are counted by wrapping the solver.
  let evaluations = 0
  const base = odeSolver(solver === 'rk4' ? 'RK4' : 'Euler', { dt: STEP })
  const counted: typeof base = (f, y0, ts) =>
    base(
      (t, y) => {
        evaluations += 1
        return f(t, y)
      },
      y0,
      ts,
    )
  const field = () => mlp([stateDim, HIDDEN, HIDDEN, stateDim], { activation: () => new Tanh(), key: foldIn(root, 0) })
  let block: blocks.ODEBlock | null = null
  let flow: Module
  if (kind === 'resnet') {
    // z_{k+1} = z_k + (1/N) f_k(z_k), with untied weights per block.
    flow = new Sequential(
      ...Array.from(
        { length: DEPTH },
        (_, k) =>
          new Residual(
            new Sequential(
              mlp([stateDim, HIDDEN, HIDDEN, stateDim], { activation: () => new Tanh(), key: foldIn(root, 10 + k) }),
              new Lambda((z) => mul(z, 1 / DEPTH)),
            ),
          ),
      ),
    )
  } else {
    block =
      kind === 'anode'
        ? new blocks.AugmentedODEBlock(field(), stateDim - dim, { solver: counted })
        : new blocks.ODEBlock(field(), { solver: counted })
    flow = block
  }
  // A linear readout to two logits, or the first d state coordinates for the regression.
  const head: Module = classify
    ? new Linear(stateDim, 2, { key: foldIn(root, 1) })
    : new Lambda(
        (z) => sliceAxis(z, -1, 0, dim),
        (s) => [...s.slice(0, -1), dim],
      )
  const model = new Sequential(flow, head)

  const result = fit(
    model,
    classify
      ? xyClasses(set.x, set.y)
      : xy(
          set.x,
          set.y.map((v) => [v]),
        ),
    {
      loss: classify ? (p, t) => crossEntropy(p, t) : (p, t) => mse(p, t),
      phases: [{ optimizer: adam({ learningRate }), steps }],
      batchSize: Math.min(128, n),
      clipNorm: 1,
      key: foldIn(root, 2),
      callbacks: [
        { name: 'progress', onBatchEnd: (ctx: { step: number }) => progress(Math.min(0.95, ctx.step / steps)) },
      ],
    },
  )

  // The trained flow of every point at the frame times.
  const times = Array.from({ length: FRAMES }, (_, i) => i / (FRAMES - 1))
  const flowParams = (result.params['0'] ?? {}) as Params
  const shown = Array.from({ length: Math.min(SHOWN, n) }, (_, i) =>
    Math.round((i * (n - 1)) / Math.max(1, Math.min(SHOWN, n) - 1)),
  )
  const x0 = tensor(shown.map((i) => set.x[i] ?? []))
  const z0: Value = kind === 'anode' ? concat([x0, zeros([shown.length, stateDim - dim])], -1) : x0
  let states: Value[]
  evaluations = 0
  if (block !== null) {
    const b = block
    const trained = (t: number, y: Value) => b.vectorField(flowParams, t, y)
    // One forward pass of the shown points counts the evaluations; the frames come from an uncounted solve.
    counted(trained, z0, [0, 1])
    states = base(trained, z0, times)
  } else {
    const layers = (flow as Sequential).layers
    const after: Value[] = [z0]
    let z: Value = z0
    layers.forEach((layer, k) => {
      z = layer.apply((flowParams[String(k)] ?? {}) as Params, z)
      after.push(z)
    })
    // Block k ends at time (k + 1)/N; each frame shows the state nearest its time.
    states = times.map((t) => after[Math.round(t * DEPTH)] ?? z)
  }
  const paths: number[] = []
  for (const s of states) paths.push(...toFlat(s))
  progress(1)
  return {
    input,
    dim,
    stateDim,
    times,
    labels: shown.map((i) => (classify ? (set.y[i] ?? 0) : 0)),
    paths,
    loss: [...result.losses],
    evaluations,
  }
}
