/**
 * The plain-data types of a stochastic vector field mixture run (Twomey, Kozłowski & Santos-Rodríguez, 2020): its
 * options, its losses and the snapshots and checkpoints it streams. They describe what the SVFM pages draw; the run
 * itself (TR-7 in OMAI_ENGINE_GAPS.md: composed from omai-engine `fit` and `ODEBlock`) is the training figure's
 * module.
 */

/** How π(t) evolves over the grid. */
export type ComponentSelection = 'pick-and-stick' | 'forward-filtering'
/** Field activations; the paper uses rectified units (§4.1.3). */
export type FieldActivation = 'relu' | 'tanh' | 'softplus'
/** The kinds of problem a run trains on. */
export type SvfmTask = 'classification' | 'endpoint' | 'forecast'

/** The losses of a run (§2.3): the predictive loss, TLoss, VLoss and FLoss, and the weights of the path losses. */
export type SvfmLossSettings = {
  /** The predictive ℓ: 'auto' is the squared error for one deterministic VF and MDLoss otherwise. */
  predictive?: 'auto' | 'squared-error' | 'mixture-density'
  /** Add TLoss (eq. 8). */
  transport?: boolean
  /** Add VLoss (eq. 9); with TLoss, TVLoss. */
  variance?: boolean
  /** FLoss (eq. 11) over the whole grid (forecasting tasks). */
  forecast?: boolean
  /** λ, the weight of TLoss and VLoss. */
  lambda?: number
  transportWeight?: number
  varianceWeight?: number
}

/** The architecture beyond the lattice of fig. 6: the π networks, the field networks' options and the solver. */
export type SvfmArchitecture = {
  method?: 'rk4' | 'euler' | 'dormand-prince'
  maxVariance?: number
  varianceBias?: number
  learnVariance?: boolean
  sharedTrunk?: boolean
  timeDependent?: boolean
  prior?: 'state' | 'constant'
  piHidden?: number
  piLayers?: number
  piActivation?: FieldActivation
  temperature?: number
  emissions?: 'learned' | 'uniform'
  transitions?: 'learned' | 'fixed'
  stickiness?: number
}

/** Options of a run; plain data. */
export type SvfmRunOptions = {
  task?: SvfmTask
  /** Components K (fig. 6's lattice). */
  components?: number
  /** SVF units rather than VF units. */
  stochastic?: boolean
  selection?: ComponentSelection
  /** Zero-padded extra state dimensions. */
  augment?: number
  /** The largest SVF variance τ_max. */
  maxVariance?: number
  architecture?: SvfmArchitecture
  hidden?: number
  layers?: number
  activation?: FieldActivation
  /** Grid intervals T on [0, 1]. */
  grid?: number
  /** The fixed-step solver's step within the grid. */
  stepSize?: number
  losses?: SvfmLossSettings
  steps?: number
  batchSize?: number
  learningRate?: number
  clipNorm?: number
  seed?: number
  standardise?: boolean
  /** Points whose realised paths are drawn. */
  shown?: number
  framesPerInterval?: number
  fieldGrid?: number
  decisionGrid?: number
  /** Dormand–Prince's relative tolerance at checkpoints. */
  rtol?: number
  checkpoints?: number
}

/** A checkpoint of a run. */
export type SvfmCheckpoint = {
  step: number
  predictive: number
  transport: number
  variance: number
  accuracy: number
  /** Realised paths of the P shown points, [frames × P × S]. */
  paths: Float64Array
  /** π along them at the grid times, [(T + 1) × P × K]. */
  weights: Float64Array
  /** The component each shown point followed per interval, [T × P]. */
  components: Int32Array
  /** The predictive mixture of the shown points at each grid time, [(T + 1) × P × K × (2D + 1)]. */
  mixture: Float64Array
  /** Each component's mean VF at each grid time, fields[k][i]: [g² × D] (2-d) or [g] (1-d). */
  fields: Float64Array[][]
  /** π(t₀) over the input raster; empty when K = 1. */
  prior: Float64Array
  /** P(class 1) over the input raster (2-d classification), else empty. */
  decision: Float64Array
  /** NFE of each shown point's realised path solved alone, and as one batch. */
  nfe: Int32Array
  batchNfe: number
}

/** A snapshot of a run. */
export type SvfmRun = {
  task: SvfmTask
  steps: number
  done: number
  finished: boolean
  error: string | null
  dim: number
  stateDim: number
  components: number
  stochastic: boolean
  selection: ComponentSelection
  classes: number
  parameters: number
  data: Float64Array
  shift: Float64Array
  scale: number
  groups: Int32Array
  shown: Int32Array
  targets: Float64Array
  gridTimes: Float64Array
  frameTimes: Float64Array
  box: number
  fieldAxis: Float64Array
  rasterAxis: Float64Array
  /** Per iteration: the minibatch objective, and wall milliseconds. */
  loss: Float64Array
  wallMs: Float64Array
  checkpoints: SvfmCheckpoint[]
}
