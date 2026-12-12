/**
 * The neural ODE showcase's settings: tasks, datasets, models, solvers and presets, as plain data for the worker run
 * (`ode-run.ts`).
 */

export type TaskKind = 'classification' | 'regression' | 'density' | 'latent'

export const TASKS: readonly { value: TaskKind; label: string }[] = [
  { value: 'classification', label: 'classify 2-d points' },
  { value: 'regression', label: 'regress g(x) = −x (1-d)' },
  { value: 'density', label: 'density (CNF / FFJORD)' },
  { value: 'latent', label: 'irregular trajectories (latent ODE)' },
]

export type ClassData = 'disc' | 'circles' | 'moons' | 'spirals'

/** Classification data: Dupont's disc inside a ring (400 points), and omai generators (300 points each). */
export const CLASS_DATA: readonly { value: ClassData; label: string }[] = [
  { value: 'disc', label: 'disc inside a ring (Dupont)' },
  { value: 'circles', label: 'nested circles' },
  { value: 'moons', label: 'two moons' },
  { value: 'spirals', label: 'two spirals' },
]

export type DensityData = 'moons' | 'rings' | 'checkerboard'

/** Density data; the checkerboard keeps one colour of tiles. */
export const DENSITY_DATA: readonly { value: DensityData; label: string }[] = [
  { value: 'moons', label: 'two moons' },
  { value: 'rings', label: 'three rings' },
  { value: 'checkerboard', label: 'checkerboard' },
]

export const LATENT_DATA: readonly { value: 'sine' | 'spiral'; label: string }[] = [
  { value: 'sine', label: 'sines (1-d)' },
  { value: 'spiral', label: 'spirals (2-d)' },
]

export type ModelKind = 'node' | 'anode' | 'sonode' | 'resnet'

export const MODELS: readonly { value: ModelKind; label: string }[] = [
  { value: 'node', label: 'neural ODE' },
  { value: 'anode', label: 'augmented NODE' },
  { value: 'sonode', label: 'second-order NODE' },
  { value: 'resnet', label: 'ResNet (Euler, untied)' },
]

export const GRADIENTS: readonly { value: 'backprop' | 'adjoint'; label: string }[] = [
  { value: 'backprop', label: 'backprop through the solver' },
  { value: 'adjoint', label: 'adjoint (solve backwards)' },
]

export type SolverKind = 'euler' | 'rk4' | 'dormand-prince'

export const SOLVERS: readonly { value: SolverKind; label: string }[] = [
  { value: 'euler', label: 'Euler' },
  { value: 'rk4', label: 'RK4' },
  { value: 'dormand-prince', label: 'Dormand–Prince (adaptive)' },
]

/** Everything a run depends on, as plain data. */
export type Settings = {
  task: TaskKind
  classData: ClassData
  densityData: DensityData
  latentData: 'sine' | 'spiral'
  model: ModelKind
  augment: number
  timeDependent: boolean
  gradient: 'backprop' | 'adjoint'
  method: SolverKind
  stepSize: number
  rtol: number
  checkpoints: number
  depth: number
  estimator: 'exact' | 'hutchinson'
  probe: 'rademacher' | 'gaussian'
  steps: number
  learningRate: number
  kinetic: number
  jacobian: number
  hidden: number
  seed: number
}

/** The settings a figure opens with. */
export const DEFAULTS: Settings = {
  task: 'classification',
  classData: 'disc',
  densityData: 'moons',
  latentData: 'sine',
  model: 'node',
  augment: 1,
  timeDependent: false,
  gradient: 'backprop',
  method: 'rk4',
  stepSize: 0.1,
  rtol: 1e-3,
  checkpoints: 1,
  depth: 10,
  estimator: 'exact',
  probe: 'rademacher',
  steps: 300,
  learningRate: 0.01,
  kinetic: 0,
  jacobian: 0,
  hidden: 32,
  seed: 0,
}

/**
 * Presets: each sets the configuration from the defaults (Train runs it). A disc inside a ring defeats a plain 2-d
 * NODE (its flow is a homeomorphism of the plane, so the disc cannot leave the ring; it can only squeeze the ring
 * between points) and an extra dimension fixes it; the reflection g(x) = −x is impossible in 1-d; an adaptive solver's
 * work grows as the field stiffens and RNODE's regularisers hold it down; a ResNet of N blocks is N Euler steps with
 * untied weights.
 */
export const PRESETS: Record<string, { label: string; values: Partial<Settings> }> = {
  nodeDisc: {
    label: 'NODE: disc inside a ring',
    values: { task: 'classification', classData: 'disc', model: 'node', steps: 300 },
  },
  anodeDisc: {
    label: 'ANODE: disc inside a ring',
    values: { task: 'classification', classData: 'disc', model: 'anode', steps: 300 },
  },
  reflection: { label: 'g(x) = −x: NODE cannot', values: { task: 'regression', model: 'node', steps: 200 } },
  nfe: {
    label: 'NFE growth (Dormand–Prince)',
    values: {
      task: 'classification',
      classData: 'spirals',
      model: 'node',
      method: 'dormand-prince',
      rtol: 1e-4,
      steps: 250,
    },
  },
  rnode: {
    label: 'same, RNODE-regularised',
    values: {
      task: 'classification',
      classData: 'spirals',
      model: 'node',
      method: 'dormand-prince',
      rtol: 1e-4,
      steps: 250,
      kinetic: 0.01,
      jacobian: 0.01,
    },
  },
  resnet: {
    label: 'ResNet = Euler',
    values: { task: 'classification', classData: 'moons', model: 'resnet', depth: 10 },
  },
  cnf: {
    label: 'FFJORD checkerboard',
    values: { task: 'density', densityData: 'checkerboard', estimator: 'hutchinson', steps: 300 },
  },
  latent: { label: 'latent ODE spirals', values: { task: 'latent', latentData: 'spiral', steps: 300 } },
}
