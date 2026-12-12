/**
 * Models written in omai-engine's model language (`defineModel` from omai-engine/probprog/model) for the pgm specimens,
 * with the data they are shown with. A specimen binds an entry (`entry.model.bind(entry.data)`), draws the bound model
 * in plate notation with `toStructure(bound)` and the expansion of its plates as a factor graph with
 * `graphStructure(toFactorGraph(bound).graph)` (omai-engine/message-passing); the ids of the expansion are the sites'
 * names with flat indices (`z[1]`, `y[2]`), which is what `focus` names.
 */
import { defineModel, ops, type DataInput, type ModelDefinition } from 'omai-engine/probprog/model'
import { bernoulli, categorical, dirichlet, normal } from 'omai-engine/probprog/model/dists'

/** The sprinkler network: each conditional probability table written as a choice on the parents' values. */
export const sprinkler: ModelDefinition = defineModel('Sprinkler network', (m) => {
  const cloudy = m.latent('cloudy', bernoulli({ probs: 0.5 }))
  const s = m.latent('sprinkler', bernoulli({ probs: ops.where(cloudy, 0.1, 0.5) }))
  const r = m.latent('rain', bernoulli({ probs: ops.where(cloudy, 0.8, 0.2) }))
  const pw = ops.where(s, ops.where(r, 0.99, 0.9), ops.where(r, 0.9, 0.01))
  m.observe('wet', bernoulli({ probs: pw }), m.data('wet', { support: 'binary' }))
})

/** A two-component Gaussian mixture with unknown means: a plate of components and a plate of points. */
export const mixture: ModelDefinition = defineModel('Mixture of two Gaussians', (m) => {
  const K = m.range('components', { size: 2 })
  const N = m.range('points')
  const pi = m.data('pi', { eventRank: 1, support: 'probability' })
  const mu = m.latent('mu', normal(0, 10), { dims: [K] })
  const z = m.latent('z', categorical({ probs: pi }), { dims: [N] })
  m.observe('x', normal(mu.at(z), 1), m.data('x', { dims: [N] }))
})

/**
 * The dishonest casino as a hidden Markov model: a recurrence (`scan`) over the rolls, whose state y is the die in use
 * (1 the loaded one, kept with probability 0.9; the fair one is kept with 0.95) and whose emission is whether the roll
 * is a six (probability 1/6 with the fair die, 1/2 with the loaded one).
 */
export const casino: ModelDefinition = defineModel('Dishonest casino', (m) => {
  const T = m.range('rolls')
  const six = m.data('six', { dims: [T], support: 'binary' })
  m.scan('y', {
    over: T,
    init: bernoulli({ probs: 0.5 }),
    step: ({ prev }) => bernoulli({ probs: ops.where(prev, 0.9, 0.05) }),
    emit: ({ state, observe }) => observe('six', bernoulli({ probs: ops.where(state, 0.5, 1 / 6) }), six),
  })
})

/**
 * Latent Dirichlet allocation: a topic mixture θ per document, a word distribution φ per topic, a topic z and a word w
 * per position of each document; the Dirichlet concentrations α and β are data.
 */
export const lda: ModelDefinition = defineModel('Latent Dirichlet allocation', (m) => {
  const K = m.range('topics', { size: 2 })
  const D = m.range('documents')
  const N = m.range('words')
  const alpha = m.data('alpha', { eventRank: 1, support: 'positive' })
  const beta = m.data('beta', { eventRank: 1, support: 'positive' })
  const theta = m.latent('theta', dirichlet(alpha), { dims: [D] })
  const phi = m.latent('phi', dirichlet(beta), { dims: [K] })
  const z = m.latent('z', categorical({ probs: theta }), { dims: [D, N] })
  m.observe('w', categorical({ probs: phi.at(z) }), m.data('w', { dims: [D, N], support: 'index' }))
})

export type ModelEntry = {
  label: string
  model: ModelDefinition
  /** Data small enough to draw the expanded factor graph. */
  data: DataInput
  /** Hand placements for the plate diagram, by structure node id (grid units, y down). */
  positions?: Record<string, [number, number]>
  /** The variable of the expansion whose blanket is shown first. */
  focus: string
}

export const MODELS: Record<string, ModelEntry> = {
  lda: {
    label: 'Latent Dirichlet allocation',
    model: lda,
    // Two documents of three words over a vocabulary of four.
    data: {
      alpha: [0.5, 0.5],
      beta: [0.1, 0.1, 0.1, 0.1],
      w: [
        [0, 1, 1],
        [2, 3, 3],
      ],
    },
    positions: {
      'data:alpha': [0, 2.4],
      theta: [1.7, 2.4],
      z: [3.5, 2.4],
      w: [5.3, 2.4],
      phi: [5.3, -0.4],
      'data:beta': [7.1, -0.4],
    },
    // Document 0, word 1.
    focus: 'z[1]',
  },
  sprinkler: {
    label: 'Sprinkler network',
    model: sprinkler,
    data: { wet: 1 },
    focus: 'sprinkler',
  },
  mixture: {
    label: 'Gaussian mixture',
    model: mixture,
    data: { pi: [0.5, 0.5], x: [-1.2, 0.4, 2.5] },
    focus: 'z[1]',
  },
  casino: {
    label: 'Casino HMM',
    model: casino,
    // Six, six, not a six, six.
    data: { six: [1, 1, 0, 1] },
    focus: 'y[1]',
  },
}
