import { useCallback, useEffect, useMemo, useState } from 'react'
import { cartesian, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  ControlPanel,
  FigureFrame,
  NumberField,
  Player,
  ResponsiveChart,
  usePlayback,
  useTokens,
  useHeldRange,
  Select,
} from 'omai-render/react'
import { fitRange } from 'omai-render/figure'
import { tsne, tsneAlgorithm, tsneSetup, umap, umapAlgorithm, umapSetup } from 'omai-engine/manifold'
import { keyFromPath } from 'omai-engine/random'
import { iterate } from 'omai-engine/trace'
import { groupedPoints } from '../../_shared/charts'
import { glyphDigits } from './glyphDigits'

type Method = 'umap' | 'tsne'
type Frame = 'run' | 'grow' | 'step'

const METHOD_OPTIONS: { value: Method; label: string }[] = [
  { value: 'umap', label: 'UMAP (Fuzzy Simplicial Set)' },
  { value: 'tsne', label: 't-SNE (Exact KL Minimisation)' },
]

const FRAME_OPTIONS: { value: Frame; label: string }[] = [
  { value: 'run', label: 'Fixed across whole run (shows expansion)' },
  { value: 'grow', label: 'Grow only (widens as points separate)' },
  { value: 'step', label: 'Fit each step (normalised view)' },
]

const DIGIT_NAMES = Array.from({ length: 8 }, (_, c) => `Digit ${c}`)

const fmt = (v: number | null | undefined, digits = 3) =>
  v !== null && v !== undefined && Number.isFinite(v) ? String(Number(v.toPrecision(digits))) : '—'

export function UmapExplorer() {
  const [method, setMethod] = useState<Method>('umap')
  const [frame, setFrame] = useState<Frame>('run')
  const [perplexity, setPerplexity] = useState(15)
  const [neighbours, setNeighbours] = useState(12)
  const tk = useTokens()

  // 35-dimensional 5x7 noisy digit glyphs, classes 0 to 7.
  const data = useMemo(() => glyphDigits('lab/embed/digits', { perClass: 16, flip: 0.08, noise: 0.15, classes: 8 }), [])

  // Run embedding optimization trace
  const run = useMemo(() => {
    // Every 10th of 600 exact t-SNE iterations, from tiny random positions with 250 steps of early exaggeration.
    if (method === 'tsne') {
      const h = { ...tsne.hyper, perplexity, init: 'random' as const, method: 'exact' as const, maxIter: 600 }
      const setup = tsneSetup(data.x, h, keyFromPath(0, 'umap', 'tsne'))
      const algorithm = tsneAlgorithm(setup.p, setup.start, {
        learningRate: setup.learningRate,
        earlyExaggeration: h.earlyExaggeration,
        exaggerationIter: h.exaggerationIter,
      })
      const kept = Array.from(iterate(algorithm, { maxSteps: 600 })).filter(({ t }) => t % 10 === 0)
      return {
        index: kept.map(({ t }) => t),
        steps: kept.map(({ state }) => state.y),
        cost: kept.map(({ state }) => state.kl),
        label: '$\\mathrm{KL}(P \\parallel Q)$',
      }
    }
    // Every 2nd of 200 UMAP epochs, from the spectral start, with the learning rate decaying linearly from 1.
    const h = { ...umap.hyper, nNeighbors: neighbours, nEpochs: 200 }
    const setup = umapSetup(data.x, h, keyFromPath(0, 'umap', 'umap'))
    const algorithm = umapAlgorithm(setup.weights, setup.start, {
      nEpochs: h.nEpochs,
      a: setup.a,
      b: setup.b,
      negativeSampleRate: h.negativeSampleRate,
      learningRate: h.learningRate,
    })
    const kept = Array.from(
      iterate(algorithm, { maxSteps: h.nEpochs, key: keyFromPath(0, 'umap', 'umap', 'layout') }),
    ).filter(({ t }) => t % 2 === 0)
    return {
      index: kept.map(({ t }) => t),
      steps: kept.map(({ state }) => state.y),
      // The rate the epoch that reached step t used: α₀ (1 − (t − 1) / epochs), and α₀ at the start.
      cost: kept.map(({ t }) => h.learningRate * (t === 0 ? 1 : 1 - (t - 1) / h.nEpochs)),
      label: 'learning rate $\\alpha$',
    }
  }, [method, perplexity, neighbours, data])

  const walk = usePlayback(run.steps.length, { fps: 60 })
  const { pause, seek } = walk
  // A new method starts the walk-through again at its first step.
  useEffect(() => {
    pause()
    seek(0)
  }, [method, pause, seek])
  const k = Math.min(walk.frame, run.steps.length - 1)
  const e = run.steps[k]
  const layout = useMemo(() => ({ x: e.map((r) => r[0]), y: e.map((r) => r[1]) }), [e])

  // Coordinate bounding range
  const runRange = useMemo((): [number, number] => {
    let lo = Infinity
    let hi = -Infinity
    for (const rows of run.steps) {
      for (const r of rows) {
        lo = Math.min(lo, r[0], r[1])
        hi = Math.max(hi, r[0], r[1])
      }
    }
    const pad = 0.05 * (hi - lo || 1)
    return [lo - pad, hi + pad]
  }, [run])

  const key = `${method}:${perplexity}:${neighbours}`
  const stepRange = fitRange([...layout.x, ...layout.y])
  const grown = useHeldRange(stepRange, key)
  const limits = frame === 'run' ? runRange : frame === 'grow' ? grown : stepRange

  const build = useCallback(
    (fig: Figure) =>
      cartesian([points(groupedPoints(tk, layout.x, layout.y, data.y, DIGIT_NAMES, { size: 8 }))], {
        figure: fig,
        aspect: 'equal',
        x: { label: '$z_1$ (embedding dimension 1)', limits },
        y: { label: '$z_2$ (embedding dimension 2)', limits },
      }),
    [layout, data, limits, tk],
  )

  const stepName = method === 'tsne' ? 'Iteration' : 'Epoch'
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="UMAP against t-SNE, iteration by iteration"
      purpose="UMAP constructs a fuzzy simplicial set representation of the high-dimensional data and minimises cross-entropy to place points in 2D, while t-SNE minimises Kullback-Leibler divergence between Student-t and Gaussian affinities."
      playback={walk}
      controls={
        <div className="flex w-full flex-col gap-3">
          <ControlPanel title="1 · Manifold Embedding Method" columns={3}>
            <Select label="Algorithm" value={method} onChange={setMethod} options={METHOD_OPTIONS} />
            {method === 'umap' ? (
              <NumberField
                label="nearest neighbours $k$ (n_neighbors)"
                value={neighbours}
                onChange={setNeighbours}
                min={3}
                max={40}
                step={1}
                integer
                ladder={[5, 12, 20, 30]}
              />
            ) : (
              <NumberField
                label="Perplexity"
                value={perplexity}
                onChange={setPerplexity}
                min={3}
                max={50}
                step={1}
                integer
                ladder={[5, 15, 30, 50]}
              />
            )}
            <Select label="Axes Scaling Frame" value={frame} onChange={setFrame} options={FRAME_OPTIONS} />
          </ControlPanel>
          <ControlPanel title="2 · Optimization Playback">
            <Player controller={walk} stamp={(i) => `${stepName} ${run.index[Math.min(i, run.index.length - 1)]}`} />
          </ControlPanel>
        </div>
      }
      readouts={[
        { label: stepName, value: String(run.index[k]) },
        { label: run.label, value: fmt(run.cost[k]) },
        { label: 'Embedded Data Points', value: String(e.length) },
        { label: 'Input Dimensionality', value: '35D (5×7 pixel glyphs)' },
      ]}
      caption="128 noisy $5 \times 7$ pixel digit glyphs (16 each of the digits 0 to 7, so 35 dimensions) embedded in two dimensions, coloured by digit. UMAP starts from a spectral layout of its neighbour graph and decays its learning rate linearly over 200 epochs; exact t-SNE starts from tiny random positions, and early exaggeration tightens each cluster before the layout expands. Play or scrub to step through the optimisation; it opens at the first step."
    >
      <div className="mx-auto w-full max-w-lg">
        <ResponsiveChart square build={build} />
      </div>
    </FigureFrame>
  )
}
