import { useCallback, useMemo } from 'react'
import palette from '@design/palette.json'
import { cartesian, lines, points, polygons } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  ControlPanel,
  FigureFrame,
  NumberField,
  Player,
  ResponsiveChart,
  Select,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import type { TrainInput } from '../_shared/autoencoder-run.stage'
import { pointCloud, type CloudSpec } from '../_shared/data'
import { useAutoencoderRun, useCheckpointPlayer } from '../_shared/figure'

const N = 400
const CHECKPOINTS = 30
const PANEL = 280

type DataKind = 'pinwheel' | 'moons'
const DATA_OPTIONS: { value: DataKind; label: string }[] = [
  { value: 'pinwheel', label: 'pinwheel (4 arms)' },
  { value: 'moons', label: 'two moons' },
]
const CLOUDS: Record<DataKind, CloudSpec> = {
  pinwheel: { kind: 'pinwheel', n: N, arms: 4, noise: 0.05, path: 'rq-vae/pinwheel' },
  moons: { kind: 'moons', n: N, noise: 0.08, path: 'rq-vae/moons' },
}
const SIZES: { value: number; label: string }[] = [2, 3, 4, 8].map((k) => ({ value: k, label: String(k) }))

/** Group 2-d rows by their stage-1 codeword, one series per codeword, so each cluster keeps one colour throughout. */
function byFirstCode(xy: ArrayLike<number>, first: ArrayLike<number>, k: number, rows: number) {
  return Array.from({ length: k }, (_, c) => {
    const x: number[] = []
    const y: number[] = []
    for (let i = 0; i < rows; i++)
      if (first[i] === c) {
        x.push(xy[2 * i] ?? 0)
        y.push(xy[2 * i + 1] ?? 0)
      }
    return { x, y }
  })
}

/** A colour of the sequential ramp at a fraction from its light end (0) to its dark end (1). */
const sequentialAt = (f: number) => {
  const ramp = palette.sequential
  return ramp[Math.round(Math.min(1, Math.max(0, f)) * (ramp.length - 1))] ?? ramp[ramp.length - 1] ?? '#000'
}

export function RqVaeTraining() {
  const tokens = useTokens()
  const { values, set } = useParams({
    data: 'pinwheel' as DataKind,
    codes: 4,
    depth: 3,
    shownStages: 3,
    beta: 0.25,
    steps: 600,
    seed: 1,
  })
  const { data, codes, depth, shownStages, beta, steps, seed } = values

  // The data, made from its key path both here (to draw it) and in the worker (to train on), so no tensor crosses over.
  const drawn = useMemo(() => {
    const x = pointCloud(CLOUDS[data]).x
    return { x: x.map((p) => p[0] ?? 0), y: x.map((p) => p[1] ?? 0) }
  }, [data])

  const input = useMemo(
    (): TrainInput => ({
      cloud: CLOUDS[data],
      options: {
        kind: 'rqvae',
        latent: 2,
        hidden: [32, 32],
        codes,
        depth,
        beta,
        observationSd: 1,
        steps,
        stepSize: 3e-3,
        batchSize: 64,
        checkpoints: CHECKPOINTS,
        shown: N,
        samples: 0,
        seed,
      },
    }),
    [data, codes, depth, beta, steps, seed],
  )
  const { trained, stale, status } = useAutoencoderRun(input)
  const current = trained?.run
  // Draw with the K and D the shown run was trained with, so a frame drawn while a new run trains stays consistent.
  const K = trained?.input.options.codes ?? codes
  const D = trained?.input.options.depth ?? depth
  const { playback, checkpoint: cp } = useCheckpointPlayer(current)
  const stage = Math.min(shownStages, D) - 1

  const view = useMemo(() => {
    if (!cp?.codebook || !cp.stageCodes || !cp.codeTree || !cp.partialReconstructions) return null
    const L = 2
    const codesFlat = cp.stageCodes
    const book = cp.codebook
    const first = Array.from({ length: N }, (_, i) => codesFlat[i * D] ?? 0)
    // The quantised latent after `stage + 1` stages: the sum of the chosen codewords of the first stages. Stage d's
    // codebook is rows dK to (d + 1)K − 1 of the stacked codebooks.
    const partial = new Float64Array(N * L)
    for (let i = 0; i < N; i++)
      for (let d = 0; d <= stage; d++) {
        const row = d * K + (codesFlat[i * D + d] ?? 0)
        for (let j = 0; j < L; j++) partial[i * L + j] = (partial[i * L + j] ?? 0) + (book[row * L + j] ?? 0)
      }
    const tree = cp.codeTree.filter((n) => n.depth >= 1)
    return {
      first,
      encoder: { x: cp.codes.filter((_, i) => i % 2 === 0), y: cp.codes.filter((_, i) => i % 2 === 1) },
      latent: byFirstCode(partial, first, K, N),
      recon: byFirstCode(cp.partialReconstructions[stage] ?? [], first, K, N),
      tree,
      prefixes: tree.filter((n) => n.depth === stage + 1).length,
    }
  }, [cp, stage, K, D])

  const history = current?.history
  const slots = useMemo(
    () => [tokens.tab0, tokens.tab1, tokens.tab2, tokens.tab3, tokens.tab4, tokens.tab5, tokens.tab6, tokens.tab7],
    [tokens],
  )
  const slot = useCallback((k: number) => slots[k % slots.length] ?? tokens.fg, [slots, tokens])
  const latest = history && history.stageError.length > 0 ? history.stageError.at(-1) : undefined
  const fade = stale ? 0.4 : 1

  const buildLatent = useCallback(
    (fig: Figure) =>
      cartesian(
        view
          ? [
              points([{ name: 'encoder outputs z_e', ...view.encoder, colour: tokens.muted, size: 3, opacity: 0.7 }]),
              points(
                view.latent.map((g, k) => ({
                  name: `stage-1 codeword ${k + 1}`,
                  ...g,
                  colour: slot(k),
                  size: 7,
                  opacity: fade,
                })),
              ),
            ]
          : [],
        { figure: fig, title: 'latent space', aspect: 'equal', x: { label: 'latent z₁' }, y: { label: 'latent z₂' } },
      ),
    [view, slot, fade, tokens],
  )
  const buildData = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          points([{ name: 'data', ...drawn, colour: tokens.muted, size: 3, opacity: 0.7 }]),
          ...(view
            ? [
                points(
                  view.recon.map((g, k) => ({
                    name: `stage-1 codeword ${k + 1}`,
                    ...g,
                    colour: slot(k),
                    size: 7,
                    opacity: fade,
                  })),
                ),
              ]
            : []),
        ],
        {
          figure: fig,
          title: 'data space',
          aspect: 'equal',
          x: { label: 'x₁', limits: [-3, 3] },
          y: { label: 'x₂', limits: [-3, 3] },
        },
      ),
    [drawn, view, slot, fade, tokens],
  )
  const buildError = useCallback(
    (fig: Figure) =>
      cartesian(
        history
          ? [
              lines(
                Array.from({ length: D }, (_, d) => ({
                  name: `after stage ${d + 1}`,
                  x: history.step,
                  y: history.stageError.map((e) => e[d] ?? NaN),
                  colour: sequentialAt(D === 1 ? 1 : 0.35 + (0.65 * d) / (D - 1)),
                })),
              ),
            ]
          : [],
        {
          figure: fig,
          title: 'error after each stage',
          x: { label: 'Adam step', limits: [0, trained?.input.options.steps ?? steps] },
          y: { label: 'mean ‖z_e − ẑ⁽ᵈ⁾‖²', scale: 'log' },
        },
      ),
    [history, D, trained, steps],
  )
  // The code tree as an icicle: one row per stage, each occupied prefix a bar spanning its rows, coloured by its
  // stage-1 codeword. Rows are ordered by code, so a node's rows are [offset, offset + count).
  const buildTree = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          polygons(
            (view?.tree ?? []).map((n) => {
              const y0 = n.depth - 1 - 0.42
              const y1 = n.depth - 1 + 0.42
              const x0 = n.offset + 0.15
              const x1 = n.offset + n.count - 0.15
              return {
                points: [
                  [x0, y0],
                  [x1, y0],
                  [x1, y1],
                  [x0, y1],
                ] as [number, number][],
                colour: slot(n.prefix[0] ?? 0),
                opacity: n.depth === stage + 1 ? 0.9 : 0.4,
                edges: false,
              }
            }),
          ),
        ],
        {
          figure: fig,
          title: 'code tree',
          x: { label: 'training points, ordered by code', limits: [0, N] },
          y: {
            label: 'stage',
            limits: [-0.5, D - 0.5],
            inverse: true,
            ticks: { interval: 1 },
            format: (v) => (Number.isInteger(v) ? `stage ${v + 1}` : ''),
          },
        },
      ),
    [view, stage, D, slot],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Training an RQ-VAE"
      playback={playback}
      caption={`An RQ-VAE with a two-dimensional latent, trained by Adam on ${N} points: encoder and decoder are multilayer perceptrons with two hidden layers of 32 units, each of the D stages has its own codebook of K codewords, started from residual k-means of the encoder outputs, and the training runs in the browser and fills in as it goes. Top left: the encoder outputs z_e (grey) and the quantised latents after the stage chosen, coloured by stage-1 codeword. Top right: the data (grey) and its reconstructions decoded from the first d stages. Bottom left: the mean squared distance between z_e and its quantisation after each stage over training, one line per stage, darker for later stages; each stage removes a share of what the stages before it left. Bottom right: the code tree, stage 1 at the top. Each bar is one occupied code prefix and spans the training points that share it, so wide bars are popular prefixes and the bottom row holds the distinct whole codes. Step the stages used d from 1 to D to watch clusters split inside clusters. Coding is greedy: the error averaged over the data falls at every stage, but one point's error can rise.${status ? ` (${status})` : ''}`}
      controls={
        <div className="flex w-full flex-col gap-3">
          <ControlPanel columns={4} collapsible={false}>
            <Select label="data" value={data} options={DATA_OPTIONS} onChange={(v) => set({ data: v })} />
            <Select label="codewords per stage K" value={codes} options={SIZES} onChange={(v) => set({ codes: v })} />
            <NumberField label="stages D" value={depth} onChange={(v) => set({ depth: v })} min={1} max={4} integer />
            <NumberField
              label="stages used d (at most D)"
              value={shownStages}
              onChange={(v) => set({ shownStages: v })}
              min={1}
              max={4}
              integer
            />
            <NumberField
              label="commitment weight β"
              value={beta}
              onChange={(v) => set({ beta: v })}
              min={0}
              max={2}
              ladder={[0.1, 0.25, 1]}
              slider={false}
            />
            <NumberField
              label="Adam steps"
              value={steps}
              onChange={(v) => set({ steps: v })}
              min={100}
              max={4000}
              integer
              ladder={[300, 600, 1500]}
              slider={false}
            />
            <NumberField
              label="seed"
              value={seed}
              onChange={(v) => set({ seed: v })}
              min={1}
              max={999}
              integer
              slider={false}
            />
          </ControlPanel>
          <Player
            controller={playback}
            stamp={(s) => (current ? `step ${current.checkpoints[s]?.step ?? 0}` : status || 'training…')}
          />
        </div>
      }
      readouts={[
        { label: 'step', value: cp ? String(cp.step) : '…' },
        { label: 'distinct prefixes', value: view ? `${view.prefixes} of ≤ ${K ** (stage + 1)}` : '…' },
        { label: 'distinct whole codes', value: cp ? String(cp.uniqueCodes) : '…' },
        { label: 'codewords used by stage', value: cp?.usedByStage ? cp.usedByStage.join(', ') : '…' },
        { label: 'final error by stage', value: latest ? latest.map((e) => formatNumber(e)).join(', ') : '…' },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" aspect={360 / PANEL} narrowAspect={350 / PANEL} build={buildLatent} />
        <ResponsiveChart className="min-w-0" aspect={360 / PANEL} narrowAspect={350 / PANEL} build={buildData} />
        <ResponsiveChart className="min-w-0" aspect={360 / PANEL} narrowAspect={350 / PANEL} build={buildError} />
        <ResponsiveChart className="min-w-0" aspect={360 / PANEL} narrowAspect={350 / PANEL} build={buildTree} />
      </div>
    </FigureFrame>
  )
}
