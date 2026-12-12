import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, Player, ResponsiveChart, Select, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { nearestCentres } from 'omai-engine/cluster'
import { vectorQuantise } from 'omai-engine/losses'
import { item, toFlat } from 'omai-engine/tensor'
import type { TrainInput } from '../_shared/autoencoder-run.stage'
import { codeCellLayers } from '../_shared/codeCells'
import { pointCloud, type CloudSpec } from '../_shared/data'
import { useAutoencoderRun, useCheckpointPlayer } from '../_shared/figure'

const N = 400
const CHECKPOINTS = 40
const PANEL = 280
const CELLS = 61

const rows = (flat: ArrayLike<number>) =>
  Array.from({ length: flat.length / 2 }, (_, i) => [flat[2 * i], flat[2 * i + 1]])
const columns = (flat: ArrayLike<number>, n = flat.length / 2) => ({
  x: Array.from({ length: n }, (_, i) => flat[2 * i]),
  y: Array.from({ length: n }, (_, i) => flat[2 * i + 1]),
})

type DataKind = 'pinwheel' | 'moons'
const DATA_OPTIONS: { value: DataKind; label: string }[] = [
  { value: 'pinwheel', label: 'pinwheel (4 arms)' },
  { value: 'moons', label: 'two moons' },
]
const CLOUDS: Record<DataKind, CloudSpec> = {
  pinwheel: { kind: 'pinwheel', n: N, arms: 4, noise: 0.05, path: 'vq-vae/pinwheel' },
  moons: { kind: 'moons', n: N, noise: 0.08, path: 'vq-vae/moons' },
}
type Update = 'loss' | 'ema'
const UPDATES: { value: Update; label: string }[] = [
  { value: 'loss', label: 'codebook loss' },
  { value: 'ema', label: 'moving average (EMA)' },
]
const SIZES: { value: number; label: string }[] = [4, 8, 16].map((k) => ({ value: k, label: String(k) }))

export function VqVaeTraining() {
  const tokens = useTokens()
  const { values, set } = useParams({
    data: 'pinwheel' as DataKind,
    codes: 8,
    update: 'loss' as Update,
    beta: 0.25,
    steps: 1500,
    seed: 1,
  })
  const { data, codes, update, beta, steps, seed } = values

  // The data, made from its key path both here (to draw it) and in the worker (to train on), so no tensor crosses over.
  const dataset = useMemo(() => pointCloud(CLOUDS[data]), [data])
  const input = useMemo(
    (): TrainInput => ({
      cloud: CLOUDS[data],
      options: {
        kind: 'vqvae',
        latent: 2,
        hidden: [32, 32],
        codes,
        codebookUpdate: update,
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
    [data, codes, update, beta, steps, seed],
  )
  const { trained, stale, status } = useAutoencoderRun(input)
  const current = trained?.run
  const shownCodes = trained?.input.options.codes ?? codes
  const { playback, checkpoint: cp } = useCheckpointPlayer(current)

  const view = useMemo(() => {
    if (!cp || !cp.codebook) return null
    const z = rows(cp.codes)
    const book = rows(cp.codebook)
    // Assignments, code usage and its perplexity from the engine's quantiser.
    const vq = vectorQuantise(z, book)
    // The latent panel fits the encoder outputs and the codes, square, with the code cells drawn over it.
    let lo = Infinity
    let hi = -Infinity
    for (const v of [...cp.codes, ...cp.codebook]) {
      lo = Math.min(lo, v)
      hi = Math.max(hi, v)
    }
    const pad = 0.08 * (hi - lo || 1)
    const range = [lo - pad, hi + pad] as const
    const grid = Array.from({ length: CELLS }, (_, i) => range[0] + ((range[1] - range[0]) * i) / (CELLS - 1))
    const cellLabels = nearestCentres(
      grid.flatMap((y) => grid.map((x) => [x, y])),
      book,
    ).labels
    const cells = grid.map((_, r) => cellLabels.slice(r * CELLS, (r + 1) * CELLS))
    return {
      latent: columns(cp.codes),
      codebook: columns(cp.codebook),
      recon: columns(cp.reconstructions),
      // commitmentLoss is the mean over coordinates; the latent has two, so twice it is the mean of ‖z_e − z_q‖².
      error: 2 * item(vq.commitmentLoss),
      used: Array.from(toFlat(vq.usage)).filter((u) => u > 0).length,
      perplexity: item(vq.perplexity),
      range,
      grid,
      cells,
    }
  }, [cp])

  const drawn = useMemo(() => columns(dataset.x.flat()), [dataset])
  const history = current?.history
  const marker = useMemo(() => {
    if (!history || !cp) return null
    const i = history.step.findIndex((s) => s >= cp.step)
    return i < 0 ? null : { step: history.step[i], rec: history.reconstruction[i], reg: history.regulariser[i] }
  }, [history, cp])

  const palette = useMemo(
    () => [tokens.tab0, tokens.tab1, tokens.tab2, tokens.tab3, tokens.tab4, tokens.tab5, tokens.tab6, tokens.tab7],
    [tokens],
  )
  const cells = useMemo(
    () =>
      view
        ? codeCellLayers(view.cells.flat(), view.grid, shownCodes, palette, {
            opacity: stale ? 0.06 : 0.14,
            edge: tokens.fg,
          })
        : [],
    [view, shownCodes, palette, stale, tokens],
  )

  const buildLatent = useCallback(
    (fig: Figure) =>
      cartesian(
        view
          ? [
              ...cells,
              points([{ name: 'encoder outputs z_e', ...view.latent, colour: tokens.muted, size: 3, opacity: 0.7 }]),
              points([{ name: 'codes', ...view.codebook, colour: tokens.fg, size: 9 }]),
            ]
          : [],
        {
          figure: fig,
          title: 'latent space',
          aspect: 'equal',
          x: { label: 'latent z₁', ...(view ? { limits: [view.range[0], view.range[1]] as [number, number] } : {}) },
          y: { label: 'latent z₂', ...(view ? { limits: [view.range[0], view.range[1]] as [number, number] } : {}) },
        },
      ),
    [view, cells, tokens],
  )
  const buildData = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          points([{ name: 'data', ...drawn, colour: tokens.muted, size: 3, opacity: 0.7 }]),
          ...(view ? [points([{ name: 'reconstructions', ...view.recon, colour: tokens.fg, size: 8 }])] : []),
        ],
        {
          figure: fig,
          title: 'data space',
          aspect: 'equal',
          x: { label: 'x₁', limits: [-3, 3] },
          y: { label: 'x₂', limits: [-3, 3] },
        },
      ),
    [drawn, view, tokens],
  )
  const buildLoss = useCallback(
    (fig: Figure) =>
      cartesian(
        history
          ? [
              lines([
                { name: 'reconstruction', x: history.step, y: history.reconstruction, colour: tokens.tab0 },
                { name: 'codebook and commitment terms', x: history.step, y: history.regulariser, colour: tokens.tab1 },
              ]),
              ...(marker
                ? [
                    points([
                      {
                        name: 'checkpoint',
                        x: [marker.step, marker.step],
                        y: [marker.rec, marker.reg],
                        colour: tokens.fg,
                        size: 7,
                      },
                    ]),
                  ]
                : []),
            ]
          : [],
        {
          figure: fig,
          title: 'loss',
          x: { label: 'Adam step', limits: [0, trained?.input.options.steps ?? steps] },
          y: { label: 'loss on the training set', scale: 'log' },
        },
      ),
    [history, marker, trained, steps, tokens],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Training a VQ-VAE"
      playback={playback}
      caption={`A VQ-VAE with a two-dimensional latent, trained by Adam on ${N} points. The encoder and decoder are multilayer perceptrons with two hidden layers of 32 units, the reconstruction term is the squared error divided by 2, and the codebook starts as K draws from a standard normal. The training runs in the browser and fills in as it goes. Top left: the encoder outputs z_e of the training points (grey) and the codes (black), with the latent space shaded by the nearest code. Top right: the data (grey) and its reconstructions (black). The decoder only ever sees the K codes, so every reconstruction is one of at most K points. Bottom: the reconstruction term and the codebook and commitment terms (the commitment term alone under the moving average), on a log scale; the dot marks the checkpoint played. With the codebook loss, at β = 0 nothing holds the encoder outputs near the codes: they drift outwards without limit, the codes chase them, and the vector-quantisation terms grow by orders of magnitude. Between β = 0.1 and 0.25 the encoder outputs gather around the codes and the reconstructions spread along the data. At β = 2 the encoder outputs are pulled so tightly onto the codes that some codes lose all their points. The moving-average update drops the codebook loss and sets each code, after every step, to the decay-0.99 running mean of the encoder outputs assigned to it. On two moons with K = 8, the codebook loss leaves 5, 8 and 7 codes in use after 1,500 steps for seeds 1, 2 and 3; the moving average keeps all 8 in use for each.${status ? ` (${status})` : ''}`}
      controls={
        <div className="flex w-full flex-col gap-3">
          <div className="flex flex-wrap gap-3">
            <Select label="data" value={data} options={DATA_OPTIONS} onChange={(v) => set({ data: v })} />
            <Select label="codebook size K" value={codes} options={SIZES} onChange={(v) => set({ codes: v })} />
            <Select label="codebook update" value={update} options={UPDATES} onChange={(v) => set({ update: v })} />
            <NumberField
              label="commitment weight β"
              value={beta}
              onChange={(v) => set({ beta: v })}
              min={0}
              max={4}
              ladder={[0, 0.1, 0.25, 1, 2]}
              slider={false}
            />
            <NumberField
              label="Adam steps"
              value={steps}
              onChange={(v) => set({ steps: v })}
              min={100}
              max={6000}
              integer
              ladder={[500, 1500, 3000]}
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
          </div>
          <Player
            controller={playback}
            stamp={(s) => (current ? `step ${current.checkpoints[s]?.step ?? 0}` : status || 'training…')}
          />
        </div>
      }
      readouts={[
        { label: 'step', value: cp ? String(cp.step) : '…' },
        { label: 'reconstruction term', value: marker ? formatNumber(marker.rec) : '…' },
        { label: 'mean ‖z_e − z_q‖²', value: view ? formatNumber(view.error) : '…' },
        { label: 'codes in use', value: view ? `${view.used} of ${shownCodes}` : '…' },
        { label: 'perplexity of code use', value: view ? formatNumber(view.perplexity) : '…' },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" aspect={360 / PANEL} narrowAspect={350 / PANEL} build={buildLatent} />
        <ResponsiveChart className="min-w-0" aspect={360 / PANEL} narrowAspect={350 / PANEL} build={buildData} />
        <div className="min-w-0 md:col-span-2">
          <ResponsiveChart aspect={720 / (PANEL * 0.75)} narrowAspect={350 / (PANEL * 0.75)} build={buildLoss} />
        </div>
      </div>
    </FigureFrame>
  )
}
