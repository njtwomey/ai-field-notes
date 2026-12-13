/**
 * Autoencoders trained in the page's worker (`autoencoder-run.ts`, composed from omai-engine's `mlp`, `vectorQuantise`
 * and optimisers) on 2-d point clouds or 5 × 7 digits: reconstructions, prior samples and the decoded code grid against
 * the data, the codes of the data, and the loss parts, played over checkpoints.
 */
import { useCallback, useEffect, useMemo } from 'react'
import { cartesian, heatmap, lines, points, type Layer, type PointSet } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  ControlPanel,
  DraggableLine,
  FigureFrame,
  NumberField,
  Player,
  ResponsiveChart,
  Toggle,
  useParams,
  usePlayback,
  useTokens,
  Select,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { TrainBar, useWorkerRun } from '../../_shared/worker-run'
import type { AutoencoderData, AutoencoderInput, AutoencoderKind, AutoencoderRun } from './autoencoder-run'

type Tok = ReturnType<typeof useTokens>
const tab = (t: Tok, k: number) =>
  [t.tab0, t.tab1, t.tab2, t.tab3, t.tab4, t.tab5, t.tab6, t.tab7, t.tab8, t.tab9][k % 10]
const fmt = (v: number | undefined, digits = 3) =>
  v !== undefined && Number.isFinite(v) ? formatNumber(Number(v.toPrecision(digits))) : '—'

const createWorker = () => new Worker(new URL('./autoencoder.worker.ts', import.meta.url), { type: 'module' })

const DATASETS: readonly { value: AutoencoderData; label: string }[] = [
  { value: 'moons', label: 'two moons' },
  { value: 'spirals', label: 'two spirals' },
  { value: 'ring', label: '8 Gaussians on a ring' },
  { value: 'digits', label: '5 × 7 digits' },
]
const KINDS: readonly { value: AutoencoderKind; label: string }[] = [
  { value: 'autoencoder', label: 'autoencoder' },
  { value: 'vae', label: 'VAE' },
  { value: 'cvae', label: 'conditional VAE' },
  { value: 'vqvae', label: 'VQ-VAE' },
]
const BOX = 2.5

/** Images (rows of 35 = 7 × 5 pixels) laid out in a grid of `cols` columns with a 1-pixel gap, as heatmap rows. */
function tiles(images: readonly (readonly number[])[], cols: number) {
  const count = images.length
  const r = Math.ceil(count / cols)
  const H = r * 8 - 1
  const W = cols * 6 - 1
  const out = Array.from({ length: H }, () => new Array<number>(W).fill(Number.NaN))
  images.forEach((img, k) => {
    const R = Math.floor(k / cols)
    const C = k % cols
    for (let i = 0; i < 7; i++)
      for (let j = 0; j < 5; j++) {
        const row = out[H - 1 - (R * 8 + i)]
        if (row) row[C * 6 + j] = Math.min(1, Math.max(0, img[i * 5 + j] ?? 0))
      }
  })
  return { z: out, x: Array.from({ length: W }, (_, j) => j), y: Array.from({ length: H }, (_, i) => i) }
}

const cloud = (rows: readonly (readonly number[])[], set: Omit<PointSet, 'x' | 'y'>): PointSet => ({
  ...set,
  x: rows.map((p) => p[0] ?? 0),
  y: rows.map((p) => p[1] ?? 0),
})

export function AutoencoderShowcase() {
  const t = useTokens()
  const { values, set } = useParams({
    data: 'moons' as AutoencoderData,
    kind: 'vae' as AutoencoderKind,
    latent: 2,
    beta: 1,
    codes: 16,
    steps: 1500,
    rate: 2e-3,
    seed: 1,
    grid: true as boolean,
    samples: true as boolean,
  })
  const settings: AutoencoderInput = {
    data: values.data,
    kind: values.kind,
    latent: values.latent,
    // The VQ-VAE's commitment weight is 0.25 while β is left at its default of 1.
    beta: values.kind === 'vqvae' && values.beta === 1 ? 0.25 : values.beta,
    codes: values.codes,
    steps: values.steps,
    stepSize: values.rate,
    seed: values.seed,
  }
  const trained = useWorkerRun<AutoencoderInput, AutoencoderRun>(settings, (s) => s, createWorker)
  const run = trained.shown?.result ?? null
  const shots = useMemo(() => run?.checkpoints ?? [], [run])
  const playback = usePlayback(Math.max(1, shots.length), { fps: 60 })
  const { pause, seek } = playback
  useEffect(() => {
    pause()
    seek(0)
  }, [run, pause, seek])
  const index = Math.min(playback.frame, Math.max(0, shots.length - 1))
  const shot = shots[index]
  const pickStep = (step: number) => {
    let best = 0
    shots.forEach((c, i) => {
      if (Math.abs(c.step - step) < Math.abs((shots[best]?.step ?? 0) - step)) best = i
    })
    pause()
    seek(best)
  }
  const hist = run?.history
  // The loss parts at the shown checkpoint's step.
  const at = hist && shot ? hist.step.findIndex((s) => s >= shot.step) : -1
  const L = run?.latent ?? values.latent
  const title = !run ? (trained.running ? 'training…' : 'press Train to start') : undefined

  const buildData = useCallback(
    (fig: Figure) => {
      if (run?.images && shot) {
        const p = tiles([...shot.reconstructions.slice(0, 24), ...shot.samples.slice(0, 30)], 12)
        return cartesian(
          [
            heatmap(p.z, {
              x: p.x,
              y: p.y,
              smooth: 'cells',
              ramp: 'blues',
              range: [0, 1],
              label: 'pixel',
              colourBar: false,
            }),
          ],
          {
            figure: fig,
            aspect: 'equal',
            legend: false,
            title: 'reconstructions (top) and samples (bottom)',
            x: { limits: [-0.5, p.x.length - 0.5], show: false, splitLine: false },
            y: { limits: [-0.5, p.y.length - 0.5], show: false, splitLine: false },
          },
        )
      }
      const sets: PointSet[] = []
      if (run && !run.images)
        sets.push(cloud(run.data, { name: 'data', colour: t.muted, size: 3, opacity: 0.5, outline: false }))
      if (shot && !run?.images) {
        if (values.samples)
          sets.push(cloud(shot.samples, { name: 'samples', colour: tab(t, 6), size: 3, outline: false }))
        sets.push(cloud(shot.reconstructions, { name: 'reconstructions', colour: tab(t, 4), size: 3, outline: false }))
        if (values.grid && shot.grid) sets.push(cloud(shot.grid, { name: 'decoded grid', colour: t.fg, size: 4 }))
      }
      return cartesian(
        sets.length > 0 ? [points(sets)] : [lines([{ x: [-BOX, BOX], y: [0, 0], colour: t.grid, width: 0.5 }])],
        {
          figure: fig,
          aspect: 'equal',
          legend: false,
          title: title ?? 'data, reconstructions and samples',
          x: { label: 'x₁', limits: [-BOX, BOX] },
          y: { label: 'x₂', limits: [-BOX, BOX] },
        },
      )
    },
    [run, shot, values.samples, values.grid, title, t],
  )

  const buildCodes = useCallback(
    (fig: Figure) => {
      const layers: Layer[] = []
      if (run && shot) {
        const K = Math.max(...run.labels) + 1
        const sets: PointSet[] = Array.from({ length: K }, (_, k) => {
          const own = shot.codes.filter((_, i) => run.labels[i] === k)
          return {
            name: run.images ? `digit ${k}` : `class ${k + 1}`,
            x: own.map((c) => c[0] ?? 0),
            y: own.map((c) => (L > 1 ? (c[1] ?? 0) : 0)),
            colour: tab(t, k),
            size: 3,
            outline: false,
          }
        })
        layers.push(points(sets))
        if (shot.codebook)
          layers.push(
            points([
              cloud(
                shot.codebook.map((c) => [c[0] ?? 0, L > 1 ? (c[1] ?? 0) : 0]),
                { name: 'codebook', colour: t.fg, size: 7 },
              ),
            ]),
          )
      }
      return cartesian(layers.length > 0 ? layers : [lines([{ x: [-4, 4], y: [0, 0], colour: t.grid, width: 0.5 }])], {
        figure: fig,
        ...(L > 1 ? { aspect: 'equal' as const } : {}),
        legend: false,
        title: 'codes of the data',
        x: { label: 'z₁', limits: [-4, 4] },
        y: { label: L === 1 ? 'label' : 'z₂', limits: [-4, 4] },
      })
    },
    [run, shot, L, t],
  )

  const steps = run?.input.steps ?? values.steps
  const buildLoss = useCallback(
    (fig: Figure) =>
      cartesian(
        hist
          ? [
              lines([
                {
                  name: 'reconstruction',
                  x: hist.step,
                  y: hist.reconstruction.map((v) => Math.max(1e-3, v)),
                  colour: tab(t, 2),
                },
                {
                  name: run?.input.kind === 'vqvae' ? 'VQ terms' : 'KL',
                  x: hist.step,
                  y: hist.regulariser.map((v) => Math.max(1e-3, v)),
                  colour: tab(t, 3),
                },
              ]),
            ]
          : [lines([{ x: [0, steps], y: [1, 1], colour: t.grid, width: 0.5 }])],
        {
          figure: fig,
          title: 'loss parts',
          x: { label: 'Adam step', limits: [0, steps] },
          y: { label: 'loss (nats per point)', scale: 'log' },
        },
      ),
    [hist, run, steps, t],
  )
  const marker =
    shot && run ? (
      <DraggableLine
        axis="x"
        value={shot.step}
        onChange={pickStep}
        min={0}
        max={run.input.steps}
        label={`step ${shot.step}`}
      />
    ) : undefined
  const status = trained.running
    ? `${Math.round(trained.progress * values.steps)} / ${values.steps} steps`
    : run
      ? `${hist?.step.at(-1) ?? 0} steps trained${run.diverged ? ' (diverged)' : ''}`
      : ''

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Autoencoders, VAEs and VQ-VAEs"
      purpose="An autoencoder squeezes data through a small code and back; a VAE makes the code a distribution pulled towards N(0, I), so that decoding prior draws gives new data, with β trading reconstruction for a tidier code; a conditional VAE also feeds the label to both networks; a VQ-VAE snaps codes to a learnt codebook."
      playback={playback}
      controls={
        <div className="flex w-full flex-col gap-3">
          <ControlPanel title="1 · data and model" columns={values.kind === 'vqvae' ? 5 : 4}>
            <Select label="data" value={values.data} options={DATASETS} onChange={(v) => set({ data: v })} />
            <Select label="model" value={values.kind} options={KINDS} onChange={(v) => set({ kind: v })} />
            <NumberField
              label="code dimension"
              value={values.latent}
              onChange={(v) => set({ latent: v })}
              min={1}
              max={8}
              step={1}
              integer
              ladder={[1, 2, 4]}
            />
            <NumberField
              label="β (KL or commitment weight)"
              value={values.beta}
              onChange={(v) => set({ beta: v })}
              min={0}
              max={20}
              step={0.01}
              ladder={[0.1, 0.25, 1, 4]}
            />
            {values.kind === 'vqvae' && (
              <NumberField
                label="codebook size"
                value={values.codes}
                onChange={(v) => set({ codes: v })}
                min={2}
                max={128}
                step={1}
                integer
                ladder={[4, 8, 16, 32]}
              />
            )}
          </ControlPanel>
          <ControlPanel title="2 · training run" columns={3}>
            <NumberField
              label="Adam steps"
              value={values.steps}
              onChange={(v) => set({ steps: v })}
              min={1}
              max={20000}
              step={1}
              integer
              ladder={[500, 1500, 3000]}
            />
            <NumberField
              label="step size"
              value={values.rate}
              onChange={(v) => set({ rate: v })}
              min={1e-5}
              max={0.1}
              step={1e-5}
              log
              ladder={[5e-4, 1e-3, 2e-3, 5e-3]}
            />
            <NumberField
              label="seed"
              value={values.seed}
              onChange={(v) => set({ seed: v })}
              min={0}
              max={9999}
              step={1}
              integer
            />
          </ControlPanel>
          <ControlPanel title="3 · show" columns={2}>
            <Toggle label="decoded code grid (2-d code)" value={values.grid} onChange={(v) => set({ grid: v })} />
            <Toggle label="samples from the prior" value={values.samples} onChange={(v) => set({ samples: v })} />
          </ControlPanel>
          <TrainBar run={trained} status={status} />
          <Player
            controller={playback}
            stamp={(i) => `checkpoint: step ${shots[Math.min(i, shots.length - 1)]?.step ?? 0}`}
          />
        </div>
      }
      readouts={[
        { label: 'step', value: shot ? String(shot.step) : '—' },
        { label: 'reconstruction', value: hist && at >= 0 ? fmt(hist.reconstruction[at]) : '—' },
        {
          label: run?.input.kind === 'vqvae' ? 'codebook + commitment' : 'KL',
          value: hist && at >= 0 ? fmt(hist.regulariser[at]) : '—',
        },
        ...(run?.input.kind === 'vqvae'
          ? [{ label: 'codes used', value: shot ? `${shot.used} / ${run.input.codes}` : '—' }]
          : []),
      ]}
      caption="The run in the page's worker, composed from omai-engine: MLP encoder and decoder (64 → 64, ReLU) trained by Adam (gradients clipped to norm 10) on minibatches of 64; Gaussian reconstruction with σ = 0.1 for points, Bernoulli (binaryCrossEntropyWithLogits) for the binary digits; vectorQuantise for the VQ-VAE. Points: data (grey), reconstructions of every point, samples decoded from N(0, I) (from a Gaussian fitted to the codes for the plain autoencoder, from random codebook entries for the VQ-VAE; for the conditional VAE, from each label in turn), and with a 2-d code the decoder over a 15 × 15 grid of codes on [−3, 3]², whose image is the learnt manifold. Digits: originals' reconstructions above, then samples (rows by label for the conditional VAE). Middle: the codes of the data, coloured by label, with the codebook in ink for the VQ-VAE. Right: the loss parts. Play the checkpoints or drag the step marker."
    >
      <div className="grid grid-cols-1 gap-2 md:grid-cols-3">
        <ResponsiveChart aspect={1} build={buildData} />
        <ResponsiveChart aspect={1} build={buildCodes} />
        <ResponsiveChart aspect={1} build={buildLoss} overlay={marker} />
      </div>
    </FigureFrame>
  )
}
