/**
 * Showcase: a GAN on 2-d data, trained in the page's worker (`gan-run.ts`, composed from omai-engine's
 * `ganAlgorithm`, MLPs and optimisers): generated against real points, the discriminator's field with the push on the
 * generator, the optimal discriminator from the known density, the losses and the mode coverage, played over
 * checkpoints.
 */
import { useCallback, useEffect, useMemo } from 'react'
import { cartesian, contours, heatmap, lines, points, vectorField, type Layer } from 'omai-render/charts'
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
import type { GanData, GanGame, GanInput, GanOptimiser, GanRun } from './gan-run'

type Tok = ReturnType<typeof useTokens>
const tab = (t: Tok, k: number) => [t.tab0, t.tab1, t.tab2, t.tab3, t.tab4, t.tab5, t.tab6, t.tab7][k % 8]
const f3 = (v: number | undefined) =>
  v !== undefined && Number.isFinite(v) ? formatNumber(Number(v.toPrecision(3))) : '—'

const createWorker = () => new Worker(new URL('./gan.worker.ts', import.meta.url), { type: 'module' })

const DATASETS: readonly { value: GanData; label: string }[] = [
  { value: 'ring', label: '8 Gaussians on a ring' },
  { value: 'grid', label: '5 × 5 grid of Gaussians' },
  { value: 'pinwheel', label: 'pinwheel (5 arms)' },
  { value: 'roll', label: 'Swiss-roll slice' },
  { value: 'moons', label: 'two moons' },
  { value: 'spirals', label: 'two spirals' },
]
const GAMES: readonly { value: GanGame; label: string }[] = [
  { value: 'minimax', label: 'minimax (original)' },
  { value: 'non-saturating', label: 'non-saturating' },
  { value: 'wasserstein', label: 'Wasserstein + gradient penalty' },
  { value: 'hinge', label: 'hinge' },
]
const OPTIMISERS: readonly { value: GanOptimiser; label: string }[] = [
  { value: 'adam', label: 'Adam (β₁ 0.5)' },
  { value: 'rmsprop', label: 'RMSProp' },
  { value: 'sgd', label: 'SGD' },
]

const DEFAULTS = {
  data: 'ring' as GanData,
  game: 'non-saturating' as GanGame,
  criticSteps: 1,
  hidden: 64,
  generator: 'adam' as GanOptimiser,
  generatorRate: 0.001,
  critic: 'adam' as GanOptimiser,
  criticRate: 0.001,
  steps: 1500,
  batch: 64,
  seed: 4,
  boundary: true as boolean,
}
type Values = typeof DEFAULTS

/**
 * The presets: each sets the whole configuration (Train runs it). Against a discriminator taking five steps per
 * generator step, the minimax generator's gradient vanishes where D rejects its points and it stalls off the data; the
 * non-saturating loss keeps a strong gradient there and finds the modes (Goodfellow et al., 2014, §3). WGAN-GP on two
 * moons first settles on one moon (a collapsed generator) and then slowly spreads to the other.
 */
const STRONG_D: Partial<Values> = {
  data: 'ring',
  criticSteps: 5,
  criticRate: 0.002,
  generatorRate: 0.001,
  steps: 1000,
  seed: 4,
}
const PRESETS: readonly { label: string; values: Partial<Values> }[] = [
  { label: 'minimax, strong D', values: { ...STRONG_D, game: 'minimax' } },
  { label: 'non-saturating, strong D', values: { ...STRONG_D, game: 'non-saturating' } },
  { label: 'WGAN-GP on moons', values: { data: 'moons', game: 'wasserstein', criticSteps: 2, steps: 1000 } },
]

const RATES = [1e-4, 5e-4, 1e-3, 2e-3, 5e-3]

/** The options of a plane chart on the box (equal aspect), titled by the run's state or the panel's name. */
const axes = (fig: Figure, box: number, title: string | undefined, name: string) => ({
  figure: fig,
  aspect: 'equal' as const,
  legend: false,
  title: title ?? name,
  x: { label: 'x₁', limits: [-box, box] as [number, number] },
  y: { label: 'x₂', limits: [-box, box] as [number, number] },
})
/** A placeholder layer so an empty panel keeps its axes. */
const blank = (t: Tok, box: number): Layer => lines([{ x: [-box, box], y: [0, 0], colour: t.grid, width: 0.5 }])

export function GanShowcase() {
  const t = useTokens()
  const { values, set } = useParams(DEFAULTS)
  const { boundary, ...rest } = values
  const settings: GanInput = { ...rest }
  const trained = useWorkerRun<GanInput, GanRun>(settings, (s) => s, createWorker)
  const result = trained.shown?.result ?? null
  const shots = useMemo(() => result?.checkpoints ?? [], [result])
  const playback = usePlayback(Math.max(1, shots.length), { fps: 60 })
  const { pause, seek } = playback
  // A new run opens at its first checkpoint.
  useEffect(() => {
    pause()
    seek(0)
  }, [result, pause, seek])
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

  const box = result?.box ?? 3
  const probability = result ? result.input.game === 'minimax' || result.input.game === 'non-saturating' : true
  // One colour range and one arrow scale for the whole run, so checkpoints compare.
  const scales = useMemo(() => {
    if (!result) return { critic: 1, arrow: 0 }
    let critic = 0
    const lengths: number[] = []
    for (const c of result.checkpoints) {
      for (const r of c.field) for (const v of r) critic = Math.max(critic, Math.abs(v))
      for (const p of c.push) lengths.push(Math.hypot(p[0] ?? 0, p[1] ?? 0))
    }
    lengths.sort((a, b) => a - b)
    const typical = lengths[Math.floor(0.95 * (lengths.length - 1))] || 1
    return { critic: critic || 1, arrow: (0.18 * result.box) / typical }
  }, [result])
  const losses = useMemo(() => {
    if (!result) return null
    const n = result.criticLoss.length
    const stride = Math.max(1, Math.floor(n / 600))
    const x: number[] = []
    const c: number[] = []
    const g: number[] = []
    for (let i = 0; i < n; i += stride) {
      x.push(i + 1)
      c.push(result.criticLoss[i] ?? Number.NaN)
      g.push(result.generatorLoss[i] ?? Number.NaN)
    }
    return { x, c, g }
  }, [result])
  const coverage = useMemo(() => {
    const withCoverage = shots.flatMap((c) => (c.coverage ? [{ step: c.step, ...c.coverage }] : []))
    return {
      x: withCoverage.map((c) => c.step),
      hit: withCoverage.map((c) => c.hit / c.modes),
      quality: withCoverage.map((c) => c.quality),
    }
  }, [shots])

  const title = !result ? (trained.running ? 'training…' : 'press Train to start') : undefined
  const sampleLayer = useMemo(
    () =>
      shot
        ? points([
            {
              name: 'generated',
              x: shot.samples.map((p) => p[0] ?? 0),
              y: shot.samples.map((p) => p[1] ?? 0),
              colour: tab(t, 0),
              size: 3,
              opacity: 0.7,
              outline: false,
            },
          ])
        : null,
    [shot, t],
  )

  const buildSamples = useCallback(
    (fig: Figure) => {
      const layers: Layer[] = []
      if (result) {
        layers.push(
          points([
            {
              name: 'data',
              x: result.data.map((p) => p[0] ?? 0),
              y: result.data.map((p) => p[1] ?? 0),
              colour: t.muted,
              size: 3,
              opacity: 0.5,
              outline: false,
            },
          ]),
        )
      }
      if (sampleLayer) layers.push(sampleLayer)
      if (result)
        layers.push(
          points([
            {
              name: 'mode centres',
              x: result.modes.map((p) => p[0] ?? 0),
              y: result.modes.map((p) => p[1] ?? 0),
              colour: t.fg,
              size: 5,
            },
          ]),
        )
      return cartesian(layers.length > 0 ? layers : [blank(t, box)], axes(fig, box, title, 'generated against real'))
    },
    [result, sampleLayer, box, title, t],
  )

  const buildField = useCallback(
    (fig: Figure) => {
      const layers: Layer[] = []
      if (result && shot) {
        layers.push(
          heatmap(shot.field, {
            x: result.gridX,
            y: result.gridX,
            ...(probability
              ? { ramp: 'blues' as const, range: [0, 1] as [number, number], label: 'D(x)' }
              : {
                  ramp: 'rdbu' as const,
                  centre: 0,
                  range: [-scales.critic, scales.critic] as [number, number],
                  label: 'critic',
                }),
            opacity: 0.8,
          }),
        )
        if (boundary)
          layers.push(
            contours(shot.field, {
              x: result.gridX,
              y: result.gridX,
              levels: [probability ? 0.5 : 0],
              colour: t.fg,
              width: 1,
              labels: false,
            }),
          )
        if (sampleLayer) layers.push(sampleLayer)
        layers.push(
          vectorField(
            shot.push.map((p, i) => {
              const from: [number, number] = [shot.samples[i]?.[0] ?? 0, shot.samples[i]?.[1] ?? 0]
              return {
                from,
                to: [from[0] + scales.arrow * (p[0] ?? 0), from[1] + scales.arrow * (p[1] ?? 0)] as [number, number],
                magnitude: Math.hypot(p[0] ?? 0, p[1] ?? 0),
              }
            }),
            { colour: t.fg, width: 1 },
          ),
        )
      }
      return cartesian(
        layers.length > 0 ? layers : [blank(t, box)],
        axes(fig, box, title, probability ? 'discriminator D(x) and the push on G' : 'critic score and the push on G'),
      )
    },
    [result, shot, probability, scales, boundary, sampleLayer, box, title, t],
  )

  const buildOptimal = useCallback(
    (fig: Figure) => {
      const layers: Layer[] = []
      if (result && shot?.optimal) {
        layers.push(
          heatmap(shot.optimal, {
            x: result.gridX,
            y: result.gridX,
            ramp: 'blues',
            range: [0, 1],
            label: 'D*(x)',
            opacity: 0.8,
          }),
        )
        if (boundary)
          layers.push(
            contours(shot.optimal, {
              x: result.gridX,
              y: result.gridX,
              levels: [0.5],
              colour: t.fg,
              width: 1,
              labels: false,
            }),
          )
        if (sampleLayer) layers.push(sampleLayer)
      }
      return cartesian(
        layers.length > 0 ? layers : [blank(t, box)],
        axes(
          fig,
          box,
          title,
          !probability
            ? 'D* applies to the probability games'
            : result && !shot?.optimal
              ? 'D* needs a known density'
              : 'optimal discriminator D*(x)',
        ),
      )
    },
    [result, shot, boundary, sampleLayer, probability, box, title, t],
  )

  const steps = result?.input.steps ?? values.steps
  const buildLosses = useCallback(
    (fig: Figure) =>
      cartesian(
        losses
          ? [
              lines([
                { name: 'discriminator', x: losses.x, y: losses.c, colour: tab(t, 2) },
                { name: 'generator', x: losses.x, y: losses.g, colour: tab(t, 3) },
              ]),
            ]
          : [lines([{ x: [0, steps], y: [0, 0], colour: t.grid, width: 0.5 }])],
        { figure: fig, title: 'losses', x: { label: 'generator step', limits: [0, steps] }, y: { label: 'loss' } },
      ),
    [losses, steps, t],
  )
  const buildCoverage = useCallback(
    (fig: Figure) =>
      cartesian(
        coverage.x.length > 0
          ? [
              lines([
                { name: 'modes hit', x: coverage.x, y: coverage.hit, colour: tab(t, 4), markers: true },
                { name: 'high-quality share', x: coverage.x, y: coverage.quality, colour: tab(t, 5), markers: true },
              ]),
            ]
          : [lines([{ x: [0, steps], y: [0, 0], colour: t.grid, width: 0.5 }])],
        {
          figure: fig,
          title: 'mode coverage',
          x: { label: 'generator step', limits: [0, steps] },
          y: { label: 'share', limits: [0, 1] },
        },
      ),
    [coverage, steps, t],
  )
  const marker =
    shot && result ? (
      <DraggableLine
        axis="x"
        value={shot.step}
        onChange={pickStep}
        min={0}
        max={result.input.steps}
        label={`step ${shot.step}`}
      />
    ) : undefined

  const presets = (
    <div className="flex flex-wrap items-center gap-1">
      {PRESETS.map((p) => (
        <button
          key={p.label}
          type="button"
          aria-label={`preset: ${p.label}`}
          className="rounded-md border border-input px-2 py-1 hover:bg-muted"
          onClick={() => set({ ...DEFAULTS, ...p.values })}
        >
          {p.label}
        </button>
      ))}
    </div>
  )
  const status = trained.running
    ? `${Math.round(trained.progress * values.steps)} / ${values.steps} steps`
    : result
      ? `${result.generatorLoss.length} steps trained`
      : ''
  const rateField = (label: string, value: number, onChange: (v: number) => void) => (
    <NumberField label={label} value={value} onChange={onChange} min={1e-5} max={0.1} step={1e-5} log ladder={RATES} />
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="A GAN on 2-d data"
      purpose="A generator learns to place points where a discriminator cannot tell them from data; the discriminator's field shows where it pushes, and the known density shows which modes the generator found."
      playback={playback}
      controls={
        <div className="flex w-full flex-col gap-3">
          <ControlPanel title="1 · data and game" columns={4}>
            <Select label="data" value={values.data} options={DATASETS} onChange={(v) => set({ data: v })} />
            <Select label="game" value={values.game} options={GAMES} onChange={(v) => set({ game: v })} />
            <NumberField
              label="discriminator steps per generator step"
              value={values.criticSteps}
              onChange={(v) => set({ criticSteps: v })}
              min={1}
              max={10}
              step={1}
              integer
              ladder={[1, 2, 5]}
            />
            <NumberField
              label="hidden width (both nets, 2 layers)"
              value={values.hidden}
              onChange={(v) => set({ hidden: v })}
              min={4}
              max={256}
              step={1}
              integer
              ladder={[32, 64, 128]}
            />
          </ControlPanel>
          <ControlPanel title="2 · optimisers" columns={4}>
            <Select
              label="generator"
              value={values.generator}
              options={OPTIMISERS}
              onChange={(v) => set({ generator: v })}
            />
            {rateField('generator rate', values.generatorRate, (v) => set({ generatorRate: v }))}
            <Select
              label="discriminator"
              value={values.critic}
              options={OPTIMISERS}
              onChange={(v) => set({ critic: v })}
            />
            {rateField('discriminator rate', values.criticRate, (v) => set({ criticRate: v }))}
          </ControlPanel>
          <ControlPanel title="3 · training run" columns={3}>
            <NumberField
              label="generator steps"
              value={values.steps}
              onChange={(v) => set({ steps: v })}
              min={1}
              max={20000}
              step={1}
              integer
              ladder={[500, 1000, 1500, 2000, 3000]}
            />
            <NumberField
              label="batch"
              value={values.batch}
              onChange={(v) => set({ batch: v })}
              min={1}
              max={1024}
              step={1}
              integer
              ladder={[32, 64, 128]}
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
          <ControlPanel title="4 · show" columns={1}>
            <Toggle
              label="decision boundary (D = ½, critic = 0)"
              value={values.boundary}
              onChange={(v) => set({ boundary: v })}
            />
          </ControlPanel>
          <TrainBar run={trained} status={status} actions={presets} />
          <Player
            controller={playback}
            stamp={(i) => `checkpoint: step ${shots[Math.min(i, shots.length - 1)]?.step ?? 0}`}
          />
        </div>
      }
      readouts={[
        { label: 'step', value: shot ? String(shot.step) : '—' },
        { label: 'modes hit', value: shot?.coverage ? `${shot.coverage.hit} / ${shot.coverage.modes}` : '—' },
        { label: 'high-quality share', value: shot?.coverage ? f3(shot.coverage.quality) : '—' },
        { label: 'D loss', value: shot && result && shot.step > 0 ? f3(result.criticLoss[shot.step - 1]) : '—' },
        { label: 'G loss', value: shot && result && shot.step > 0 ? f3(result.generatorLoss[shot.step - 1]) : '—' },
      ]}
      caption={`The run in the page's worker, composed from omai-engine: an MLP generator (2-d latent noise → ${values.hidden} → ${values.hidden} → 2, ReLU) and discriminator (leaky ReLU), trained by ganAlgorithm with the chosen game (and the gradient penalty for WGAN-GP) on 1000 points. Left: real points (grey), mode centres (ink) and 512 points from fixed latents. Middle: the discriminator, D(x) = σ(logit) for the minimax and non-saturating games or the critic's score, with arrows where the generator's loss pushes 64 of the points (−∇ₓ of generatorLoss; one scale for the whole run, so vanishing gradients show as short arrows). Right: the optimal discriminator D* = p_data/(p_data + p_g), with p_data exact and p_g a Gaussian KDE of the generated points, its bandwidth by leave-one-out likelihood (probability games on data with a known density; the Swiss-roll slice has none); with the decision boundary on, ink lines mark D = ½ (critic = 0). Bottom: both losses, and the share of modes hit and of high-quality points (log p_data above its 1% quantile on the data). Presets: against a discriminator with five steps per generator step, the minimax generator's push vanishes and it stalls off the data, while the non-saturating loss finds the modes; WGAN-GP on two moons first collapses onto one moon. Play the checkpoints, or drag the step marker on either bottom chart.`}
    >
      <div className="grid grid-cols-1 gap-2 md:grid-cols-3">
        <ResponsiveChart aspect={1} build={buildSamples} />
        <ResponsiveChart aspect={1} build={buildField} />
        <ResponsiveChart aspect={1} build={buildOptimal} />
      </div>
      <div className="grid grid-cols-1 gap-2 md:grid-cols-2">
        <ResponsiveChart aspect={2} build={buildLosses} overlay={marker} />
        <ResponsiveChart aspect={2} build={buildCoverage} overlay={marker} />
      </div>
    </FigureFrame>
  )
}
