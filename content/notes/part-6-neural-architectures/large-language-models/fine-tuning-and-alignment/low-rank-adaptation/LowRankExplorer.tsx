import { useCallback, useEffect, useMemo } from 'react'
import { cartesian, lines, points, referenceLines, type Layer, columns } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  Player,
  ResponsiveChart,
  Toggle,
  useJob,
  usePlayback,
  useParams,
  useTokens,
  Choice,
  Select,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { contentStage } from '@/workers/stage'
import { slotColour } from '../../../_shared/axis-helpers'
import { useLastResult } from '../_shared/hooks'
import type { LowRankRun } from '../_shared/low-rank-fit'
import type { LowRankInput } from '../_shared/low-rank-fit.stage'

/** The side of the square target ΔW. */
const SIZE = 64
/** The scale's numerator α, fixed so that only the convention (α/r or α/√r) changes s. */
const ALPHA = 16
/** About this many checkpoints per run, for the player. */
const CHECKPOINTS = 100
const HEIGHT = 300
const INDEX_AXIS = Array.from({ length: SIZE }, (_, i) => i + 1)

type Scale = 'inverse' | 'inverse-sqrt'
type Optimiser = 'sgd' | 'adam'
type Init = 'lora' | 'pissa'
type Spectrum = 'power' | 'low-rank-plus-noise'
const SCALES: { value: Scale; label: string }[] = [
  { value: 'inverse', label: '$\\alpha/r$ (LoRA)' },
  { value: 'inverse-sqrt', label: '$\\alpha/\\sqrt{r}$ (rsLoRA)' },
]
const OPTIMISERS: { value: Optimiser; label: string }[] = [
  { value: 'sgd', label: 'gradient descent' },
  { value: 'adam', label: 'Adam' },
]
const INITS: { value: Init; label: string }[] = [
  { value: 'lora', label: 'LoRA: $B = 0$, $A$ random' },
  { value: 'pissa', label: 'PiSSA: top-$r$ singular directions' },
]
const SPECTRA: { value: Spectrum; label: string }[] = [
  { value: 'power', label: 'power law $\\sigma_i = i^{-d}$' },
  { value: 'low-rank-plus-noise', label: 'rank 4 plus noise' },
]

const name = (rank: number) => `$r$ = ${rank}`

export function LowRankExplorer() {
  const t = useTokens()
  const { values: state, set } = useParams({
    r: 16,
    scale: 'inverse' as Scale,
    optimiser: 'sgd' as Optimiser,
    sgdRate: 0.05,
    adamRate: 0.005,
    init: 'lora' as Init,
    spectrum: 'power' as Spectrum,
    decay: 1,
    steps: 300,
    seed: 1,
    logLoss: false as boolean,
  })
  const { scale, optimiser, sgdRate, adamRate, init, spectrum, decay, steps, seed, logLoss } = state
  const r = Math.round(state.r)
  const learningRate = optimiser === 'sgd' ? sgdRate : adamRate

  // The chosen rank and the ranks a factor of 4 either side, each in a fixed slot; a side equal to r is not run.
  const lower = Math.max(1, Math.round(r / 4))
  const higher = Math.min(SIZE, 4 * r)
  const roles = useMemo(
    () =>
      [
        { rank: lower, slot: 0, shown: lower < r },
        { rank: r, slot: 1, shown: true },
        { rank: higher, slot: 2, shown: higher > r },
      ]
        .filter((role) => role.shown)
        .map(({ rank, slot }) => ({ rank, slot })),
    [lower, r, higher],
  )

  // The fits run in the stage worker (rank 64 takes seconds); the last fits stay drawn (faded) while new ones run.
  const input = useMemo(
    (): LowRankInput => ({
      target: { size: SIZE, decay: spectrum === 'power' ? decay : 'low-rank-plus-noise', seed },
      options: {
        scale,
        alpha: ALPHA,
        optimiser,
        learningRate,
        steps,
        init,
        seed,
        every: Math.max(1, Math.round(steps / CHECKPOINTS)),
      },
      roles,
    }),
    [spectrum, decay, seed, scale, optimiser, learningRate, steps, init, roles],
  )
  const stages = useMemo(
    () => [
      contentStage<undefined, LowRankRun[]>({
        name: 'fitting',
        module: 'fine-tuning-and-alignment/_shared/low-rank-fit',
        fn: 'lowRank',
        input: () => input,
      }),
    ],
    [input],
  )
  const job = useJob<LowRankRun[]>({ stages, inputs: [input] })
  const fits = useLastResult(job.result)
  const stale = job.phase === 'running'
  const fade = stale ? 0.4 : 1

  // The fits as drawn carry the ranks and slots of the run that produced them.
  const runs = useMemo(() => fits ?? [], [fits])
  const main = runs.find((run) => run.slot === 1)

  // The walk-through opens at step 0 for every new set of fits.
  const count = main ? main.fit.checkpoints.length : 1
  const playback = usePlayback(count, { fps: 60 })
  const { pause, seek } = playback
  useEffect(() => {
    pause()
    seek(0)
  }, [fits, pause, seek])
  const index = Math.min(playback.frame, count - 1)
  const atStep = main?.fit.checkpoints[index]?.step ?? 0
  const runSteps = main ? main.fit.losses.length - 1 : steps
  const stepAxis = useMemo(() => Array.from({ length: runSteps + 1 }, (_, i) => i), [runSteps])

  const buildLoss = useCallback(
    (fig: Figure) => {
      const layers: Layer[] = []
      if (runs.length) {
        layers.push(
          lines(
            runs.map((run) => ({
              name: name(run.rank),
              x: stepAxis,
              y: run.fit.losses,
              colour: slotColour(t, run.slot),
              width: 2,
              opacity: fade,
            })),
          ),
        )
        for (const run of runs)
          if (run.fit.floor > 0 || !logLoss)
            layers.push(referenceLines({ y: [run.fit.floor] }, { colour: slotColour(t, run.slot), dash: 'dashed' }))
        layers.push(referenceLines({ x: [atStep] }, { colour: t.muted, dash: 'solid' }))
        layers.push(
          points([
            {
              name: 'at the played step',
              x: runs.map(() => atStep),
              y: runs.map((run) => run.fit.losses[atStep] ?? Number.NaN),
              colour: t.fg,
              size: 7,
            },
          ]),
        )
      }
      return cartesian(layers, {
        figure: fig,
        x: { label: 'step', limits: [0, runSteps] },
        y: logLoss
          ? { label: '$\\tfrac{1}{2}\\|sBA - \\Delta W\\|^2$', scale: 'log' }
          : { label: '$\\tfrac{1}{2}\\|sBA - \\Delta W\\|^2$', limits: { kind: 'auto', includeZero: true } },
      })
    },
    [runs, stepAxis, runSteps, atStep, logLoss, fade, t],
  )

  const buildSpectrum = useCallback(
    (fig: Figure) => {
      const layers: Layer[] = []
      if (main) {
        layers.push(
          columns([
            {
              x: INDEX_AXIS,
              height: main.fit.targetSpectrum,
              width: 0.7,
              name: 'target $\\Delta W$',
              colour: t.muted,
              opacity: 1,
            },
          ]),
        )
        const curves = [...runs].reverse().map((run) => {
          const values = run.fit.checkpoints[index]?.spectrum ?? new Array<number>(run.rank).fill(0)
          return {
            name: `update, ${name(run.rank)}`,
            x: INDEX_AXIS.slice(0, values.length),
            y: values,
            colour: slotColour(t, run.slot),
            width: 1.5,
            opacity: fade,
          }
        })
        layers.push(lines(curves))
        const mainValues = main.fit.checkpoints[index]?.spectrum ?? []
        layers.push(
          points([
            {
              x: INDEX_AXIS.slice(0, mainValues.length),
              y: mainValues,
              colour: slotColour(t, 1),
              size: 4,
            },
          ]),
        )
      }
      return cartesian(layers, {
        figure: fig,
        x: { label: 'singular value index $i$', limits: [0.5, SIZE + 0.5] },
        y: { label: 'singular value', limits: { kind: 'auto', includeZero: true } },
      })
    },
    [main, runs, index, fade, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="LoRA rank explorer"
      playback={playback}
      caption={`A target change $\\Delta W$ (${SIZE} × ${SIZE}, random singular vectors, the chosen spectrum) is fitted by $s B A$, with $B$ ${SIZE} × $r$ and $A$ $r$ × ${SIZE}, by minimising $\\tfrac{1}{2}\\|sBA - \\Delta W\\|^2$ from LoRA's start ($B = 0$) or PiSSA's (the target's best rank-$r$ approximation), with $\\alpha$ = ${ALPHA}. Three ranks run at once: $r$ and the ranks a factor of 4 either side. Left: the loss by step, each rank's Eckart–Young floor, $\\tfrac{1}{2} \\sum_{i > r} \\sigma_i^2$, dashed in its colour; no rank-$r$ update gets below its floor. Right: the target's singular values (grey) and those of the learned update $sBA$ at the played step (one curve per rank). Drag the amber rank guide on the right, or set $r$. Play the steps: from $B = 0$ each rank fills in the target's top $r$ singular values, largest first, and then stops; the values past $r$ stay at zero. With the default settings and gradient descent, $\\alpha/r$ slows each larger rank: rank 64 takes about six times as many steps as rank 4 to close half of its gap to its floor. $\\alpha/\\sqrt{r}$ brings the three within a factor of about three. At step 300, $\\alpha/r$ leaves rank 64 above rank 16; $\\alpha/\\sqrt{r}$ puts it lowest. With Adam the conventions trade places: $\\alpha/r$ keeps ranks 16 and 64 together and rank 4 within a factor of two, while $\\alpha/\\sqrt{r}$ lets rank 64 close half its gap about six times as fast as rank 4. PiSSA starts every rank at its floor. Gradient descent stays there. Adam first rises a little off it, because it scales the rounding-level gradient up to a step of the learning rate, and then returns.`}
      controls={
        <div className="flex w-full flex-col gap-3">
          <div className="flex flex-wrap gap-3">
            <NumberField
              label="rank $r$"
              value={r}
              onChange={(v) => set({ r: v })}
              min={1}
              max={SIZE}
              step={1}
              integer
            />
            <Choice label="scale $s$" value={scale} options={SCALES} onChange={(v) => set({ scale: v })} />
            <Choice label="optimiser" value={optimiser} options={OPTIMISERS} onChange={(v) => set({ optimiser: v })} />
            {optimiser === 'sgd' ? (
              <NumberField
                label="learning rate $\eta$"
                value={sgdRate}
                onChange={(v) => set({ sgdRate: v })}
                min={0.0001}
                max={1}
                log
                ladder={[0.01, 0.02, 0.05, 0.1]}
              />
            ) : (
              <NumberField
                label="learning rate $\eta$"
                value={adamRate}
                onChange={(v) => set({ adamRate: v })}
                min={0.00001}
                max={0.1}
                log
                ladder={[0.001, 0.002, 0.005, 0.01, 0.02]}
              />
            )}
            <Select label="start" value={init} options={INITS} onChange={(v) => set({ init: v })} />
            <Select label="target spectrum" value={spectrum} options={SPECTRA} onChange={(v) => set({ spectrum: v })} />
            {spectrum === 'power' && (
              <NumberField
                label="decay $d$"
                value={decay}
                onChange={(v) => set({ decay: v })}
                min={0}
                max={3}
                ladder={[0, 0.5, 1, 2]}
              />
            )}
            <NumberField
              label="steps"
              value={steps}
              onChange={(v) => set({ steps: v })}
              min={10}
              max={1000}
              integer
              ladder={[100, 300, 1000]}
            />
            <NumberField label="seed" value={seed} onChange={(v) => set({ seed: v })} min={1} max={999} integer />
            <Toggle label="log loss axis" value={logLoss} onChange={(v) => set({ logLoss: v })} />
          </div>
          <Player
            controller={playback}
            stamp={(f) =>
              !main
                ? `fitting… ${Math.round(job.progress * 100)}%`
                : `step ${main.fit.checkpoints[f]?.step ?? 0} of ${runSteps}`
            }
          />
        </div>
      }
      readouts={
        main
          ? [
              ...runs.map((run) => ({
                label: `${name(run.rank)}: loss at step ${atStep} (floor)`,
                value: `${formatNumber(run.fit.losses[atStep] ?? Number.NaN)} (${formatNumber(run.fit.floor)})`,
              })),
              { label: `scale $s$ at $r$ = ${main.rank}`, value: formatNumber(main.fit.scale) },
            ]
          : [{ label: 'fitting', value: `${Math.round(job.progress * 100)}%` }]
      }
    >
      {!main ? (
        <p className="py-12 text-center text-sm text-muted-foreground">Fitting…</p>
      ) : (
        <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
          <ResponsiveChart aspect={360 / HEIGHT} narrowAspect={1.2} build={buildLoss} />
          <ResponsiveChart
            aspect={360 / HEIGHT}
            narrowAspect={1.2}
            build={buildSpectrum}
            overlay={
              <DraggableLine
                colour={t.tab3}
                axis="x"
                value={r}
                onChange={(v) => set({ r: Math.round(v) })}
                min={1}
                max={SIZE}
                step={1}
                label={`rank $r$ = ${r}`}
              />
            }
          />
        </div>
      )}
    </FigureFrame>
  )
}
