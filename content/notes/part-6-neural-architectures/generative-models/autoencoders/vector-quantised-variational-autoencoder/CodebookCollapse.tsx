import { useCallback, useEffect, useMemo } from 'react'
import { cartesian, histogram, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  FigureFrame,
  NumberField,
  Player,
  ResponsiveChart,
  Select,
  useParams,
  usePlayback,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { nearestCentres } from 'omai-engine/cluster'
import { codebookCollapseTrace, type CollapseInit } from '../_shared/codebook-study'
import { codeCellLayers } from '../_shared/codeCells'
import { pointCloud } from '../_shared/data'

type P = [number, number]

const N = 400
const SPAN = 4
const PANEL = 300
const GRID = Array.from({ length: 61 }, (_, i) => -SPAN + (2 * SPAN * i) / 60)
const GRID_ROWS = GRID.flatMap((y) => GRID.map((x) => [x, y]))

/** Fixed encoder outputs: the encoder is frozen, so only the codebook learns. */
const OUTPUTS: P[] = pointCloud({ kind: 'pinwheel', n: N, arms: 4, noise: 0.05, path: 'vq-vae/collapse' }).x.map(
  (r): P => [r[0] ?? 0, r[1] ?? 0],
)

const INITS: { value: CollapseInit; label: string }[] = [
  { value: 'random', label: 'random normal' },
  { value: 'kmeans++', label: 'k-means++ on the encoder outputs' },
]
const SIZES: { value: number; label: string }[] = [8, 16, 32].map((k) => ({ value: k, label: String(k) }))

export function CodebookCollapse() {
  const tokens = useTokens()
  const { values, set } = useParams({
    k: 16,
    init: 'random' as CollapseInit,
    spread: 3,
    every: 0,
    rate: 0.3,
    steps: 40,
    seed: 325,
  })
  const { k, init, spread, every, rate, steps, seed } = values

  const path = useMemo(
    () => codebookCollapseTrace(OUTPUTS, { k, init, spread, rate, every, steps, seed }),
    [k, init, spread, rate, every, steps, seed],
  )
  const playback = usePlayback(path.length, { fps: 60 })
  const { pause, seek } = playback
  useEffect(() => {
    pause()
    seek(0)
  }, [path, pause, seek])
  const step = Math.min(playback.frame, path.length - 1)
  const now = path[step]

  const palette = useMemo(
    () => [tokens.tab0, tokens.tab1, tokens.tab2, tokens.tab3, tokens.tab4, tokens.tab5, tokens.tab6, tokens.tab7],
    [tokens],
  )
  const cells = useMemo(
    () =>
      codeCellLayers(nearestCentres(GRID_ROWS, now.codes).labels, GRID, k, palette, { opacity: 0.12, edge: tokens.fg }),
    [now.codes, k, palette, tokens],
  )
  const outputs = useMemo(() => ({ x: OUTPUTS.map((p) => p[0]), y: OUTPUTS.map((p) => p[1]) }), [])
  const split = useMemo(() => {
    const live = { x: [] as number[], y: [] as number[] }
    const dead = { x: [] as number[], y: [] as number[] }
    now.codes.forEach((e, j) => {
      const into = (now.usage[j] ?? 0) > 0 ? live : dead
      into.x.push(e[0])
      into.y.push(e[1])
    })
    return { live, dead }
  }, [now])
  const used = now.used
  const usage = useMemo(() => {
    const order = [...now.usage].sort((a, b) => b - a)
    return { x: order.map((_, i) => i + 1), y: order }
  }, [now.usage])
  const usedCurve = useMemo(() => ({ x: path.map((_, t) => t), y: path.map((p) => p.used) }), [path])

  const buildLatent = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          ...cells,
          points([{ name: 'encoder outputs', ...outputs, colour: tokens.muted, size: 3, opacity: 0.7 }]),
          points([{ name: 'codes in use', ...split.live, colour: tokens.fg, size: 9 }]),
          points([{ name: 'dead codes', ...split.dead, colour: tokens.tab7, size: 9 }]),
        ],
        {
          figure: fig,
          aspect: 'equal',
          x: { label: 'latent z₁', limits: [-SPAN, SPAN] },
          y: { label: 'latent z₂', limits: [-SPAN, SPAN] },
        },
      ),
    [cells, outputs, split, tokens],
  )
  const buildUsage = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          histogram(usage.x, {
            bins: usage.x.flatMap((i) => [i - 0.4, i + 0.4]),
            weights: usage.y,
            name: 'share',
            colour: tokens.tab0,
            opacity: 1,
          }),
          lines([
            {
              name: 'uniform 1/K',
              x: [0.5, k + 0.5],
              y: [1 / k, 1 / k],
              colour: tokens.muted,
              dash: 'dashed',
              width: 1,
              opacity: 0.7,
            },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'code, most used first', limits: [0.5, k + 0.5] },
          y: { label: 'share of encoder outputs', limits: [0, 0.5] },
        },
      ),
    [usage, k, tokens],
  )
  const buildUsed = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([{ name: 'codes in use', ...usedCurve, colour: tokens.tab0 }]),
          points([{ name: 'step played', x: [step], y: [used], colour: tokens.fg, size: 7 }]),
        ],
        {
          figure: fig,
          x: { label: 'step', limits: [0, steps] },
          y: { label: 'codes in use', limits: [0, k] },
        },
      ),
    [usedCurve, step, used, steps, k, tokens],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Dead codes and resets"
      playback={playback}
      caption={`Codebook learning with the encoder frozen: ${N} fixed encoder outputs (grey) and K codes, with the latent space shaded by the nearest code. Each step assigns every encoder output to its nearest code and moves each code a fraction of the way (the step size) to the mean of its outputs, a damped k-means update that a step on the codebook loss approximates. Black dots are codes in use; red dots are dead codes, which no encoder output chooses. A dead code's codebook loss is zero, so it never moves. Started from a wide random normal (standard deviation 3), many codes fall outside the data and stay dead: with K = 16 and the default seed, 10 codes are in use at the start and still 10 after 40 steps (3 to 10 at the start over seeds 1 to 7). Restarting every unused code on a random encoder output every 5 steps brings all 16 into use at the first restart, and after 40 steps the mean quantisation error ‖z_e − z_q‖² is 0.11 instead of 0.24. Starting from k-means++ on the encoder outputs uses every code from the first step and ends at 0.06. Top right: the share of encoder outputs per code, most used first. Bottom right: the number of codes in use over the steps.`}
      controls={
        <div className="flex w-full flex-col gap-3">
          <div className="flex flex-wrap gap-3">
            <Select label="codebook size K" value={k} options={SIZES} onChange={(v) => set({ k: v })} />
            <Select label="initial codebook" value={init} options={INITS} onChange={(v) => set({ init: v })} />
            <NumberField
              label="random spread (standard deviation)"
              value={spread}
              onChange={(v) => set({ spread: v })}
              min={0.05}
              max={6}
              ladder={[0.1, 1, 3]}
              slider={false}
            />
            <NumberField
              label="restart unused codes every (0: never)"
              value={every}
              onChange={(v) => set({ every: v })}
              min={0}
              max={50}
              integer
              ladder={[0, 5, 20]}
              slider={false}
            />
            <NumberField
              label="step size"
              value={rate}
              onChange={(v) => set({ rate: v })}
              min={0.05}
              max={1}
              ladder={[0.1, 0.3, 1]}
              slider={false}
            />
            <NumberField
              label="steps"
              value={steps}
              onChange={(v) => set({ steps: v })}
              min={5}
              max={200}
              integer
              ladder={[40, 100]}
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
          <Player controller={playback} stamp={(s) => `step ${s} of ${path.length - 1}`} />
        </div>
      }
      readouts={[
        { label: 'codes in use', value: `${used} of ${k}` },
        { label: 'perplexity of code use', value: formatNumber(now.perplexity) },
        { label: 'mean ‖z_e − z_q‖²', value: formatNumber(now.error) },
        { label: 'codes restarted at this step', value: String(now.restarted.length) },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-[3fr_2fr]">
        <ResponsiveChart className="min-w-0" aspect={430 / PANEL} narrowAspect={350 / PANEL} build={buildLatent} />
        <div className="grid min-w-0 grid-rows-2 gap-2">
          <ResponsiveChart
            className="min-w-0"
            aspect={290 / (PANEL / 2 - 4)}
            narrowAspect={350 / 146}
            build={buildUsage}
          />
          <ResponsiveChart
            className="min-w-0"
            aspect={290 / (PANEL / 2 - 4)}
            narrowAspect={350 / 146}
            build={buildUsed}
          />
        </div>
      </div>
    </FigureFrame>
  )
}
