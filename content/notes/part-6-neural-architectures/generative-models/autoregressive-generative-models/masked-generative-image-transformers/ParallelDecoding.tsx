import { useCallback, useEffect, useMemo } from 'react'
import { cartesian, heatmap, lines, points, type Layer } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  FigureFrame,
  NumberField,
  Player,
  ResponsiveChart,
  useParams,
  usePlayback,
  useTokens,
  Select,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import {
  decodeTokens,
  maskedAfterRounds,
  maskGitDecode,
  pairModel,
  tokenSet,
  type MaskSchedule,
} from '../_shared/image-tokens'
import { tokenGridValues } from '../_shared/token-panels'
import { cellsOf, columnAxis, rowAxis, SEQUENTIAL, topRowFirst } from '../_shared/grid-chart'

type Selection = 'confidence' | 'random'
const SCHEDULES: { value: MaskSchedule; label: string }[] = [
  { value: 'cosine', label: 'cosine: $\\cos(\\pi r/2)$' },
  { value: 'linear', label: 'linear: $1 - r$' },
  { value: 'square', label: 'square: $1 - r^2$' },
  { value: 'cube', label: 'cube: $1 - r^3$' },
]
const SELECTIONS: { value: Selection; label: string }[] = [
  { value: 'confidence', label: 'most confident (MaskGIT)' },
  { value: 'random', label: 'random positions' },
]
const SIZE = 64
const K = 16

const cellLayer = (z: number[][], ramp: readonly string[], opacity = 1): Layer =>
  heatmap(topRowFirst(z), {
    x: cellsOf(z[0]?.length ?? 0),
    y: cellsOf(z.length),
    smooth: 'cells',
    ramp,
    range: [0, 1],
    colourBar: false,
    opacity,
  })

/**
 * MaskGIT's iterative decoding of a 16 × 16 token grid with a toy bidirectional model. Every round predicts all masked
 * tokens at once, keeps the most confident and masks the rest again; the number left masked after round t follows
 * the schedule, n_t = ⌈γ(t/T) N⌉.
 */
export function ParallelDecoding() {
  const t = useTokens()
  const { values, set } = useParams({
    rounds: 8,
    schedule: 'cosine' as MaskSchedule,
    selection: 'confidence' as Selection,
    temperature: 4.5,
    seed: 1,
  })
  const T = values.rounds

  const tokens = useMemo(() => tokenSet({ n: 120, size: SIZE, patch: 4, codes: K, seed: 1 }), [])
  const model = useMemo(() => pairModel(tokens.grids, K, tokens.g), [tokens])
  const g = tokens.g
  const N = g * g

  const trace = useMemo(
    () =>
      maskGitDecode(model, {
        rounds: T,
        schedule: values.schedule,
        selection: values.selection,
        temperature: values.temperature,
        seed: values.seed,
      }),
    [model, T, values.schedule, values.selection, values.temperature, values.seed],
  )

  const playback = usePlayback(T + 1, { fps: 60 })
  const { pause, seek } = playback
  useEffect(() => {
    pause()
    seek(0)
  }, [trace, pause, seek])
  const r = Math.min(playback.frame, T)
  const round = trace[r] ?? trace[0]
  const grid = round?.grid ?? []
  const fresh = round?.fixed ?? []

  const buildGrid = useCallback(
    (fig: Figure) => {
      const layers: Layer[] = [cellLayer(tokenGridValues(grid, g, K), SEQUENTIAL)]
      if (fresh.length > 0) {
        const mark = Array.from({ length: g }, () => new Array<number>(g).fill(Number.NaN))
        for (const i of fresh) {
          const row = mark[Math.floor(i / g)]
          if (row) row[i % g] = 1
        }
        layers.push(cellLayer(mark, [t.tab1, t.tab1], 0.55))
      }
      return cartesian(layers, {
        figure: fig,
        aspect: 'equal',
        legend: false,
        x: columnAxis('token column', g),
        y: rowAxis('token row', g),
      })
    },
    [grid, fresh, g, t],
  )

  const buildImage = useCallback(
    (fig: Figure) =>
      cartesian([cellLayer(decodeTokens(tokens, grid), SEQUENTIAL)], {
        figure: fig,
        aspect: 'equal',
        legend: false,
        x: columnAxis('pixel column', SIZE),
        y: rowAxis('pixel row', SIZE),
      }),
    [tokens, grid],
  )

  const counts = useMemo(() => maskedAfterRounds(values.schedule, N, T), [values.schedule, N, T])
  const buildCounts = useCallback(
    (fig: Figure) => {
      const ts = Array.from({ length: T + 1 }, (_, i) => i)
      return cartesian(
        [
          lines([
            {
              name: 'raster order: one token per step',
              x: [0, T],
              y: [N, N - T],
              colour: t.muted,
              dash: 'dashed',
            },
            { name: 'masked tokens', x: ts, y: counts, colour: t.tab0, step: 'end', width: 2 },
          ]),
          points([{ name: 'now', x: [r], y: [counts[r] ?? 0], colour: t.fg, symbol: 'diamond', size: 10 }]),
        ],
        {
          figure: fig,
          x: { label: 'round t', limits: [0, T], ticks: { interval: Math.max(1, Math.round(T / 8)) } },
          y: { label: 'masked tokens', limits: [0, N] },
        },
      )
    },
    [counts, r, T, N, t],
  )

  const perRound = trace.slice(1).map((x) => x.fixed.length)
  const meanConf =
    fresh.length > 0 ? (round?.confidence ?? []).reduce((a, b) => a + b, 0) / Math.max(1, fresh.length) : undefined

  return (
    <FigureFrame
      width="fill"
      height="auto"
      playback={playback}
      title="MaskGIT: a whole token grid in a few rounds"
      caption="Generating a $16 \times 16$ grid of 256 tokens (16 codes of the toy patch tokeniser) with MaskGIT's decoding. Round $t$ predicts every masked position from the tokens already fixed, draws a token at each, keeps the draws with the highest probability so that $\lceil \gamma(t/T) \cdot 256 \rceil$ positions stay masked, and masks the others again. Left: the token grid after the round, with the tokens fixed in this round in orange. Middle: the tokens decoded to patches. Right: masked tokens after each round (blue), with the round played as a diamond; play the rounds from round 0. The cosine schedule fixes few tokens in early rounds, when little context exists, and many at the end; the dashed line is raster-order decoding, which fixes one token per network call. The model is a toy that looks at the four neighbouring tokens through pair counts, so the samples show local edges, not whole shapes. With 'random positions' the first tokens land anywhere; with confidence the background, the easiest prediction, fills in first, and the Gumbel noise on the confidences (scaled by the temperature and annealed to zero) keeps the first rounds from fixing only background."
      controls={
        <div className="flex w-full flex-col gap-3">
          <div className="flex flex-wrap gap-3">
            <NumberField
              label="rounds $T$"
              value={T}
              onChange={(v) => set({ rounds: v })}
              min={1}
              max={64}
              step={1}
              integer
              ladder={[4, 8, 12, 16, 32]}
            />
            <Select
              label="mask schedule $\gamma$"
              value={values.schedule}
              options={SCHEDULES}
              onChange={(v) => set({ schedule: v })}
            />
            <Select
              label="tokens kept"
              value={values.selection}
              options={SELECTIONS}
              onChange={(v) => set({ selection: v })}
            />
            <NumberField
              label="confidence noise temperature"
              value={values.temperature}
              onChange={(v) => set({ temperature: v })}
              min={0}
              max={20}
              step={0.5}
            />
            <NumberField
              label="seed"
              value={values.seed}
              onChange={(v) => set({ seed: v })}
              min={0}
              max={99}
              step={1}
              integer
            />
          </div>
          <Player controller={playback} stamp={(f) => `round ${Math.min(f, T)} of ${T}`} />
        </div>
      }
      readouts={[
        { label: 'tokens fixed per round', value: perRound.join(', ') },
        { label: 'network passes', value: `${T} (raster order: ${N})` },
        {
          label: 'mean probability of the tokens fixed this round',
          value: meanConf === undefined ? 'none' : formatNumber(meanConf),
        },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-3">
        <ResponsiveChart className="min-w-0" square build={buildGrid} />
        <ResponsiveChart className="min-w-0" square build={buildImage} />
        <ResponsiveChart className="min-w-0" square build={buildCounts} />
      </div>
    </FigureFrame>
  )
}
