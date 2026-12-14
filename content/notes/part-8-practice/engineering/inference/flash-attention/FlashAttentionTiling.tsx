import { useCallback, useMemo } from 'react'
import palette from '@design/palette.json'
import { cartesian, columns, heatmap, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  FigureFrame,
  NumberField,
  Player,
  ResponsiveChart,
  Toggle,
  useParams,
  usePlayback,
  useTokens,
} from 'omai-render/react'
import { scaledDotProductAttention } from 'omai-engine/nn'
import { Generator, keyFromPath } from 'omai-engine/random'
import { toFlat } from 'omai-engine/tensor'
import { flashAttentionSteps } from '../_shared/flash-attention'

const FT = 12
const range = (n: number) => Array.from({ length: n }, (_, i) => i)
const INDEX = range(FT)
/** Errors below this are drawn at it, the floor of the log axis. */
const FLOOR = 1e-17

export function FlashAttentionTiling() {
  const tk = useTokens()
  const { values, set } = useParams({ queryBlock: 4, keyBlock: 3, causal: true as boolean })
  const { queryBlock, keyBlock, causal } = values

  const qkv = useMemo(() => {
    const draw = (name: string, d: number) => new Generator(keyFromPath(0, 'flash', name)).normal([FT, d], 0, 1.2)
    return { q: draw('q', 4), k: draw('k', 4), v: draw('v', 2) }
  }, [])

  const exact = useMemo(() => toFlat(scaledDotProductAttention(qkv.q, qkv.k, qkv.v, { causal })), [qkv, causal])

  const steps = useMemo(
    () => flashAttentionSteps(toFlat(qkv.q), toFlat(qkv.k), toFlat(qkv.v), 4, 2, { queryBlock, keyBlock, causal }),
    [qkv, queryBlock, keyBlock, causal],
  )

  const playback = usePlayback(steps.length, { fps: 60 })
  const pos = Math.min(playback.frame, steps.length - 1)
  const at = steps[pos]

  // The step at which each score was folded in (NaN: not yet, or hidden by the causal mask); row i is query i.
  const order = useMemo(() => {
    const z = INDEX.map(() => INDEX.map(() => NaN))
    at.tiles.forEach((tile, n) => {
      if (n >= at.t) return
      for (let i = tile.queries[0]; i < tile.queries[1]; i++) {
        for (let j = tile.keys[0]; j < tile.keys[1]; j++) {
          if (!causal || j <= i) z[i][j] = n + 1
        }
      }
    })
    return z
  }, [at, causal])

  const errors = useMemo(() => {
    const a = at.accumulator
    const l = at.normaliser
    return INDEX.map((i) =>
      l[i] > 0 ? Math.max(...[0, 1].map((c) => Math.abs(a[i * 2 + c] / l[i] - exact[i * 2 + c]))) : NaN,
    )
  }, [at, exact])

  const worst = Math.max(...errors.map((e) => (Number.isFinite(e) ? e : 0)))

  const buildTiles = useCallback(
    (fig: Figure) => {
      const box = at.tile
        ? (() => {
            const [q0, q1] = at.tile.queries
            const [k0, k1] = at.tile.keys
            return {
              x: [k0 - 0.5, k1 - 0.5, k1 - 0.5, k0 - 0.5, k0 - 0.5],
              y: [q0 - 0.5, q0 - 0.5, q1 - 0.5, q1 - 0.5, q0 - 0.5],
            }
          })()
        : null
      return cartesian(
        [
          heatmap(order, {
            x: INDEX,
            y: INDEX,
            smooth: 'cells',
            ramp: palette.sequential,
            range: [1, Math.max(2, at.tiles.length)],
            label: 'tile step',
          }),
          ...(box ? [lines([{ name: 'current tile', ...box, colour: tk.fg, width: 2.5 }])] : []),
        ],
        {
          figure: fig,
          aspect: 'equal',
          legend: false,
          x: { label: 'key index $j$', limits: [-0.5, FT - 0.5] },
          y: { label: 'query index $i$', limits: [-0.5, FT - 0.5], inverse: true },
        },
      )
    },
    [order, at, tk],
  )

  const buildErrors = useCallback(
    (fig: Figure) => {
      const shown = INDEX.filter((i) => Number.isFinite(errors[i]))
      return cartesian(
        shown.length > 0
          ? [
              columns([
                {
                  name: 'error',
                  x: shown,
                  height: shown.map((i) => Math.max(errors[i], FLOOR) - FLOOR),
                  base: FLOOR,
                  width: 0.8,
                  colour: tk.tab0,
                  opacity: 0.75,
                },
              ]),
            ]
          : [],
        {
          figure: fig,
          legend: false,
          x: { label: 'query index $i$', limits: [-0.6, FT - 0.4] },
          y: { label: '$|a_i/\\ell_i - \\text{exact output}|$', scale: 'log', limits: [FLOOR, 10] },
        },
      )
    },
    [errors, tk],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Tiled attention with online softmax"
      purpose="FlashAttention never materialises the full N × N attention matrix in HBM. Instead, it streams tiles into fast SRAM, maintaining running max and normalisers per query, and matches exact attention within machine precision."
      playback={playback}
      controls={
        <>
          <NumberField
            label="queries per tile ($B_r$)"
            value={queryBlock}
            onChange={(v) => set({ queryBlock: v })}
            min={1}
            max={6}
            step={1}
            integer
          />
          <NumberField
            label="keys per tile ($B_c$)"
            value={keyBlock}
            onChange={(v) => set({ keyBlock: v })}
            min={1}
            max={6}
            step={1}
            integer
          />
          <Toggle label="causal mask" value={causal} onChange={(v) => set({ causal: v })} />
          <div className="w-full">
            <Player
              controller={playback}
              stamp={(k) => `tile ${Math.min(k, steps.length - 1)} of ${steps.length - 1}`}
            />
          </div>
        </>
      }
      readouts={[
        { label: 'tiles completed', value: `${at.t} of ${at.tiles.length}` },
        { label: 'skipped (causal mask)', value: String(at.skipped) },
        {
          label: 'current tile',
          value: at.tile ? `[${at.tile.queries.join('..')}, ${at.tile.keys.join('..')}]` : 'done',
        },
        { label: 'max error so far', value: worst > 0 ? worst.toExponential(2) : '0.00' },
      ]}
      caption="Step through the FlashAttention execution. Left: The $N \times N$ attention score grid coloured by the step number at which each block is loaded and merged into SRAM (unshaded tiles have not yet been evaluated; the upper right triangle, keys after their query, is omitted when causal masking is active). The ink outline highlights the current block. Right: The absolute discrepancy between the online accumulator ratio $a_i / \ell_i$ and standard scaled dot-product attention. Each query row drops to machine precision once its final block has been processed."
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" square build={buildTiles} />
        <ResponsiveChart className="min-w-0" aspect={1} build={buildErrors} />
      </div>
    </FigureFrame>
  )
}
