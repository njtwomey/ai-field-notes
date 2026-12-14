import { useCallback, useEffect, useMemo } from 'react'
import palette from '@design/palette.json'
import { cartesian, heatmap, histogram, lines, points } from 'omai-render/charts'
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
  Choice,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { scaledDotProductAttention } from 'omai-engine/nn'
import { Generator, keyFromPath } from 'omai-engine/random'
import { toFlat } from 'omai-engine/tensor'
import { slotColour } from '../../../_shared/axis-helpers'
import { type RingLayout, ringAttentionSteps } from '../_shared/ring-attention'

/** Tokens in the sequence, the query and key width, and the value width. */
const N = 16
const D = 4
const DV = 2
const INDEX = Array.from({ length: N }, (_, i) => i)

type Devices = '2' | '4' | '8'
const DEVICE_OPTIONS: { value: Devices; label: string }[] = [
  { value: '2', label: '2' },
  { value: '4', label: '4' },
  { value: '8', label: '8' },
]
const LAYOUTS: { value: RingLayout; label: string }[] = [
  { value: 'contiguous', label: 'contiguous blocks' },
  { value: 'striped', label: 'striped' },
]

/** Ring attention on 16 tokens, one ring step at a time. */
export function RingSteps() {
  const t = useTokens()
  const { values, set } = useParams({
    devices: '4' as Devices,
    causal: true as boolean,
    layout: 'contiguous' as RingLayout,
    seed: 0,
  })
  const p = Number(values.devices)
  const qkv = useMemo(() => {
    const draw = (part: number, width: number) =>
      new Generator(keyFromPath(values.seed, part)).normal([N, width], 0, 1.2)
    return { q: draw(0, D), k: draw(1, D), v: draw(2, DV) }
  }, [values.seed])
  const exact = useMemo(
    () => toFlat(scaledDotProductAttention(qkv.q, qkv.k, qkv.v, { causal: values.causal })),
    [qkv, values.causal],
  )
  const states = useMemo(
    () =>
      ringAttentionSteps({
        q: toFlat(qkv.q),
        k: toFlat(qkv.k),
        v: toFlat(qkv.v),
        d: D,
        dv: DV,
        devices: p,
        causal: values.causal,
        layout: values.layout,
      }),
    [qkv, p, values.causal, values.layout],
  )
  const walk = usePlayback(states.length, { fps: 60 })
  const { pause, seek } = walk
  useEffect(() => {
    pause()
    seek(0)
  }, [states, pause, seek])
  const at = states[Math.min(walk.frame, states.length - 1)] ?? states[0]
  const last = states[states.length - 1] ?? at

  // Share of each query's final softmax mass folded in so far: ℓ e^{m − m_final} / ℓ_final.
  const mass = useMemo(
    () =>
      INDEX.map((i) => {
        const l = at?.normaliser[i] ?? 0
        const lf = last?.normaliser[i] ?? 0
        if (l <= 0 || lf <= 0) return 0
        return (l * Math.exp((at?.max[i] ?? 0) - (last?.max[i] ?? 0))) / lf
      }),
    [at, last],
  )
  const error = useMemo(() => {
    let worst = 0
    for (const i of INDEX) {
      const l = last?.normaliser[i] ?? 0
      for (let c = 0; c < DV; c++) {
        worst = Math.max(worst, Math.abs((last?.accumulator[i * DV + c] ?? 0) / l - (exact[i * DV + c] ?? 0)))
      }
    }
    return worst
  }, [last, exact])

  const buildRing = useCallback(
    (fig: Figure) => {
      const angle = (dev: number) => Math.PI / 2 - (2 * Math.PI * dev) / p
      const xs = Array.from({ length: p }, (_, dev) => Math.cos(angle(dev)))
      const ys = Array.from({ length: p }, (_, dev) => Math.sin(angle(dev)))
      const arrows = xs.map((x, dev) => {
        const next = (dev + 1) % p
        const nx = xs[next] ?? 0
        const ny = ys[next] ?? 0
        const y = ys[dev] ?? 0
        return {
          name: 'sends keys and values to',
          x: [x + 0.18 * (nx - x), x + 0.82 * (nx - x)],
          y: [y + 0.18 * (ny - y), y + 0.82 * (ny - y)],
          colour: t.muted,
          width: 1.5,
        }
      })
      const holds = at?.holds ?? []
      return cartesian(
        [
          lines(arrows),
          ...xs.map((x, dev) =>
            points([
              {
                name: `device ${dev}`,
                x: [x],
                y: [ys[dev] ?? 0],
                colour: slotColour(t, dev),
                size: 22,
                symbol: 'rect',
              },
            ]),
          ),
          points([
            {
              name: 'labels',
              x: xs.map((x) => 1.25 * x),
              y: ys.map((y) => 1.25 * y),
              symbol: 'none',
              labels: xs.map((_, dev) => {
                const src = holds[dev] ?? -1
                return src < 0 ? `Q${dev}` : `Q${dev} · K${src}V${src}`
              }),
              labelPosition: 'inside',
            },
          ]),
        ],
        {
          figure: fig,
          aspect: 'equal',
          legend: false,
          title: at && at.t > 0 ? `ring step ${at.t}` : 'start: own blocks',
          x: { limits: [-1.7, 1.7], show: false, splitLine: false },
          y: { limits: [-1.6, 1.6], show: false, splitLine: false },
        },
      )
    },
    [p, at, t],
  )

  const buildPairs = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          // Rows flipped (heatmap rows run bottom-up): query 0 at the top.
          heatmap(
            INDEX.map((i) => at?.folded[N - 1 - i] ?? []),
            {
              x: INDEX,
              y: INDEX,
              smooth: 'cells',
              ramp: palette.sequential,
              range: [1, Math.max(2, p)],
              label: 'step',
            },
          ),
        ],
        {
          figure: fig,
          aspect: 'equal',
          adjustable: 'box',
          legend: false,
          title: 'pairs folded in',
          x: { label: 'key position $j$', limits: [-0.5, N - 0.5] },
          y: {
            label: 'query position $i$',
            limits: [-0.5, N - 0.5],
            format: (v: number) => (Number.isInteger(v) ? String(N - 1 - v) : ''),
          },
        },
      ),
    [at, p],
  )

  const buildMass = useCallback(
    (fig: Figure) => {
      const owner = at?.owner ?? []
      const layers = Array.from({ length: p }, (_, dev) => {
        const mine = INDEX.filter((i) => owner[i] === dev)
        return mine.length === 0
          ? []
          : [
              histogram(mine, {
                bins: mine.flatMap((k) => [k - 0.4, k + 0.4]),
                weights: mine.map((i) => mass[i] ?? 0),
                colour: slotColour(t, dev),
                name: `device ${dev}`,
              }),
            ]
      }).flat()
      return cartesian(layers, {
        figure: fig,
        legend: false,
        title: 'softmax mass seen so far',
        x: { label: 'query position $i$', limits: [-0.6, N - 0.4] },
        y: { label: 'share', limits: [0, 1], format: 'percent' },
      })
    },
    [at, p, mass, t],
  )

  const work = last?.work ?? []
  const critical = work.reduce((s, w) => s + Math.max(0, ...w), 0)
  const total = work.flat().reduce((a, b) => a + b, 0)
  const shown = at?.work ?? []
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Ring attention: key-value blocks travel, queries stay"
      purpose="Step the ring to watch each device fold one key-value block per step into its queries' running softmax statistics, and compare contiguous and striped token layouts under a causal mask."
      playback={walk}
      caption={`Sixteen tokens with random queries, keys and values (width 4, values of width 2) split over ${p} devices, ${values.layout === 'striped' ? 'striped: token $t$ lives on device $t \\bmod ' + p + '$' : 'in contiguous blocks of ' + N / p + ' tokens'}. Top left: the ring. At step $s$ each device $i$ holds the key-value block that started on device $(i - s + 1) \\bmod ${p}$, computes the scores of its own queries against it and merges them into each query's running maximum, normaliser and output with the online-softmax rule; then it passes the block on. Top right: every query-key pair (query 0 at the top), coloured by the step at which it was folded in${values.causal ? '; pairs above the diagonal are masked' : ''}. Bottom: the share of each query's final softmax normaliser accumulated so far, coloured by the device that owns the query; every bar reaches 100% after ${p} steps, and the output then equals exact attention (largest difference ${error.toExponential(1)}). With a causal mask and contiguous blocks, device 0 has work only at the first step while the last device works at every step; striping evens the work out. Step with the player.`}
      controls={
        <>
          <Choice
            label="devices $P$"
            value={values.devices}
            options={DEVICE_OPTIONS}
            onChange={(v) => set({ devices: v })}
          />
          <Choice label="token layout" value={values.layout} options={LAYOUTS} onChange={(v) => set({ layout: v })} />
          <Toggle label="causal mask" value={values.causal} onChange={(v) => set({ causal: v })} />
          <NumberField
            label="seed"
            value={values.seed}
            onChange={(v) => set({ seed: Math.max(0, Math.round(v)) })}
            min={0}
            max={999}
            step={1}
            integer
          />
          <div className="w-full">
            <Player
              controller={walk}
              stamp={(k) => `ring step ${Math.min(k, states.length - 1)} of ${states.length - 1}`}
            />
          </div>
        </>
      }
      readouts={[
        { label: 'pairs per device at this step', value: (shown[shown.length - 1] ?? []).join(', ') || '–' },
        { label: 'time with steps in lockstep (pairs)', value: formatNumber(critical) },
        { label: 'ideal, work split evenly (pairs)', value: formatNumber(total / p) },
        { label: 'load imbalance', value: `${formatNumber(total > 0 ? (critical * p) / total : 1, { digits: 3 })}×` },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" square build={buildRing} />
        <ResponsiveChart className="min-w-0" square build={buildPairs} />
        <ResponsiveChart className="min-w-0 md:col-span-2" aspect={720 / 240} build={buildMass} />
      </div>
    </FigureFrame>
  )
}
