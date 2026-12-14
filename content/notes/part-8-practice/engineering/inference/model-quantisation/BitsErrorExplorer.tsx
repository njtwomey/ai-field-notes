import { useCallback, useMemo, useState } from 'react'
import { cartesian, lines, points, columns, segments } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  ControlPanel,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  useTokens,
  useHeldRange,
  Select,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { fitRange } from 'omai-render/figure'
import { dequantise, quantisationError, quantise, quantParams, type QuantParams } from 'omai-engine/nn'
import { Generator, keyFromPath } from 'omai-engine/random'
import { fromStorage, toFlat, type Tensor } from 'omai-engine/tensor'
import { slotColour, zeroRange } from '../../../_shared/figure-helpers'

const fmt = (v: number) => (Number.isFinite(v) ? formatNumber(v) : '—')
const BITS = [2, 3, 4, 5, 6, 7, 8]

function weightMatrix(kind: string, seed: number): Tensor {
  const draw = (part: string) => new Generator(keyFromPath(0, 'quantise-weights', seed, part))
  const z = toFlat(draw('z').normal([16, 64]))
  const chi = toFlat(draw('chi').normal([16, 64, 3]))
  const scale = toFlat(draw('rows').uniform([16], -1.2, 1.2)).map((v) => 10 ** v)
  const out = Float64Array.from(z, (v, i) => {
    const t = kind === 'heavy' ? v / Math.sqrt((chi[3 * i] ** 2 + chi[3 * i + 1] ** 2 + chi[3 * i + 2] ** 2) / 3) : v
    const r = Math.floor(i / 64)
    return 0.1 * t * (kind === 'rows' ? scale[r] : 1)
  })
  return fromStorage(out, [16, 64], 'float64')
}

type Rounding = 'nearest' | 'stochastic'

/** Mean squared error, SQNR and clipped share of the quantise–dequantise round trip, rounding to nearest or stochastically. */
const roundTripError = (W: Tensor, p: QuantParams, rounding: Rounding = 'nearest') =>
  quantisationError(
    W,
    dequantise(quantise(W, p, rounding === 'stochastic' ? { rounding, key: keyFromPath(0, 'quantise-sr') } : {}), p),
    { qp: p },
  )

function histogram(values: ArrayLike<number>, lo: number, hi: number, bins: number) {
  const counts = new Array<number>(bins).fill(0)
  const w = (hi - lo) / bins
  for (let i = 0; i < values.length; i++) {
    const k = Math.floor((values[i] - lo) / w)
    if (k >= 0 && k < bins) counts[k]++
  }
  return { x: counts.map((_, k) => lo + (k + 0.5) * w), y: counts, width: w }
}

const VARIANTS = [
  { key: 'tensor', label: 'per tensor, nearest', axis: undefined, rounding: 'nearest' },
  { key: 'channel', label: 'per channel, nearest', axis: 0, rounding: 'nearest' },
  { key: 'stochastic', label: 'per tensor, stochastic', axis: undefined, rounding: 'stochastic' },
] as const

const KIND_OPTIONS = [
  { value: 'gaussian', label: 'Gaussian' },
  { value: 'heavy', label: 'heavy-tailed (Student $t_3$)' },
  { value: 'rows', label: 'channels on different scales' },
]
const SCHEME_OPTIONS: { value: 'symmetric' | 'affine'; label: string }[] = [
  { value: 'symmetric', label: 'symmetric (zero-point = 0)' },
  { value: 'affine', label: 'affine (asymmetric min/max)' },
]
const GRANULARITY_OPTIONS: { value: 'tensor' | 'channel'; label: string }[] = [
  { value: 'tensor', label: 'per tensor (single scale)' },
  { value: 'channel', label: 'per output channel (row)' },
]

export function BitsErrorExplorer() {
  const t = useTokens()
  const [kind, setKind] = useState('rows')
  const [seed, setSeed] = useState(0)
  const [bits, setBits] = useState(4)
  const [scheme, setScheme] = useState<'symmetric' | 'affine'>('symmetric')
  const [granularity, setGranularity] = useState<'tensor' | 'channel'>('tensor')

  const W = useMemo(() => weightMatrix(kind, seed), [kind, seed])
  const w = useMemo(() => Array.from(toFlat(W)), [W])

  const params: QuantParams = useMemo(
    () =>
      quantParams(W, {
        bits,
        symmetric: scheme === 'symmetric',
        ...(granularity === 'channel' ? { axis: 0 } : {}),
      }),
    [W, bits, scheme, granularity],
  )

  const err = useMemo(() => roundTripError(W, params), [W, params])

  const curves = useMemo(
    () =>
      VARIANTS.map((v) =>
        BITS.map((b) => {
          const p = quantParams(W, {
            bits: b,
            symmetric: scheme === 'symmetric',
            ...(v.axis === undefined ? {} : { axis: v.axis }),
          })
          return roundTripError(W, p, v.rounding).sqnr
        }),
      ),
    [W, scheme],
  )

  const span = Math.max(...w.map(Math.abs)) * 1.05
  const histAll = useMemo(() => histogram(w, -span, span, 80), [w, span])
  const histRow0 = useMemo(() => histogram(w.slice(0, 64), -span, span, 80), [w, span])

  const levels = useMemo(() => {
    const s = params.scale[0]
    const z = params.zeroPoint[0]
    const nLevels = params.qmax - params.qmin + 1
    if (nLevels > 64) return []
    return Array.from({ length: nLevels }, (_, k) => s * (params.qmin + k - z))
  }, [params])

  const countRange = useHeldRange(zeroRange(histAll.y), `${kind}-${seed}`)
  const sqnrRange = useHeldRange(
    fitRange(curves.flat().filter(Number.isFinite), [0, 1], 0.04),
    `${kind}-${seed}-${scheme}`,
  )

  const buildHistogram = useCallback(
    (fig: Figure) => {
      const top = Math.max(...histAll.y) * 0.9
      return cartesian(
        [
          columns([
            {
              name: 'all weights',
              x: histAll.x,
              height: histAll.y,
              width: histAll.width,
              colour: t.tab0,
              opacity: 0.75,
            },
          ]),
          columns([
            {
              name: 'channel 0',
              x: histRow0.x,
              height: histRow0.y,
              width: histRow0.width,
              colour: t.tab1,
              opacity: 0.75,
            },
          ]),
          ...(levels.length > 0
            ? [
                segments(
                  levels.map((l) => ({ from: [l, 0] as const, to: [l, top] as const })),
                  { name: 'quantisation levels', colour: t.tab2, width: 1 },
                ),
              ]
            : []),
        ],
        {
          figure: fig,
          title: 'Weight histogram and grid levels',
          x: { label: 'weight value', limits: [-span, span] },
          y: { label: 'count', limits: countRange },
        },
      )
    },
    [histAll, histRow0, levels, span, countRange, t],
  )

  const buildSqnr = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines(VARIANTS.map((v, i) => ({ name: v.label, x: BITS, y: curves[i], colour: slotColour(t, i) }))),
          points([
            ...VARIANTS.map((v, i) => ({ name: v.label, x: BITS, y: curves[i], colour: slotColour(t, i), size: 6 })),
            { name: 'selected bit width', x: [bits], y: [err.sqnr], colour: t.fg, size: 11 },
          ]),
        ],
        {
          figure: fig,
          title: 'SQNR (dB) against bit width $b$',
          x: { label: 'bits $b$', limits: [1.5, 8.5], ticks: { interval: 1 } },
          y: { label: 'SQNR (dB)', limits: sqnrRange },
        },
      ),
    [curves, bits, err.sqnr, sqnrRange, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Quantisation error and SQNR scaling across bit widths"
      purpose="Every additional bit roughly halves the quantisation step size s and adds ~6 dB of SQNR; when weight variances differ across channels, per-channel scaling drastically outperforms single-tensor scaling."
      controls={
        <>
          <ControlPanel title="1 · Weight distribution">
            <Select label="weight structure" value={kind} onChange={setKind} options={KIND_OPTIONS} />
            <NumberField
              label="seed"
              value={seed}
              onChange={setSeed}
              min={0}
              max={20}
              step={1}
              integer
              ladder={[0, 1, 2, 5]}
            />
          </ControlPanel>
          <ControlPanel title="2 · Quantiser settings">
            <NumberField
              label="bit width $b$"
              value={bits}
              onChange={setBits}
              min={2}
              max={8}
              step={1}
              integer
              ladder={[2, 3, 4, 6, 8]}
            />
            <Select label="scheme" value={scheme} onChange={setScheme} options={SCHEME_OPTIONS} />
            <Select label="granularity" value={granularity} onChange={setGranularity} options={GRANULARITY_OPTIONS} />
          </ControlPanel>
        </>
      }
      readouts={[
        { label: 'integer levels 2ᵇ', value: String(2 ** bits) },
        { label: 'scale s (channel 0)', value: fmt(params.scale[0]) },
        { label: 'zero point z (channel 0)', value: String(params.zeroPoint[0]) },
        { label: 'mean squared error', value: fmt(err.mse) },
        { label: 'SQNR', value: `${fmt(err.sqnr)} dB` },
        { label: 'clipped fraction', value: `${(100 * (err.clipped ?? 0)).toFixed(2)}%` },
      ]}
      caption="Left: histogram of all weights (blue) and of output channel 0 (orange), with the quantisation levels for channel 0 as green vertical lines. When channels have different scales, a per-tensor scale compresses small-channel weights into 1 or 2 levels and the SQNR drops sharply. Right: SQNR (in decibels) against bit width $b$ for per-tensor, per-channel and stochastic rounding, with the theoretical slope of about 6.02 dB per bit; the ink dot marks the chosen bit width."
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" aspect={350 / 280} build={buildHistogram} />
        <ResponsiveChart className="min-w-0" aspect={350 / 280} build={buildSqnr} />
      </div>
    </FigureFrame>
  )
}
