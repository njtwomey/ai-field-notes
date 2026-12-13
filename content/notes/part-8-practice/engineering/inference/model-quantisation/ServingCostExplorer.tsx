import { useCallback, useMemo, useState } from 'react'
import { cartesian, lines, points, columns } from 'omai-render/charts'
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
import { zeroRange } from '../../../_shared/figure-helpers'
import { decodeThroughput, servingMemory } from '../_shared/serving-cost'

const fmt = (v: number) => (Number.isFinite(v) ? formatNumber(v) : '—')
const SERVE_BITS = [16, 8, 6, 4, 3, 2]
const INDEX = SERVE_BITS.map((_, i) => i)
const BIT_LABELS = SERVE_BITS.map((b) => `${b}-bit`)
/** A category axis: one tick per bit width, labelled with it. */
const bitAxis = {
  label: 'weight precision',
  limits: [-0.6, SERVE_BITS.length - 0.4] as [number, number],
  ticks: { interval: 1 },
  format: (v: number) => BIT_LABELS[Math.round(v)] ?? '',
}

const KV_OPTIONS = [
  { value: '16', label: '16-bit (FP16 / BF16)' },
  { value: '8', label: '8-bit (FP8 / INT8)' },
  { value: '4', label: '4-bit (INT4)' },
]

export function ServingCostExplorer() {
  const t = useTokens()
  const [billions, setBillions] = useState(7)
  const [layers, setLayers] = useState(32)
  const [kvHeads, setKvHeads] = useState(8)
  const [headDim, setHeadDim] = useState(128)

  const [context, setContext] = useState(4096)
  const [batch, setBatch] = useState(1)
  const [kvBits, setKvBits] = useState(16)

  const [memoryGb, setMemoryGb] = useState(24)
  const [bandwidthGbs, setBandwidthGbs] = useState(1000)
  const [tflops, setTflops] = useState(150)

  const shape = useMemo(
    () => ({ parameters: billions * 1e9, layers, kvHeads, headDim }),
    [billions, layers, kvHeads, headDim],
  )
  const device = useMemo(() => ({ memoryGb, bandwidthGbs, tflops }), [memoryGb, bandwidthGbs, tflops])

  const rows = useMemo(
    () =>
      SERVE_BITS.map((b) => {
        const setup = { weightBits: b, kvBits, batch, context }
        return { bits: b, mem: servingMemory(shape, setup, device), speed: decodeThroughput(shape, setup, device) }
      }),
    [shape, kvBits, batch, context, device],
  )

  const fourBit = rows[3] // index 3 corresponds to 4 bits

  const weightsGb = rows.map((r) => r.mem.weights / 1e9)
  const cacheGb = rows.map((r) => r.mem.kvCache / 1e9)
  const speeds = rows.map((r) => r.speed.tokensPerSecond)
  const memRange = useHeldRange(zeroRange([...weightsGb, ...cacheGb, memoryGb]))
  const speedRange = useHeldRange(zeroRange(speeds))

  const buildMemory = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          columns([
            {
              name: 'model weights',
              x: INDEX.map((i) => i - 0.2),
              height: weightsGb,
              width: 0.38,
              colour: t.tab0,
              opacity: 0.75,
            },
          ]),
          columns([
            {
              name: 'KV cache',
              x: INDEX.map((i) => i + 0.2),
              height: cacheGb,
              width: 0.38,
              colour: t.tab1,
              opacity: 0.75,
            },
          ]),
          lines([
            {
              name: `device memory: ${memoryGb} GB`,
              x: [-0.6, SERVE_BITS.length - 0.4],
              y: [memoryGb, memoryGb],
              colour: t.fg,
              dash: 'dashed',
            },
          ]),
        ],
        {
          figure: fig,
          title: 'VRAM allocation (weights vs KV cache)',
          x: bitAxis,
          y: { label: 'memory consumption (GB)', limits: memRange },
        },
      ),
    [weightsGb, cacheGb, memoryGb, memRange, t],
  )

  const buildSpeed = useCallback(
    (fig: Figure) => {
      const compute = rows.flatMap((r, i) => (r.speed.bound === 'compute' ? [i] : []))
      return cartesian(
        [
          columns([{ name: 'tokens / sec', x: INDEX, height: speeds, width: 0.8, colour: t.tab2, opacity: 0.75 }]),
          ...(compute.length > 0
            ? [
                points([
                  {
                    name: 'compute-bound regime',
                    x: compute,
                    y: compute.map((i) => speeds[i]),
                    colour: t.fg,
                    size: 10,
                  },
                ]),
              ]
            : []),
        ],
        {
          figure: fig,
          title: 'Decoding throughput (tokens/sec roofline)',
          x: bitAxis,
          y: { label: 'decoding speed (tokens/sec)', limits: speedRange },
        },
      )
    },
    [rows, speeds, speedRange, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Serving economics: memory footprint and decoding speed vs bit width"
      purpose="During autoregressive generation, memory bandwidth bounds throughput at small batches: halving bits halves bytes loaded per token, roughly doubling decoding speed until arithmetic throughput saturates."
      controls={
        <>
          <ControlPanel title="1 · Model architecture">
            <NumberField
              label="parameters (billions)"
              value={billions}
              onChange={setBillions}
              min={1}
              max={70}
              step={1}
              integer
              ladder={[1, 7, 14, 70]}
            />
            <NumberField
              label="layers"
              value={layers}
              onChange={setLayers}
              min={12}
              max={80}
              step={4}
              integer
              ladder={[24, 32, 48, 80]}
            />
            <NumberField
              label="KV heads"
              value={kvHeads}
              onChange={setKvHeads}
              min={1}
              max={32}
              step={1}
              integer
              ladder={[4, 8, 16, 32]}
            />
            <NumberField
              label="head dimension"
              value={headDim}
              onChange={setHeadDim}
              min={64}
              max={256}
              step={32}
              integer
              ladder={[64, 128]}
            />
          </ControlPanel>
          <ControlPanel title="2 · Serving configuration">
            <NumberField
              label="batch size"
              value={batch}
              onChange={setBatch}
              min={1}
              max={128}
              step={1}
              integer
              ladder={[1, 4, 16, 64]}
            />
            <NumberField
              label="context length (tokens)"
              value={context}
              onChange={setContext}
              min={512}
              max={32768}
              step={1024}
              integer
              ladder={[2048, 4096, 8192, 16384]}
            />
            <Select
              label="KV cache precision"
              value={String(kvBits)}
              onChange={(v) => setKvBits(Number(v))}
              options={KV_OPTIONS}
            />
          </ControlPanel>
          <ControlPanel title="3 · Hardware device specs">
            <NumberField
              label="device VRAM (GB)"
              value={memoryGb}
              onChange={setMemoryGb}
              min={8}
              max={192}
              step={4}
              integer
              ladder={[16, 24, 48, 80, 141]}
            />
            <NumberField
              label="memory bandwidth (GB/s)"
              value={bandwidthGbs}
              onChange={setBandwidthGbs}
              min={200}
              max={4000}
              step={100}
              integer
              ladder={[400, 1000, 2000, 3350]}
            />
            <NumberField
              label="dense TFLOP/s"
              value={tflops}
              onChange={setTflops}
              min={50}
              max={2000}
              step={50}
              integer
              ladder={[150, 300, 990]}
            />
          </ControlPanel>
        </>
      }
      readouts={[
        { label: '4-bit weights memory', value: `${fmt(fourBit.mem.weights / 1e9)} GB` },
        { label: '4-bit KV cache memory', value: `${fmt(fourBit.mem.kvCache / 1e9)} GB` },
        { label: 'fits on single device', value: fourBit.mem.fits ? 'yes' : 'no' },
        { label: 'bottleneck regime', value: fourBit.speed.bound },
        { label: 'ridge batch (compute limit)', value: fmt(fourBit.speed.ridgeBatch) },
      ]}
      caption="Left: Memory breakdown for weights (blue) and KV cache (orange) across weight bit widths (16-bit down to 2-bit); the dashed horizontal rule marks device VRAM. Right: Roofline decoding speed (tokens per second) bounded by memory bandwidth at low batch and arithmetic compute at high batch. At the opening 7 billion parameters every bit width fits in the 24 GB device (14.5 GB with the cache at 16 bits). From 12 billion parameters the 16-bit weights and cache exceed it, while 4-bit weights fit up to 46 billion."
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" aspect={350 / 280} build={buildMemory} />
        <ResponsiveChart className="min-w-0" aspect={350 / 280} build={buildSpeed} />
      </div>
    </FigureFrame>
  )
}
