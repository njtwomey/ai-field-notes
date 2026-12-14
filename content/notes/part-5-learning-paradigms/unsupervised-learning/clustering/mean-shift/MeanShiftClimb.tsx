import { useCallback, useEffect, useMemo, useState } from 'react'
import palette from '@design/palette.json'
import { cartesian, contours, heatmap, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggablePoints,
  FigureFrame,
  inBox,
  NumberField,
  Player,
  ResponsiveChart,
  useParams,
  usePlayback,
  useTokens,
  Choice,
  Select,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { estimateBandwidth, meanShiftAlgorithm, meanShiftCentres } from 'omai-engine/cluster'
import { generate } from 'omai-engine/data'
import { anisotropicBlobs, makeBlobs } from 'omai-engine/datasets'
import { keyFromPath } from 'omai-engine/random'
import { standardise } from 'omai-engine/stats'
import { toArray } from 'omai-engine/tensor'
import { iterate } from 'omai-engine/trace'
import { kdeGrid, type MeanShiftKernel } from '../_shared/modes'

type DataKind = 'blobs' | 'anisotropic'

const DATA_OPTIONS = [
  { value: 'blobs', label: 'three round blobs' },
  { value: 'anisotropic', label: 'three sheared blobs' },
] as const satisfies readonly { value: DataKind; label: string }[]

const KERNELS = [
  { value: 'gaussian', label: 'Gaussian' },
  { value: 'flat', label: 'flat' },
] as const satisfies readonly { value: MeanShiftKernel; label: string }[]

const LIMITS: [number, number] = [-2.8, 2.8]
const GRID = Array.from({ length: 57 }, (_, i) => LIMITS[0] + (i * (LIMITS[1] - LIMITS[0])) / 56)

/** 150 standardised points: three round blobs of unequal size and spread, or omai's sheared (anisotropic) blobs. */
function dataset(kind: DataKind): number[][] {
  const raw =
    kind === 'blobs'
      ? makeBlobs(keyFromPath(0, 21), {
          centers: [
            [0, 0],
            [4, 0.5],
            [2, 3.5],
          ],
          counts: [60, 60, 30],
          sd: [0.7, 0.9, 0.5],
        }).data.x
      : generate(anisotropicBlobs, { knobs: { n: 150 }, key: keyFromPath(0, 47) }).data.x
  return toArray(standardise(raw).transformed) as number[][]
}

/** Every seed's position after each mean-shift step (omai), the first entry the starting positions. */
function climb(x: number[][], seeds: number[][] | undefined, h: number, kernel: MeanShiftKernel) {
  return Array.from(iterate(meanShiftAlgorithm(x, seeds, h, kernel), { maxSteps: 300 }), (s) => s.state)
}

/** Paths of many seeds as one curve, broken by NaN, up to step `upTo`. */
function joinPaths(states: { seeds: number[][] }[], upTo: number) {
  const last = Math.min(upTo, states.length - 1)
  const xs: number[] = []
  const ys: number[] = []
  states[0].seeds.forEach((_, i) => {
    for (let t = 0; t <= last; t++) {
      xs.push(states[t].seeds[i][0])
      ys.push(states[t].seeds[i][1])
    }
    xs.push(NaN)
    ys.push(NaN)
  })
  return { x: xs, y: ys }
}

/** Mean shift on 150 points: every point climbs the kernel density estimate to a mode; one probe can be dragged. */
export function MeanShiftClimb() {
  const t = useTokens()
  const { values, set } = useParams({
    data: 'blobs' as DataKind,
    kernel: 'gaussian' as MeanShiftKernel,
    h: 0.4,
  })
  const { data, kernel, h } = values
  const [probe, setProbe] = useState<[number, number]>([1.6, -1.8])

  const x = useMemo(() => dataset(data), [data])
  const suggested = useMemo(() => estimateBandwidth(x, 0.2), [x])
  const states = useMemo(() => climb(x, undefined, h, kernel), [x, h, kernel])
  const probeStates = useMemo(() => climb(x, [probe], h, kernel), [x, probe, h, kernel])
  const modes = useMemo(() => meanShiftCentres(states[states.length - 1], h), [states, h])
  const density = useMemo(() => kdeGrid(x, GRID, GRID, h, kernel), [x, h, kernel])

  const frames = Math.max(states.length, probeStates.length)
  const pb = usePlayback(frames, { fps: 60 })
  const { pause, seek } = pb
  useEffect(() => {
    pause()
    seek(0)
  }, [states, pause, seek])
  const frame = Math.min(pb.frame, frames - 1)
  const now = states[Math.min(frame, states.length - 1)]
  const probeNow = probeStates[Math.min(frame, probeStates.length - 1)].seeds[0]
  const moving = now.moving.filter(Boolean).length
  const done = frame >= frames - 1

  const build = useCallback(
    (fig: Figure) => {
      const paths = joinPaths(states, frame)
      const probePath = joinPaths(probeStates, frame)
      return cartesian(
        [
          heatmap(density, {
            x: GRID,
            y: GRID,
            ramp: palette.sequential,
            range: [0, 1],
            label: 'density (scaled)',
            opacity: 0.55,
          }),
          contours(density, {
            x: GRID,
            y: GRID,
            levels: [0.1, 0.25, 0.4, 0.55, 0.7, 0.85],
            colour: t.muted,
            labels: false,
          }),
          points([{ name: 'data', x: x.map((p) => p[0]), y: x.map((p) => p[1]), colour: t.muted, size: 4 }]),
          lines([
            { name: 'paths', ...paths, colour: t.tab0, width: 1, opacity: 0.6 },
            { name: 'probe path', ...probePath, colour: t.tab1, width: 2.5 },
          ]),
          points([
            {
              name: 'seeds now',
              x: now.seeds.map((s) => s[0]),
              y: now.seeds.map((s) => s[1]),
              colour: t.tab0,
              size: 5,
            },
            ...(done
              ? [
                  {
                    name: 'modes',
                    x: modes.map((m) => m[0]),
                    y: modes.map((m) => m[1]),
                    colour: t.fg,
                    symbol: 'diamond' as const,
                    size: 15,
                  },
                ]
              : []),
          ]),
        ],
        { figure: fig, aspect: 'equal', x: { label: '$x_1$', limits: LIMITS }, y: { label: '$x_2$', limits: LIMITS } },
      )
    },
    [states, probeStates, frame, density, x, now, modes, done, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Mean shift climbing a kernel density estimate"
      caption="One hundred and fifty standardised points. The shading and contours are the kernel density estimate with bandwidth $h$; every point starts a seed that moves, step by step, to the kernel-weighted mean of the data around it. Play the climb: the seeds run uphill along the blue paths and gather at the modes, shown as ink diamonds when the run ends. Points that reach the same mode form one cluster. Drag the orange probe to start a climb anywhere. A small $h$ gives many modes and a large one merges the blobs. The flat kernel's $h$ is a radius, so it needs a larger $h$ than the Gaussian kernel's standard deviation: the suggested $h$ suits the flat kernel. On the sheared blobs no single Gaussian $h$ is right: at 0.3 three large clusters appear beside two tiny ones, and at 0.4 two blobs already merge."
      playback={pb}
      controls={
        <div className="flex w-full flex-col gap-3">
          <div className="flex flex-wrap items-end gap-3">
            <Select label="data" width="auto" value={data} options={DATA_OPTIONS} onChange={(v) => set({ data: v })} />
            <Choice label="kernel" value={kernel} options={KERNELS} onChange={(v) => set({ kernel: v })} />
            <NumberField
              label="bandwidth $h$"
              value={h}
              onChange={(v) => set({ h: v })}
              min={0.1}
              max={2}
              step={0.05}
              ladder={[0.2, 0.3, 0.4, 0.7, 1]}
            />
          </div>
          <Player controller={pb} stamp={(f) => `step ${Math.min(f, frames - 1)}`} />
        </div>
      }
      readouts={[
        { label: 'step', value: String(frame) },
        { label: 'seeds still moving', value: String(moving) },
        { label: 'clusters (modes)', value: done ? String(modes.length) : '…' },
        { label: 'probe', value: `(${formatNumber(probeNow[0])}, ${formatNumber(probeNow[1])})` },
        { label: 'suggested h (estimateBandwidth, 0.2)', value: formatNumber(suggested) },
      ]}
    >
      <ResponsiveChart
        square
        build={build}
        overlay={
          <DraggablePoints
            points={[probe]}
            colour={t.tab1}
            labels={['probe start']}
            constrain={inBox(LIMITS, LIMITS)}
            onChange={(pts) => {
              const q = pts[0]
              if (q) setProbe([q[0], q[1]])
            }}
          />
        }
      />
    </FigureFrame>
  )
}
