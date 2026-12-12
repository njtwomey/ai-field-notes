import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, Player, ResponsiveChart, usePlayback, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { Diagram } from '@/components/diagram/Diagram'
import type { DiagramSpec } from '@/components/diagram/types'
import { modernisationLadder } from '../_shared/architectures.ts'
import { networkCost } from '../_shared/network-cost.ts'

/** The ladder, counted once: each step is a whole network. */
const STEPS = modernisationLadder().map((step) => {
  const c = networkCost(step.model.stages, step.model.input)
  return {
    ...step,
    params: c.params / 1e6,
    macs: c.multiplies / 1e9,
    depth: c.depth,
    field: c.layers[1]?.receptiveField.size[0] ?? 1,
  }
})
const LABELS = STEPS.map((s) => s.label)
const AT = STEPS.map((_, i) => i)

/** The three layers of a stage-1 residual block at each step, top to bottom, and the operation after the sum. */
const BLOCKS: [string, string, string, string][] = [
  ['1×1, 64\nBN, ReLU', '3×3, 64\nBN, ReLU', '1×1, 256\nBN', 'ReLU'],
  ['1×1, 64\nBN, ReLU', '3×3, 64\nBN, ReLU', '1×1, 256\nBN', 'ReLU'],
  ['1×1, 64\nBN, ReLU', '3×3, 64\nBN, ReLU', '1×1, 256\nBN', 'ReLU'],
  ['1×1, 64\nBN, ReLU', 'd3×3, 64\nBN, ReLU', '1×1, 256\nBN', 'ReLU'],
  ['1×1, 96\nBN, ReLU', 'd3×3, 96\nBN, ReLU', '1×1, 384\nBN', 'ReLU'],
  ['1×1, 384\nBN, ReLU', 'd3×3, 384\nBN, ReLU', '1×1, 96\nBN', 'ReLU'],
  ['d3×3, 96\nBN, ReLU', '1×1, 384\nBN, ReLU', '1×1, 96\nBN', 'ReLU'],
  ['d7×7, 96\nBN, ReLU', '1×1, 384\nBN, ReLU', '1×1, 96\nBN', 'ReLU'],
  ['d7×7, 96\nLN', '1×1, 384\nGELU', '1×1, 96', 'none'],
  ['d7×7, 96\nLN', '1×1, 384\nGELU', '1×1, 96\nlayer scale', 'none'],
]

function blockSpec(step: number): DiagramSpec {
  const block = BLOCKS[step] ?? BLOCKS[0] ?? ['', '', '', '']
  const [a, b, c, after] = block
  const prev = BLOCKS[step - 1] ?? block
  const changed = (i: number) => step > 0 && prev[i] !== block[i]
  return {
    nodes: [
      { id: 'x', x: 0, y: 1.5, shape: 'text', w: 0.6, label: '$\\xvec$' },
      { id: 'split', x: 1, y: 1.5, shape: 'dot' },
      { id: 'a', x: 2.9, y: 1.5, w: 2.1, h: 1, label: a, tone: 0, highlight: changed(0) },
      { id: 'b', x: 5.4, y: 1.5, w: 2.1, h: 1, label: b, tone: 0, highlight: changed(1) },
      { id: 'c', x: 7.9, y: 1.5, w: 2.1, h: 1, label: c, tone: 0, highlight: changed(2) },
      { id: 'add', x: 9.6, y: 1.5, shape: 'op', label: '$\\oplus$' },
      {
        id: 'after',
        x: 10.9,
        y: 1.5,
        shape: 'pill',
        w: 1.1,
        h: 0.6,
        label: after,
        tone: 'neutral',
        small: true,
        highlight: changed(3),
      },
    ],
    edges: [
      { from: 'x', to: 'split', arrow: 'none' },
      { from: 'split', to: 'a' },
      { from: 'a', to: 'b' },
      { from: 'b', to: 'c' },
      { from: 'c', to: 'add' },
      { from: 'add', to: 'after' },
      {
        from: 'split:n',
        to: 'add:n',
        via: [
          [1, 0.2],
          [9.6, 0.2],
        ],
        label: 'shortcut',
      },
    ],
    unit: 36,
  }
}

/** ResNet-50 to ConvNeXt-T one design change at a time, every step counted as a whole network. */
export function ConvNeXtLadder() {
  const t = useTokens()
  const playback = usePlayback(STEPS.length, { fps: 60 })
  const step = playback.frame
  const s = STEPS[step] ?? STEPS[0]
  const spec = useMemo(() => blockSpec(step), [step])

  const chart = useCallback(
    (key: 'macs' | 'params', colour: string, title: string, label: string, top: number) => (fig: Figure) =>
      cartesian(
        [
          lines([{ name: title, x: AT, y: STEPS.map((p) => p[key]), colour, markers: true }]),
          points([{ name: 'this step', x: [step], y: [s?.[key] ?? 0], colour: t.fg, size: 10 }]),
        ],
        {
          figure: fig,
          title,
          x: {
            label: 'step',
            limits: [-0.5, STEPS.length - 0.5],
            ticks: { interval: 1, rotate: 30 },
            format: (v) => (Number.isInteger(v) ? (LABELS[v] ?? '') : ''),
          },
          y: { label, limits: [0, top] },
          legend: false,
        },
      ),
    [step, s, t],
  )
  const buildMacs = useMemo(() => chart('macs', t.tab0, 'multiply-adds', 'multiply-adds (billions)', 6), [chart, t])
  const buildParams = useMemo(() => chart('params', t.tab1, 'parameters', 'parameters (millions)', 40), [chart, t])
  if (s === undefined) return null
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="From ResNet-50 to ConvNeXt-T, one change at a time"
      playback={playback}
      controls={
        <div className="w-full">
          <Player controller={playback} stamp={(i) => `${i}: ${STEPS[i]?.label ?? ''}`} />
        </div>
      }
      caption="Step through the modernisation of Liu et al. (2022). Top: one residual block of stage 1 at this step, with the layers changed by the step highlighted (d marks a depthwise convolution). Bottom: multiply-adds per 224 × 224 image and parameters of the whole network after each step, counted from its layer specification; the counts agree with the paper's reported GFLOPs within 3%. The depthwise step halves the cost, widening to 96 channels buys it back, and the inverted bottleneck and the move of the depthwise layer bring it to about ResNet-50's 4.1 billion. The receptive field readout is that of stage 1's output, which the 7 × 7 kernels nearly triple."
      readouts={[
        { label: 'change', value: s.change },
        { label: 'multiply-adds', value: `${formatNumber(s.macs)} G` },
        { label: 'parameters', value: `${formatNumber(s.params)} M` },
        { label: 'weight layers', value: s.depth },
        { label: 'receptive field after stage 1', value: `${s.field} px` },
      ]}
    >
      <Diagram
        spec={spec}
        ariaLabel={`Stage-1 block at step ${step}: ${(BLOCKS[step] ?? []).slice(0, 3).join(', ')}`}
      />
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" aspect={350 / 240} narrowAspect={350 / 240} build={buildMacs} />
        <ResponsiveChart className="min-w-0" aspect={350 / 240} narrowAspect={350 / 240} build={buildParams} />
      </div>
    </FigureFrame>
  )
}
