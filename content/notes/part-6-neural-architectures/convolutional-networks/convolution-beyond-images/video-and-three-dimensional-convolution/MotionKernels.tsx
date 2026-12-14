import { useCallback, useMemo } from 'react'
import palette from '@design/palette.json'
import { cartesian, heatmap, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  useParams,
  useTokens,
  Select,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { conv3d } from 'omai-engine/nn'
import { fromStorage, toArray } from 'omai-engine/tensor'

/** Frames, rows and columns of the clip. */
const T = 10
const H = 16
const W = 24
/** The row whose space-time slice is drawn. */
const ROW = 8
const SPEEDS = [-2, -1, 0, 1, 2]

type Kernel = 'edge' | 'inflated' | 'difference' | 'tuned'
const KERNELS: { value: Kernel; label: string }[] = [
  { value: 'edge', label: '2-D edge on one frame ($k_t = 1$)' },
  { value: 'inflated', label: 'inflated edge: the 2-D edge ÷ 3 on 3 frames' },
  { value: 'difference', label: 'temporal difference: next frame − previous' },
  { value: 'tuned', label: 'space-time diagonal: tuned to +1 pixel per frame' },
]

/**
 * A 3 × 3 × 3 kernel, indexed [frame τ][row r][column c]. The layer cross-correlates, so output frame t reads input
 * frames t, t + 1, t + 2 and output pixel (i, j) reads rows i − 1 … i + 1 and columns j − 1 … j + 1.
 */
function kernel(kind: Kernel): number[][][] {
  const edge = [1, 0, -1]
  return [0, 1, 2].map((tau) =>
    [0, 1, 2].map(() =>
      [0, 1, 2].map((c) => {
        switch (kind) {
          case 'edge':
            return tau === 1 ? edge[c] : 0
          case 'inflated':
            return edge[c] / 3
          case 'difference':
            return tau === 2 ? 1 / 9 : tau === 0 ? -1 / 9 : 0
          default:
            // tuned: a column moving one step per frame, mean removed
            return ((c === tau ? 1 : 0) - 1 / 3) / 9
        }
      }),
    ),
  )
}

/** A bright vertical bar two pixels wide whose left edge is at column 11 + v(t − 5) in frame t. */
function clip(v: number): Float64Array {
  const x = new Float64Array(T * H * W)
  for (let t = 0; t < T; t++) {
    const left = 11 + v * (t - 5)
    for (let i = 0; i < H; i++) {
      for (const j of [left, left + 1]) if (j >= 0 && j < W) x[(t * H + i) * W + j] = 1
    }
  }
  return x
}

/** The 3-D convolution of the clip, valid in time (T − 2 output frames) and same-padded in space. */
function respond(v: number, kind: Kernel): number[][][] {
  const x = fromStorage(clip(v), [1, 1, T, H, W], 'float64')
  const w = fromStorage(Float64Array.from(kernel(kind).flat(2)), [1, 1, 3, 3, 3], 'float64')
  const y = conv3d(x, w, { padding: [0, 1, 1] })
  return (toArray(y) as number[][][][][])[0][0]
}

const COLS = Array.from({ length: W }, (_, j) => j)
const ROWS = Array.from({ length: H }, (_, i) => i)
const IN_TIMES = Array.from({ length: T }, (_, t) => t)
// Output frame t' reads input frames t', t' + 1, t' + 2, so it is drawn at the middle one.
const OUT_TIMES = Array.from({ length: T - 2 }, (_, t) => t + 1)
const COL_X = { label: 'column', limits: [-0.5, W - 0.5] as [number, number] }
const FRAME_AXES = {
  x: COL_X,
  y: { label: 'row', limits: [-0.5, H - 0.5] as [number, number], ticks: { interval: 1 } },
}
const FRAME_Y = { label: 'frame', limits: [-0.5, T - 0.5] as [number, number], ticks: { interval: 1 } }

const energy = (y: number[][][]) => y.flat(2).reduce((a, v) => a + v * v, 0)

/**
 * A bar moving across a short clip, filtered by four 3-D kernels. A kernel whose taps lie along a slanted line in space
 * and time responds to motion at the matching speed; a kernel that is the same on every frame does not see motion.
 */
export function MotionKernels() {
  const tk = useTokens()
  const { values, set } = useParams({ kernel: 'tuned' as Kernel, speed: 1, frame: 5 })
  const { kernel: kind, speed, frame } = values

  const input = useMemo(() => {
    const x = clip(speed)
    return Array.from({ length: T }, (_, t) =>
      Array.from({ length: H }, (_, i) => Array.from(x.subarray((t * H + i) * W, (t * H + i + 1) * W))),
    )
  }, [speed])
  const output = useMemo(() => respond(speed, kind), [speed, kind])
  const tuning = useMemo(() => SPEEDS.map((v) => energy(respond(v, kind))), [kind])
  const outFrame = output[frame - 1]

  const ramp = useMemo(
    () => ({
      sequential: palette.sequential,
      diverging: [...palette.diverging.negative, palette.diverging.midpoint[tk.mode], ...palette.diverging.positive],
    }),
    [tk.mode],
  )
  /** A diverging heatmap of a response, symmetric about zero. */
  const response = useCallback(
    (z: number[][], y: number[]) => {
      const s = Math.max(1e-12, ...z.flat().map(Math.abs))
      return heatmap(z, {
        x: COLS,
        y,
        smooth: 'cells',
        ramp: ramp.diverging,
        centre: 0,
        range: [-s, s],
        label: 'response',
      })
    },
    [ramp],
  )
  const brightness = useCallback(
    (z: number[][], y: number[]) =>
      heatmap(z, {
        x: COLS,
        y,
        smooth: 'cells',
        ramp: ramp.sequential,
        range: [0, 1],
        colourBar: false,
        label: 'brightness',
      }),
    [ramp],
  )

  const buildInputFrame = useCallback(
    (fig: Figure) =>
      cartesian([brightness(input[frame], ROWS)], {
        figure: fig,
        aspect: 'equal',
        title: `input, frame ${frame}`,
        ...FRAME_AXES,
      }),
    [brightness, input, frame],
  )
  const buildOutputFrame = useCallback(
    (fig: Figure) =>
      cartesian([response(outFrame, ROWS)], {
        figure: fig,
        aspect: 'equal',
        title: `output, frame ${frame}`,
        ...FRAME_AXES,
      }),
    [response, outFrame, frame],
  )
  const buildInputSlice = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          brightness(
            input.map((f) => f[ROW]),
            IN_TIMES,
          ),
        ],
        {
          figure: fig,
          title: 'input, row 8 in every frame',
          x: COL_X,
          y: FRAME_Y,
        },
      ),
    [brightness, input],
  )
  const buildOutputSlice = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          response(
            output.map((f) => f[ROW]),
            OUT_TIMES,
          ),
          lines([{ x: COL_X.limits, y: [frame, frame], colour: tk.fg, dash: 'dashed', width: 1 }]),
          points([
            { x: [COL_X.limits[1]], y: [frame], symbol: 'none', labels: ['frame shown'], labelPosition: 'left' },
          ]),
        ],
        { figure: fig, title: 'output, row 8 in every frame', x: COL_X, y: FRAME_Y },
      ),
    [response, output, frame, tk],
  )
  const buildTuning = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([{ name: 'response energy', x: SPEEDS, y: tuning, colour: tk.tab0, markers: true }]),
          points([{ name: 'this speed', x: [speed], y: [energy(output)], colour: tk.fg, symbol: 'diamond', size: 9 }]),
        ],
        {
          figure: fig,
          x: { label: 'bar speed $v$ (pixels per frame)', limits: [-2.5, 2.5], ticks: { interval: 1 } },
          y: { label: 'response energy $\\sum y^2$', limits: [0, Math.max(1e-9, ...tuning) * 1.1] },
        },
      ),
    [tk, tuning, speed, output],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Motion is orientation in space and time"
      controls={
        <>
          <Select label="kernel" value={kind} options={KERNELS} onChange={(v) => set({ kernel: v })} />
          <NumberField
            label="bar speed $v$ (pixels per frame)"
            value={speed}
            onChange={(v) => set({ speed: v })}
            min={-2}
            max={2}
            step={1}
            integer
          />
        </>
      }
      caption="A bright bar two pixels wide crosses a clip of 10 frames of 16 × 24 pixels at $v$ pixels per frame. Top: one frame of the clip and the same frame of the output of a 3 × 3 × 3 convolution, which cross-correlates the clip with the kernel over frames, rows and columns (valid in time, so frames 1 to 8 have outputs). Middle: the space-time slice through row 8, one row of pixels per frame, where a moving bar is a slanted stripe; drag the frame line on the left slice to choose the frame shown at the top. Bottom: the energy of the whole output for every speed. The 2-D edge kernel responds to the bar's two edges with the same energy at every speed: one frame carries no motion. Its inflated copy gives the same output on a still clip and averages the bar over three frames when it moves, so its energy falls to a third at 1 pixel per frame and a ninth at 2. The temporal difference gives nothing on a still clip and grows with speed in either direction. The space-time diagonal kernel, whose taps follow a line moving one column per frame, gives nothing on a still clip and responds more than three times as strongly at $v = +1$ as at $v = -1$: it detects direction. At 2 pixels per frame it responds equally to both directions, because three frames are too few to tell fast motions apart."
      readouts={[
        { label: 'response energy at this speed', value: formatNumber(energy(output)) },
        { label: 'at $v = 0$', value: formatNumber(tuning[2]) },
        { label: 'at $v = +1$ and $v = -1$', value: `${formatNumber(tuning[3])} and ${formatNumber(tuning[1])}` },
        { label: 'weights', value: '3 × 3 × 3 = 27' },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" aspect={720 / 190} narrowAspect={350 / 190} build={buildInputFrame} />
        <ResponsiveChart className="min-w-0" aspect={720 / 190} narrowAspect={350 / 190} build={buildOutputFrame} />
      </div>
      <div className="mt-3 grid gap-4 md:grid-cols-2">
        <ResponsiveChart
          className="min-w-0"
          aspect={720 / 190}
          narrowAspect={350 / 190}
          build={buildInputSlice}
          overlay={
            <DraggableLine
              axis="y"
              value={frame}
              onChange={(y) => set({ frame: Math.min(T - 2, Math.max(1, Math.round(y))) })}
              min={1}
              max={T - 2}
              step={1}
              label="frame shown"
              colour={tk.tab1}
            />
          }
        />
        <ResponsiveChart className="min-w-0" aspect={720 / 190} narrowAspect={350 / 190} build={buildOutputSlice} />
      </div>
      <div className="mt-3">
        <ResponsiveChart aspect={720 / 170} build={buildTuning} />
      </div>
    </FigureFrame>
  )
}
