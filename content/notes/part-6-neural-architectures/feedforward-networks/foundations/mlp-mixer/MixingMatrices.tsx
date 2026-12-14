import { useCallback, useMemo } from 'react'
import palette from '@design/palette.json'
import { cartesian, heatmap, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  chain,
  DraggablePoints,
  FigureFrame,
  inBox,
  NumberField,
  onGrid,
  ResponsiveChart,
  useColourMode,
  useParams,
  useTokens,
  Choice,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { Generator, keyFromPath } from 'omai-engine/random'
import { toArray, toFlat } from 'omai-engine/tensor'
import { convolutionMatrix, shiftError, tokenMixingMatrix } from '../_shared/mlp-mixer'

type KernelKind = 'blur' | 'edge' | 'random'
const KERNELS: { value: KernelKind; label: string }[] = [
  { value: 'blur', label: 'blur' },
  { value: 'edge', label: 'edge (Laplacian)' },
  { value: 'random', label: 'random' },
]

function kernelOf(kind: KernelKind, seed: number): number[][] {
  if (kind === 'blur') return [0, 1, 2].map(() => [1 / 9, 1 / 9, 1 / 9])
  if (kind === 'edge')
    return [
      [0, 1, 0],
      [1, -4, 1],
      [0, 1, 0],
    ]
  return toArray(new Generator(keyFromPath(seed, 81)).normal([3, 3])) as number[][]
}

/** Rows of a matrix in display order: heatmap row 0 is drawn at the bottom, so the first row goes last. */
const flipRows = (m: number[][]) => [...m].reverse()

/**
 * The patch-by-patch matrices of a 3 × 3 convolution and of a dense token-mixing layer on a grid of patches, and the
 * row of each for one query patch drawn on the grid.
 */
export function MixingMatrices() {
  const tk = useTokens()
  const mode = useColourMode()
  const { values, set } = useParams({ side: 4, kernel: 'edge' as KernelKind, seed: 0, qx: 1, qy: 1 })
  const { side, kernel, seed } = values
  const S = side * side
  const qx = Math.min(side - 1, values.qx)
  const qy = Math.min(side - 1, values.qy)
  const query = qy * side + qx

  const m = useMemo(() => {
    const conv = convolutionMatrix(side, kernelOf(kernel, seed))
    const mix = tokenMixingMatrix(side, keyFromPath(seed, 82))
    const image = toFlat(new Generator(keyFromPath(seed, 83)).normal([S]))
    return {
      conv,
      mix,
      convError: shiftError(conv, side, image, 1, 0),
      mixError: shiftError(mix, side, image, 1, 0),
      top: Math.max(...conv.flat().map(Math.abs), ...mix.flat().map(Math.abs)),
    }
  }, [side, kernel, seed, S])

  const ramp = useMemo(
    () => [...palette.diverging.negative, palette.diverging.midpoint[mode], ...palette.diverging.positive],
    [mode],
  )
  const idx = useMemo(() => Array.from({ length: S }, (_, i) => i), [S])
  const cells = useMemo(() => Array.from({ length: side }, (_, i) => i), [side])

  const matrixChart = useCallback(
    (matrix: number[][], label: string) => (fig: Figure) =>
      cartesian(
        [
          heatmap(flipRows(matrix), {
            x: idx,
            y: idx,
            smooth: 'cells',
            ramp,
            centre: 0,
            range: [-m.top, m.top],
            label: 'weight',
            colourBar: false,
          }),
          lines([
            {
              name: 'query row',
              x: [-0.5, S - 0.5, S - 0.5, -0.5, -0.5],
              y: [
                S - 1 - query - 0.5,
                S - 1 - query - 0.5,
                S - 1 - query + 0.5,
                S - 1 - query + 0.5,
                S - 1 - query - 0.5,
              ],
              colour: tk.fg,
              width: 1.5,
            },
          ]),
        ],
        {
          figure: fig,
          aspect: 'equal',
          title: label,
          x: { label: 'input patch $j$', limits: [-0.5, S - 0.5] },
          y: {
            label: 'output patch $i$',
            limits: [-0.5, S - 0.5],
            format: (v: number) => (Number.isInteger(v) ? String(S - 1 - v) : ''),
          },
        },
      ),
    [idx, ramp, m.top, S, query, tk],
  )
  const buildConvMatrix = useMemo(() => matrixChart(m.conv, 'convolution'), [matrixChart, m.conv])
  const buildMixMatrix = useMemo(() => matrixChart(m.mix, 'token mixing'), [matrixChart, m.mix])

  const rowChart = useCallback(
    (matrix: number[][], label: string) => (fig: Figure) => {
      const row = matrix[query]
      const grid = cells.map((r) => cells.map((c) => row[r * side + c]))
      return cartesian(
        [
          heatmap(flipRows(grid), {
            x: cells,
            y: cells,
            smooth: 'cells',
            ramp,
            centre: 0,
            range: [-m.top, m.top],
            label: 'weight on each input patch',
          }),
          points([
            {
              name: 'query patch',
              x: [qx],
              y: [side - 1 - qy],
              colour: tk.fg,
              symbol: 'none',
              labels: ['query'],
              labelPosition: 'top' as const,
            },
          ]),
        ],
        {
          figure: fig,
          aspect: 'equal',
          title: label,
          x: { label: 'patch column', limits: [-0.5, side - 0.5] },
          y: {
            label: 'patch row',
            limits: [-0.5, side - 0.5],
            format: (v: number) => (Number.isInteger(v) ? String(side - 1 - v) : ''),
          },
        },
      )
    },
    [cells, ramp, m.top, query, qx, qy, side, tk],
  )
  const buildConvRow = useMemo(() => rowChart(m.conv, 'what the query patch reads: convolution'), [rowChart, m.conv])
  const buildMixRow = useMemo(() => rowChart(m.mix, 'what the query patch reads: token mixing'), [rowChart, m.mix])

  const handle = (
    <DraggablePoints
      points={[[qx, side - 1 - qy]]}
      constrain={chain(inBox([0, side - 1], [0, side - 1]), onGrid(1))}
      onChange={(pts) => {
        const p = pts[0]
        if (p) set({ qx: Math.round(p[0]), qy: side - 1 - Math.round(p[1]) })
      }}
      colour={tk.tab2}
      labels={['query patch']}
    />
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Mixing patches: a convolution against a token-mixing layer"
      caption="An image cut into a side × side grid of patches has $S = \text{side}^2$ patches. Top: the $S \times S$ matrix that maps the patches of one channel to new values, for a 3 × 3 convolution with circular padding (left) and for a dense token-mixing layer as initialised (right); red is positive, blue negative. Bottom: the row of each matrix for one query patch, drawn on the patch grid. Drag the green point to choose the query patch. The convolution's row is the same 3 × 3 stencil around every patch, so its matrix is banded and has 9 free numbers. The token-mixing row covers the whole grid and differs for every patch, so the layer has $S^2$ free numbers and no notion of neighbours."
      controls={
        <>
          <NumberField
            label="patches per side"
            value={side}
            onChange={(v) => set({ side: v })}
            min={3}
            max={8}
            step={1}
            integer
          />
          <Choice label="convolution kernel" value={kernel} options={KERNELS} onChange={(v) => set({ kernel: v })} />
          <NumberField label="seed" value={seed} onChange={(v) => set({ seed: v })} min={0} max={99} step={1} integer />
        </>
      }
      readouts={[
        { label: 'patches $S$', value: String(S) },
        { label: 'free weights: convolution / token mixing', value: '9 / ' + S * S },
        {
          label: 'shift by one patch, $|M \\,\\mathrm{shift}(x) - \\mathrm{shift}(M x)|$: convolution / token mixing',
          value: formatNumber(m.convError) + ' / ' + formatNumber(m.mixError),
        },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" square build={buildConvMatrix} />
        <ResponsiveChart className="min-w-0" square build={buildMixMatrix} />
        <ResponsiveChart className="min-w-0" square build={buildConvRow} overlay={handle} />
        <ResponsiveChart className="min-w-0" square build={buildMixRow} overlay={handle} />
      </div>
    </FigureFrame>
  )
}
