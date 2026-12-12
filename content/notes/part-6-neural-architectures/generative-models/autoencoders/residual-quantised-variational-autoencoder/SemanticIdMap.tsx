import { useCallback, useMemo } from 'react'
import palette from '@design/palette.json'
import { cartesian, heatmap, lines, points, vectorField } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  ControlPanel,
  DraggablePoints,
  FigureFrame,
  inBox,
  NumberField,
  ResponsiveChart,
  Select,
  Toggle,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { keyFromPath } from 'omai-engine/random'
import { namedCloud } from '../_shared/data'
import { residualQuantiser, rqDecode, rqEncode } from '../_shared/residual-quantiser'

const N = 400
const SPAN = 3
const CELLS = 121
const GRID = Array.from({ length: CELLS }, (_, i) => -SPAN + (2 * SPAN * i) / (CELLS - 1))
const GRID_ROWS = GRID.flatMap((y) => GRID.map((x) => [x, y]))
const MAX_STAGES = 5

type DataKind = 'pinwheel' | 'moons' | 'gaussian'
const DATA_OPTIONS: { value: DataKind; label: string }[] = [
  { value: 'pinwheel', label: 'pinwheel (4 arms)' },
  { value: 'moons', label: 'two moons' },
  { value: 'gaussian', label: 'standard normal' },
]
const SIZES: { value: number; label: string }[] = [2, 3, 4].map((k) => ({ value: k, label: String(k) }))

/** Focus options for up to four codewords; a codeword the current K lacks counts as no focus. */
const FOCUS: { value: number; label: string }[] = [
  { value: -1, label: 'all' },
  ...Array.from({ length: 4 }, (_, j) => ({ value: j, label: j < 2 ? `codeword ${j}` : `codeword ${j} (K > ${j})` })),
]

/** Row i's code, D digits from a flat [n × D] array. */
const codeAt = (flat: ArrayLike<number>, i: number, D: number) =>
  Array.from({ length: D }, (_, d) => flat[i * D + d] ?? 0)

/** Whether a code lies in the focus: its first digit is f1 (or f1 < 0) and its second is f2 (or f2 < 0). */
const inFocus = (c: number[], f1: number, f2: number) =>
  (f1 < 0 || c[0] === f1) && (f2 < 0 || c.length < 2 || c[1] === f2)

const clampSpan = (v: number) => Math.round(Math.min(SPAN, Math.max(-SPAN, v)) * 100) / 100

/**
 * The partition of the plane by a residual quantiser's codes. Every point of the plane is encoded as the data would be,
 * and coloured by the digits of its code at the stages chosen, read as one base-K number, so that codes sharing a
 * prefix get nearby shades.
 */
export function SemanticIdMap() {
  const tokens = useTokens()
  const { values, set } = useParams({
    data: 'pinwheel' as DataKind,
    codewords: 2,
    levels: 4,
    use1: true as boolean,
    use2: true as boolean,
    use3: false as boolean,
    use4: false as boolean,
    use5: false as boolean,
    edges: 4,
    focus1: -1,
    focus2: -1,
    px: 1.2,
    py: 0.9,
    seed: 1,
  })
  const { data, codewords, levels, edges, px, py, seed } = values

  const x = useMemo(() => namedCloud(data, N, `rq-vae/ids/${data}`), [data])
  // The quantiser and the code of every grid cell, refitted only when the data, K, D or the seed change. Everything
  // below reads K and D from the fit.
  const fit = useMemo(() => {
    const rq = residualQuantiser(x, { levels, codewords, key: keyFromPath(0, 'rq-vae/ids/fit', seed) })
    return { rq, grid: rqEncode(rq, GRID_ROWS), data: rqEncode(rq, x), K: codewords, D: levels }
  }, [x, codewords, levels, seed])
  const { rq, grid, K, D } = fit
  const f1 = values.focus1 < K ? values.focus1 : -1
  const f2 = values.focus2 < K ? values.focus2 : -1
  const use = [values.use1, values.use2, values.use3, values.use4, values.use5].slice(0, D)

  const chosenKey = use.flatMap((on, d) => (on ? [d] : [])).join(',')
  const chosen = useMemo(() => (chosenKey ? chosenKey.split(',').map(Number) : []), [chosenKey])
  const classes = K ** chosen.length
  // The colour of each cell: the chosen digits of its code as one base-K number, most significant first. Cells outside
  // the focus are left empty (NaN is transparent).
  const colour = useMemo(() => {
    const value = (c: number[]) => chosen.reduce((v, d) => v * K + (c[d] ?? 0), 0)
    return GRID.map((_, r) =>
      GRID.map((_, col) => {
        const c = codeAt(grid, r * CELLS + col, D)
        return inFocus(c, f1, f2) && chosen.length > 0 ? value(c) : NaN
      }),
    )
  }, [grid, chosen, K, D, f1, f2])
  // The cell edges of the code prefixes down to `edges` stages, as one line broken by NaN between neighbouring grid
  // cells whose prefixes differ.
  const cellEdges = useMemo(() => {
    const depth = Math.min(edges, D)
    const ex: number[] = []
    const ey: number[] = []
    if (depth === 0) return { x: ex, y: ey }
    const label = (r: number, col: number) => {
      const c = codeAt(grid, r * CELLS + col, D)
      return inFocus(c, f1, f2) ? c.slice(0, depth).reduce((v, k) => v * K + k, 0) : -1
    }
    const h = (GRID[1] ?? 0) - (GRID[0] ?? 0)
    for (let r = 0; r < CELLS; r++)
      for (let col = 0; col < CELLS; col++) {
        const here = label(r, col)
        const gx = GRID[col] ?? 0
        const gy = GRID[r] ?? 0
        if (col + 1 < CELLS && here !== label(r, col + 1)) {
          ex.push(gx + h / 2, gx + h / 2, NaN)
          ey.push(gy - h / 2, gy + h / 2, NaN)
        }
        if (r + 1 < CELLS && here !== label(r + 1, col)) {
          ex.push(gx - h / 2, gx + h / 2, NaN)
          ey.push(gy + h / 2, gy + h / 2, NaN)
        }
      }
    return { x: ex, y: ey }
  }, [grid, edges, K, D, f1, f2])

  const shown = useMemo(() => {
    const on = { x: [] as number[], y: [] as number[] }
    const off = { x: [] as number[], y: [] as number[] }
    x.forEach((p, i) => {
      const into = inFocus(codeAt(fit.data, i, D), f1, f2) ? on : off
      into.x.push(p[0] ?? 0)
      into.y.push(p[1] ?? 0)
    })
    return { on, off }
  }, [x, fit, f1, f2, D])

  // The probe's code and its partial sums: the reconstruction after each stage, drawn as one arrow per codeword.
  const probe = useMemo(() => {
    const c = rqEncode(rq, [[px, py]])
    const sums = Array.from({ length: D }, (_, d) => rqDecode(rq, c, d + 1)[0] ?? [0, 0])
    const arrows = sums.map((s, d) => ({
      from: (d === 0 ? [0, 0] : [sums[d - 1]?.[0] ?? 0, sums[d - 1]?.[1] ?? 0]) as [number, number],
      to: [s[0] ?? 0, s[1] ?? 0] as [number, number],
    }))
    const errors = sums.map((s) => ((s[0] ?? 0) - px) ** 2 + ((s[1] ?? 0) - py) ** 2)
    const shares = Array.from({ length: D }, (_, d) => {
      let n = 0
      for (let i = 0; i < N; i++) {
        let same = true
        for (let j = 0; j <= d && same; j++) same = fit.data[i * D + j] === c[j]
        if (same) n++
      }
      return n
    })
    return { code: Array.from(c), arrows, errors, shares }
  }, [rq, px, py, D, fit])
  const id = `(${probe.code.join(', ')})`

  // One stage on: each codeword its own palette colour. Several: one sequential hue, starting one step below the first
  // ID so that ID 0 is not drawn white.
  const ramp = useMemo(
    () =>
      chosen.length === 1
        ? Array.from(
            { length: Math.max(2, K) },
            (_, j) => [tokens.tab0, tokens.tab1, tokens.tab2, tokens.tab3][j % 4] ?? tokens.fg,
          )
        : [...palette.sequential],
    [chosen, K, tokens],
  )

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          ...(chosen.length > 0
            ? [
                heatmap(colour, {
                  x: GRID,
                  y: GRID,
                  smooth: 'cells',
                  ramp,
                  range: chosen.length === 1 ? [0, Math.max(1, K - 1)] : [-1, classes - 1],
                  colourBar: false,
                  opacity: 0.55,
                  label: 'chosen digits as a number',
                }),
              ]
            : []),
          lines([{ name: 'cell edges', ...cellEdges, colour: tokens.fg, width: 1.2 }]),
          points([{ name: 'data outside the focus', ...shown.off, colour: tokens.muted, size: 2, opacity: 0.4 }]),
          points([{ name: 'data', ...shown.on, colour: tokens.muted, size: 4 }]),
          vectorField(
            probe.arrows.map((a) => ({ ...a, magnitude: 1 })),
            { colour: tokens.fg, head: 8, width: 2 },
          ),
          points([
            {
              x: probe.arrows.map((a) => (a.from[0] + a.to[0]) / 2),
              y: probe.arrows.map((a) => (a.from[1] + a.to[1]) / 2),
              labels: probe.arrows.map((_, d) => `stage ${d + 1}`),
              symbol: 'none',
              labelColour: tokens.fg,
            },
          ]),
        ],
        {
          figure: fig,
          aspect: 'equal',
          x: { label: 'x₁', limits: [-SPAN, SPAN] },
          y: { label: 'x₂', limits: [-SPAN, SPAN] },
        },
      ),
    [chosen, colour, ramp, K, classes, cellEdges, shown, probe, tokens],
  )

  const toggles = (['use1', 'use2', 'use3', 'use4', 'use5'] as const).slice(0, D)

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Semantic IDs as a map"
      caption={`Residual quantisation of ${N} points (grey), with D stages of K codewords each, fitted by k-means stage by stage. Every point of the plane is encoded as a data point would be, so its code (its semantic ID) is a tuple of D digits from 0 to K − 1; with K = 2 the IDs are bit strings. The shading reads the digits at the stages switched on as one base-K number, most significant first: with one stage on, each codeword gets its own colour; with several, IDs that share their leading digits get nearby shades. The ink lines are the cell edges of the code prefixes down to the stage chosen. Colour by stage 1 alone to see the coarse cells. Colour by stage 2 alone to see the same correction repeat inside every stage-1 cell, because stage 2 quantises the residual whatever stage 1 chose. Focus on one stage-1 codeword, and then one stage-2 codeword, to see how the next stage splits that branch; points outside the focus are drawn faint and the cells outside it are left blank. Drag the probe: the arrows from the origin are its chosen codewords, one per stage, and they end at its reconstruction.`}
      controls={
        <div className="flex w-full flex-col gap-3">
          <ControlPanel columns={4} collapsible={false}>
            <Select label="data" value={data} options={DATA_OPTIONS} onChange={(v) => set({ data: v })} />
            <Select
              label="codewords per stage K"
              value={codewords}
              options={SIZES}
              onChange={(v) => set({ codewords: v })}
            />
            <NumberField
              label="stages D"
              value={levels}
              onChange={(v) => set({ levels: v })}
              min={1}
              max={MAX_STAGES}
              integer
            />
            <NumberField
              label="cell edges down to stage"
              value={edges}
              onChange={(v) => set({ edges: v })}
              min={0}
              max={MAX_STAGES}
              integer
            />
            <Select
              label="focus: stage-1 codeword"
              value={values.focus1}
              options={FOCUS}
              onChange={(v) => set({ focus1: v })}
            />
            <Select
              label="focus: stage-2 codeword"
              value={values.focus2}
              options={FOCUS}
              onChange={(v) => set({ focus2: v })}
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
          </ControlPanel>
          <div className="flex flex-wrap gap-3">
            {toggles.map((k, d) => (
              <Toggle key={k} label={`colour by stage ${d + 1}`} value={values[k]} onChange={(v) => set({ [k]: v })} />
            ))}
          </div>
        </div>
      }
      readouts={[
        { label: "probe's semantic ID", value: id },
        { label: "probe's error after each stage", value: probe.errors.map((e) => formatNumber(e)).join(', ') },
        { label: 'data points sharing its prefix of length 1, 2, …', value: probe.shares.join(', ') },
        { label: 'colours in use', value: chosen.length === 0 ? 'none' : `${classes}` },
      ]}
    >
      <div className="mx-auto w-full max-w-2xl">
        <ResponsiveChart
          square
          build={build}
          overlay={
            <DraggablePoints
              points={[[px, py]]}
              labels={[`probe ${id}`]}
              colour={tokens.fg}
              constrain={inBox([-SPAN, SPAN], [-SPAN, SPAN])}
              onChange={(pts) => {
                const p = pts[0]
                if (p) set({ px: clampSpan(p[0]), py: clampSpan(p[1]) })
              }}
            />
          }
        />
      </div>
    </FigureFrame>
  )
}
