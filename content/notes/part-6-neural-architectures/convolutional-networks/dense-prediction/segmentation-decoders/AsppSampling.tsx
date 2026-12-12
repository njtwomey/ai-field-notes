import { useCallback, useMemo } from 'react'
import { receptiveField } from 'omai-engine/nn'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  Choice,
  ControlPanel,
  DraggablePoints,
  FigureFrame,
  inBox,
  NumberField,
  ResponsiveChart,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber, type Tokens } from 'omai-render/theme'
import { dilatedTapCoverage } from '../_shared/detection'
import { ReadoutGroups } from '../_shared/ReadoutGroups'

/** Input side in pixels (DeepLab's 513 × 513 crops). */
const SIDE = 513
const PANEL = 340
const STRIDES: { value: 16 | 8; label: string }[] = [
  { value: 16, label: '16' },
  { value: 8, label: '8' },
]

/** The outline of a square as one closed curve. */
const square = (x0: number, y0: number, x1: number, y1: number) => ({
  x: [x0, x1, x1, x0, x0],
  y: [y0, y0, y1, y1, y0],
})
const slot = (t: Tokens, k: number) => [t.tab0, t.tab1, t.tab2][k] ?? t.fg
const KEEP = inBox([0, SIDE - 1], [0, SIDE - 1])

/**
 * The taps of ASPP's three 3 × 3 atrous branches at one position of the feature map, drawn in input pixels, with the
 * share of map positions whose taps all land inside the map as the rate grows.
 */
export function AsppSampling() {
  const t = useTokens()
  const { values, set } = useParams({ outputStride: 16 as 16 | 8, a: 6, b: 12, c: 18, x: 256, y: 256 })
  const s = values.outputStride
  const n = Math.floor((SIDE - 1) / s) + 1
  const { a, b, c } = values

  // The feature-map cell under the handle, and each branch's nine taps in input pixels.
  const ci = Math.min(n - 1, Math.round(values.x / s))
  const cj = Math.min(n - 1, Math.round(values.y / s))
  const branches = useMemo(
    () =>
      [a, b, c].map((r) => {
        const inside: { x: number[]; y: number[] } = { x: [], y: [] }
        const outside: { x: number[]; y: number[] } = { x: [], y: [] }
        for (const du of [-1, 0, 1])
          for (const dv of [-1, 0, 1]) {
            const i = ci + du * r
            const j = cj + dv * r
            const target = i >= 0 && i < n && j >= 0 && j < n ? inside : outside
            target.x.push(i * s)
            target.y.push(j * s)
          }
        const span = receptiveField([
          { kernel: s, stride: s },
          { kernel: 3, dilation: r },
        ]).at(-1)!.size[0]
        return { r, inside, outside, span }
      }),
    [a, b, c, ci, cj, n, s],
  )

  // Share of positions with 9, 4 and 1 taps inside, for every rate from 1 to n.
  const sweep = useMemo(() => {
    const r = Array.from({ length: n }, (_, i) => i + 1)
    const shares = r.map((d) => dilatedTapCoverage(n, 3, d))
    return { r, nine: shares.map((v) => v[9]), four: shares.map((v) => v[4]), one: shares.map((v) => v[1]) }
  }, [n])
  const nineAt = useCallback((r: number) => (r <= n ? sweep.nine[r - 1] : 0), [n, sweep])

  const mapOutline = useMemo(() => square(-s / 2, -s / 2, (n - 0.5) * s, (n - 0.5) * s), [n, s])
  const buildTaps = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([{ name: 'input and feature map', ...mapOutline, colour: t.muted, width: 1.5 }]),
          points(
            branches
              .map((br, k) => ({
                name: `rate ${br.r}, on padding`,
                ...br.outside,
                colour: slot(t, k),
                size: 7,
                opacity: 0.35,
              }))
              .filter((p) => p.x.length > 0),
          ),
          points(
            branches.map((br, k) => ({ name: `rate ${br.r}, inside`, ...br.inside, colour: slot(t, k), size: 9 })),
          ),
        ],
        {
          figure: fig,
          aspect: 'equal',
          x: { label: 'input column (pixels)', limits: [-400, 912] },
          y: { label: 'input row (pixels)', limits: [-400, 912], inverse: true },
        },
      ),
    [branches, mapOutline, t],
  )
  const buildSweep = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'all 9 taps inside', x: sweep.r, y: sweep.nine, colour: t.fg },
            { name: '4 taps inside', x: sweep.r, y: sweep.four, colour: t.muted },
            { name: '1 tap inside', x: sweep.r, y: sweep.one, colour: t.muted, dash: 'dashed' },
          ]),
          points(
            branches.map((br, k) => ({
              name: `rate ${br.r}`,
              x: [br.r],
              y: [nineAt(br.r)],
              colour: slot(t, k),
              size: 9,
            })),
          ),
        ],
        {
          figure: fig,
          x: { label: 'atrous rate', limits: [0, 66] },
          y: { label: 'share of map positions', limits: [0, 1] },
        },
      ),
    [branches, nineAt, sweep, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Atrous spatial pyramid pooling on a finite map"
      controls={
        <div className="flex w-full flex-col gap-3">
          <Choice
            label="output stride"
            value={values.outputStride}
            options={STRIDES}
            onChange={(v) => set({ outputStride: v })}
          />
          <ControlPanel title="atrous rates" columns={3} collapsible={false}>
            <NumberField label="branch 1" value={a} onChange={(v) => set({ a: v })} min={1} max={48} step={1} integer />
            <NumberField label="branch 2" value={b} onChange={(v) => set({ b: v })} min={1} max={48} step={1} integer />
            <NumberField label="branch 3" value={c} onChange={(v) => set({ c: v })} min={1} max={48} step={1} integer />
          </ControlPanel>
        </div>
      }
      caption="Left: a 513 × 513 input (outlined) and its feature map at the chosen output stride, 33 × 33 cells at stride 16 or 65 × 65 at stride 8. Drag the ink point to pick a cell; each ASPP branch is a 3 × 3 convolution whose taps sit a rate of cells apart, drawn in its colour where they land on the map and faded where they land on zero padding. Right: the share of map positions at which all nine taps (ink), only four, or only one land inside the map, for every rate. At stride 16, rate 18 never has all nine taps inside: its 3 × 3 kernel acts as a 2 × 2 or smaller filter everywhere, which is why ASPP adds a global-pooling branch. Halving the stride to 8 and doubling the rates keeps the spans in pixels and the shares about the same."
    >
      <div className="flex flex-col gap-3">
        <div className="grid grid-cols-1 gap-4 md:grid-cols-[3fr_2fr]">
          <ResponsiveChart
            className="min-w-0"
            aspect={432 / PANEL}
            narrowAspect={1}
            build={buildTaps}
            overlay={
              <DraggablePoints
                points={[[values.x, values.y]]}
                labels={['cell']}
                colour={t.fg}
                constrain={KEEP}
                onChange={(pts) => {
                  const p = pts[0]
                  if (p) set({ x: Math.round(p[0]), y: Math.round(p[1]) })
                }}
              />
            }
          />
          <ResponsiveChart className="min-w-0" aspect={288 / PANEL} narrowAspect={720 / PANEL} build={buildSweep} />
        </div>
        <ReadoutGroups
          groups={[
            {
              title: 'at the chosen cell',
              items: [
                { label: 'feature map', value: `${n} × ${n} cells; cell (${ci}, ${cj})` },
                ...branches.map((br, k) => ({
                  label: `branch ${k + 1}, rate ${br.r}`,
                  value: `${br.inside.x.length} of 9 taps inside`,
                })),
              ],
            },
            {
              title: 'over the whole map',
              items: branches.map((br) => ({
                label: `rate ${br.r}`,
                value: `all 9 taps inside at ${formatNumber(nineAt(br.r))} of positions; spans ${br.span} pixels`,
              })),
            },
          ]}
        />
      </div>
    </FigureFrame>
  )
}
