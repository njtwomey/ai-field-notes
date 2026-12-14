import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, ResponsiveChart, useParams, useTokens, Choice } from 'omai-render/react'

const SIDES = [32, 64, 128, 256, 512, 1024]
const LOG_SIDES = SIDES.map(Math.log2)
const CHOICES = SIDES.map((s) => ({ value: s, label: String(s) }))

/** Sequential network evaluations to sample one s × s RGB image, per family member. */
const FAMILIES: { name: string; steps: (s: number) => number }[] = [
  { name: 'one colour channel per step (PixelRNN, PixelCNN)', steps: (s) => 3 * s * s },
  { name: 'one pixel per step (PixelCNN++)', steps: (s) => s * s },
  { name: 'one token per step, $f = 16$ (VQGAN + transformer)', steps: (s) => (s / 16) ** 2 },
  { name: '8 parallel rounds (MaskGIT)', steps: (s) => Math.min(8, (s / 16) ** 2) },
]

/**
 * The cost of sampling: an autoregressive model needs one sequential network evaluation per element of its sequence,
 * so the choice of element (colour value, pixel, token, round of parallel decoding) sets the count.
 */
export function SamplingCost() {
  const t = useTokens()
  const { values, set } = useParams({ side: 256 })
  const colours = useMemo(() => [t.tab0, t.tab1, t.tab2, t.tab3], [t])
  const curves = useMemo(
    () =>
      FAMILIES.map((f, i) => ({
        name: f.name,
        x: LOG_SIDES,
        y: SIDES.map((s) => Math.max(1, f.steps(s))),
        colour: colours[i] ?? t.fg,
      })),
    [colours, t],
  )
  const at = Math.log2(values.side)
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines(curves),
          points(
            curves.map((c, i) => ({
              x: [at],
              y: [Math.max(1, FAMILIES[i]?.steps(values.side) ?? 1)],
              colour: c.colour,
              size: 9,
            })),
          ),
        ],
        {
          figure: fig,
          x: {
            label: 'image side s (pixels)',
            limits: [4.8, 10.2],
            ticks: { interval: 1 },
            format: (v) => (Number.isInteger(v) ? String(2 ** v) : ''),
          },
          y: { label: 'sequential network evaluations', scale: 'log', limits: [1, 1e7] },
        },
      ),
    [curves, at, values.side],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Sequential steps to sample one image"
      caption="The number of network evaluations that must run one after another to sample one $s \times s$ colour image (log scale). A model over colour values takes three per pixel; a model over whole pixels one per pixel; a transformer over the tokens of a tokeniser that shrinks each side by 16 one per token; MaskGIT a fixed number of parallel rounds. Choose the side to read the counts. Training cost does not follow these lines: with masking, every model computes all its conditionals in one parallel pass."
      controls={
        <Choice
          label="image side $s$"
          value={values.side}
          options={CHOICES}
          onChange={(v) => set({ side: v })}
          width="auto"
        />
      }
      // Exact counts: formatNumber's four significant digits would print 65,536 as 65540.
      readouts={FAMILIES.map((f) => ({
        label: f.name,
        value: Math.max(1, f.steps(values.side)).toLocaleString('en-GB'),
      }))}
    >
      <ResponsiveChart aspect={720 / 280} build={build} />
    </FigureFrame>
  )
}
