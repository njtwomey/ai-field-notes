import palette from '@design/palette.json'
import { useCallback, useMemo } from 'react'
import { cartesian, heatmap, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggablePoints,
  FigureFrame,
  inBox,
  NumberField,
  ResponsiveChart,
  useParams,
  useTokens,
  Choice,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import {
  GRID,
  LIMIT,
  maskedAt,
  maskedField,
  pmiField,
  rotationPosterior,
  TOYS,
  type ToyName,
  toySamples,
  turn,
  uprightField,
} from '../_shared/pretext-gallery'

const BOX = inBox([-LIMIT, LIMIT], [-LIMIT, LIMIT])
const TOY_OPTIONS = [
  { value: 'blobs' as const, label: 'three blobs' },
  { value: 'ring' as const, label: 'eight-blob ring' },
]
const round2 = (v: number) => Math.round(v * 100) / 100
const AXES = {
  x: { label: '$x_1$', limits: [-LIMIT, LIMIT] as [number, number] },
  y: { label: '$x_2$', limits: [-LIMIT, LIMIT] as [number, number] },
}

/**
 * One anchor point, three pretext tasks on the same two-dimensional data, and the exact answer each task asks the
 * encoder for: a conditional density, a density ratio, a posterior over rotations.
 */
export function PretextGallery() {
  const t = useTokens()
  const { values, set } = useParams({ toy: 'blobs' as ToyName, sigma: 0.3, ax: 1.2, ay: -0.6 })
  const { toy: toyName, sigma, ax, ay } = values
  const toy = TOYS[toyName]
  const anchor: [number, number] = [ax, ay]

  const samples = useMemo(() => toySamples(toy, 240, 1), [toy])
  const masked = useMemo(() => maskedField(toy), [toy])
  const upright = useMemo(() => uprightField(toy), [toy])
  const pmi = useMemo(() => pmiField(toy, [ax, ay], sigma), [toy, ax, ay, sigma])
  const here = useMemo(() => maskedAt(toy, ax), [toy, ax])
  const posterior = useMemo(() => rotationPosterior(toy, [ax, ay]), [toy, ax, ay])
  const turned = useMemo(() => [1, 2, 3].map((k) => turn([ax, ay], k)), [ax, ay])
  const pmiHere =
    pmi[Math.round(((ay + LIMIT) / (2 * LIMIT)) * (GRID.length - 1))]?.[
      Math.round(((ax + LIMIT) / (2 * LIMIT)) * (GRID.length - 1))
    ]

  const diverging = useMemo(
    () => [...palette.diverging.negative, palette.diverging.midpoint[t.mode], ...palette.diverging.positive],
    [t.mode],
  )
  const cloud = useMemo(
    () =>
      points([
        {
          name: 'data',
          x: samples.map((p) => p[0]),
          y: samples.map((p) => p[1]),
          colour: t.muted,
          size: 3,
          opacity: 0.6,
        },
      ]),
    [samples, t],
  )

  const buildMasked = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          heatmap(masked.density, {
            x: GRID,
            y: GRID,
            ramp: palette.sequential,
            label: '$p(x_2 \\mid x_1)$',
            colourBar: false,
          }),
          cloud,
          lines([
            { name: '$E[x_2 \\mid x_1]$', x: GRID, y: masked.mean, colour: t.tab0, width: 2 },
            { name: '$x_1$ of the anchor', x: [ax, ax], y: [-LIMIT, LIMIT], colour: t.fg, dash: 'dashed', width: 1 },
          ]),
          points([{ name: 'prediction', x: [ax], y: [here.mean], colour: t.tab0, size: 9 }]),
        ],
        { figure: fig, title: 'masked: predict $x_2$ from $x_1$', aspect: 'equal', legend: false, ...AXES },
      ),
    [masked, cloud, ax, here, t],
  )

  const buildContrastive = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          heatmap(pmi, {
            x: GRID,
            y: GRID,
            ramp: diverging,
            centre: 0,
            range: [-3, 3],
            label: 'PMI (nats)',
            colourBar: false,
          }),
          cloud,
        ],
        { figure: fig, title: 'contrastive: where is the other view?', aspect: 'equal', legend: false, ...AXES },
      ),
    [pmi, cloud, diverging],
  )

  const buildRotation = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          heatmap(upright, {
            x: GRID,
            y: GRID,
            ramp: palette.sequential,
            range: [0, 1],
            label: 'P(not turned)',
            colourBar: false,
          }),
          cloud,
          points([
            {
              name: 'anchor turned by 90°, 180°, 270°',
              x: turned.map((p) => p[0]),
              y: turned.map((p) => p[1]),
              colour: t.fg,
              size: 7,
              symbol: 'emptyCircle',
              labels: ['90°', '180°', '270°'],
              labelOffset: [2, -2],
            },
          ]),
        ],
        { figure: fig, title: 'rotation: which way up?', aspect: 'equal', legend: false, ...AXES },
      ),
    [upright, cloud, turned, t],
  )

  const handle = (
    <DraggablePoints
      points={[anchor]}
      labels={['anchor']}
      colour={t.tab1}
      constrain={BOX}
      onChange={(p) => {
        const q = p[0]
        if (q) set({ ax: round2(q[0]), ay: round2(q[1]) })
      }}
    />
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="What three pretext tasks ask of the encoder"
      caption="Grey dots are samples from a known two-dimensional density; drag the orange anchor point in any panel. Masked prediction hides $x_2$ and asks for it given $x_1$: the best answer is the conditional density $p(x_2 \mid x_1)$ (shaded, each column a density) with its mean (blue curve), so the task asks where the data lie along $x_2$ for each $x_1$. Contrastive prediction makes two views of each point by Gaussian jitter of sd $\sigma$ and asks which candidate is the anchor's partner: the best critic scores a candidate by its pointwise mutual information with the anchor (red above zero, blue below), so the task asks to locate the anchor to within about the jitter. Rotation prediction turns each point by 0, 90, 180 or 270 degrees about the origin and asks which turn was applied: the shading is the posterior that a point was not turned, and the open circles are the anchor's three turned copies. On the eight-blob ring every turn maps the data onto itself, the posterior is 1/4 everywhere, and the rotation task teaches nothing."
      controls={
        <>
          <Choice label="data" value={toyName} options={TOY_OPTIONS} onChange={(v) => set({ toy: v })} />
          <NumberField
            label="view jitter sd $\sigma$"
            value={sigma}
            onChange={(v) => set({ sigma: v })}
            min={0.05}
            max={1.5}
            ladder={[0.1, 0.3, 0.6]}
          />
        </>
      }
      readouts={[
        { label: 'masked: $E[x_2 \\mid x_1]$ ± sd', value: `${formatNumber(here.mean)} ± ${formatNumber(here.sd)}` },
        {
          label: 'contrastive: PMI of a partner view at the anchor',
          value: pmiHere === undefined ? '…' : `${formatNumber(pmiHere)} nats`,
        },
        {
          label: 'rotation: P(0°), P(90°), P(180°), P(270°)',
          value: posterior.map((p) => p.toFixed(2)).join(', '),
        },
      ]}
    >
      <div className="grid gap-3 md:grid-cols-3">
        <ResponsiveChart className="min-w-0" square build={buildMasked} overlay={handle} />
        <ResponsiveChart className="min-w-0" square build={buildContrastive} overlay={handle} />
        <ResponsiveChart className="min-w-0" square build={buildRotation} overlay={handle} />
      </div>
    </FigureFrame>
  )
}
