import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggablePoints,
  FigureFrame,
  NumberField,
  onCircle,
  ResponsiveChart,
  useParams,
  useTokens,
  Choice,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { corrcoef, kurtosis } from 'omai-engine/stats'
import { toArray } from 'omai-engine/tensor'
import {
  applyMap,
  type Cloud,
  drawLatents,
  type LatentMap,
  type LatentPrior,
  levelLines,
  preservesPrior,
} from '../_shared/latent-symmetries'

const SAMPLES = 800
const LEVELS = [-1, 0, 1]
const CIRCLE: Cloud = {
  x: Array.from({ length: 121 }, (_, i) => Math.cos((2 * Math.PI * i) / 120)),
  y: Array.from({ length: 121 }, (_, i) => Math.sin((2 * Math.PI * i) / 120)),
}

const PRIORS: { value: LatentPrior; label: string }[] = [
  { value: 'gaussian', label: 'Gaussian' },
  { value: 'uniform', label: 'uniform' },
]
const MAPS: { value: LatentMap; label: string }[] = [
  { value: 'rotation', label: 'rotation' },
  { value: 'twist', label: 'radial twist' },
]

/** Split a cloud by the sign of the true first latent, so both panels colour each point by its original half. */
function halves(cloud: Cloud, sign: readonly number[]): [Cloud, Cloud] {
  const pick = (want: boolean): Cloud => ({
    x: cloud.x.filter((_, i) => sign[i] < 0 === want),
    y: cloud.y.filter((_, i) => sign[i] < 0 === want),
  })
  return [pick(true), pick(false)]
}

/**
 * Two latent spaces that explain the same data. Left: draws of a factorised latent z with the level lines z1 = -1, 0, 1.
 * Right: the same draws after a map h, with the images of those lines. When h preserves the latent distribution, the
 * decoder g composed with the inverse of h generates exactly the same data from h(z) as g does from z.
 */
export function LatentTwist() {
  const t = useTokens()
  const { values, set } = useParams({
    prior: 'gaussian' as LatentPrior,
    map: 'twist' as LatentMap,
    angle: 0.8,
    seed: 1,
  })
  const { prior, map, angle, seed } = values

  const z = useMemo(() => drawLatents(prior, SAMPLES, seed), [prior, seed])
  const h = useMemo(() => applyMap(z, prior, map, angle), [z, prior, map, angle])
  const level = useMemo(() => levelLines(prior, LEVELS), [prior])
  const mapped = useMemo(() => level.map((l) => applyMap(l, prior, map, angle)), [level, prior, map, angle])
  const stats = useMemo(() => {
    const c = toArray(corrcoef(z.x, h.x)) as number[][]
    return { kz: kurtosis(z.x), kh: kurtosis(h.x), corr: c[0][1] }
  }, [z, h])
  const same = preservesPrior(prior, map, angle)
  const limit = prior === 'gaussian' ? 3.6 : 2.6

  const panel = useCallback(
    (fig: Figure, cloud: Cloud, curves: Cloud[], label: [string, string], circle: boolean) => {
      const [neg, pos] = halves(cloud, z.x)
      return cartesian(
        [
          lines([
            ...curves.map((c, i) => ({
              name: i === 0 ? 'level lines of $z_1$' : undefined,
              x: c.x,
              y: c.y,
              colour: t.fg,
              width: 1.5,
            })),
            ...(circle
              ? [{ name: 'unit circle', x: CIRCLE.x, y: CIRCLE.y, colour: t.muted, dash: 'dashed' as const }]
              : []),
          ]),
          points([
            { name: '$z_1 < 0$', x: neg.x, y: neg.y, colour: t.tab0, size: 3, opacity: 0.6 },
            { name: '$z_1 \\geq 0$', x: pos.x, y: pos.y, colour: t.tab1, size: 3, opacity: 0.6 },
          ]),
        ],
        {
          figure: fig,
          aspect: 'equal',
          x: { label: label[0], limits: [-limit, limit] },
          y: { label: label[1], limits: [-limit, limit] },
        },
      )
    },
    [limit, t, z],
  )
  const buildTrue = useCallback((fig: Figure) => panel(fig, z, level, ['$z_1$', '$z_2$'], false), [panel, z, level])
  const buildMapped = useCallback(
    (fig: Figure) => panel(fig, h, mapped, ['$\\hat z_1$', '$\\hat z_2$'], true),
    [panel, h, mapped],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Two latent spaces, one data distribution"
      caption={`Left: ${SAMPLES} draws of a factorised latent $z$, coloured by the sign of $z_1$, with the level lines $z_1$ = −1, 0 and 1. Right: the same draws after a map $h$, $\\hat z = h(z)$, with the images of those lines. The rotation turns every point by $\\alpha$. The radial twist turns a point at radius $r$ by $\\alpha r$; for the uniform latent it acts on Gaussianised coordinates, each sent through its CDF and the normal quantile. Whenever $h$ leaves the latent distribution unchanged, the decoder $g \\circ h^{-1}$ applied to $\\hat z$ generates exactly the data that $g$ generates from $z$, so no amount of data can tell the two models apart, yet each $\\hat z_i$ mixes both true factors. A Gaussian latent is unchanged by both maps. A uniform latent is changed by a rotation (its square turns and the kurtosis of $\\hat z_1$ moves towards 0), which is why linear ICA can undo rotations of non-Gaussian sources; the twist leaves it unchanged. Drag the point on the dashed unit circle to set $\\alpha$.`}
      controls={
        <>
          <Choice
            label="latent prior"
            value={prior}
            options={PRIORS}
            onChange={(v) => set({ prior: v })}
            width="auto"
          />
          <Choice label="map $h$" value={map} options={MAPS} onChange={(v) => set({ map: v })} width="auto" />
          <NumberField label="seed" value={seed} onChange={(v) => set({ seed: v })} min={1} max={999} integer />
        </>
      }
      readouts={[
        { label: 'angle $\\alpha$', value: `${formatNumber((angle * 180) / Math.PI)}°` },
        { label: 'excess kurtosis of $z_1$', value: formatNumber(stats.kz) },
        { label: 'excess kurtosis of $\\hat z_1$', value: formatNumber(stats.kh) },
        { label: '$\\corr(z_1, \\hat z_1)$', value: formatNumber(stats.corr) },
        { label: '$p(\\hat z) = p(z)$', value: same ? 'yes' : 'no' },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart square build={buildTrue} />
        <ResponsiveChart
          square
          build={buildMapped}
          overlay={
            <DraggablePoints
              points={[[Math.cos(angle), Math.sin(angle)]]}
              labels={['angle α']}
              colour={t.tab2}
              constrain={onCircle([0, 0], 1)}
              onChange={(pts) => {
                const p = pts[0]
                if (p !== undefined) set({ angle: Math.round(Math.atan2(p[1], p[0]) * 100) / 100 })
              }}
            />
          }
        />
      </div>
    </FigureFrame>
  )
}
