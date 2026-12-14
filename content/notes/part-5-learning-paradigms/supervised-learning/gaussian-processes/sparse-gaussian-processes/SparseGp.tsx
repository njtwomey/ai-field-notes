import { useCallback, useMemo, useState } from 'react'
import { Button } from '@/components/ui/button'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggablePoints,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  useParams,
  useTokens,
  Select,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { logMarginal, makeKernel, posterior } from '../_shared/gp'
import { sparseFit, type SparseMethod } from '../_shared/sparse'
import { Generator } from 'omai-engine/random'
import { item, linspace, toFlat } from 'omai-engine/tensor'

type Method = SparseMethod
const METHODS = [
  { value: 'vfe' as const, label: 'VFE (Titsias)' },
  { value: 'fitc' as const, label: 'FITC' },
  { value: 'sor' as const, label: 'SoR' },
]

const N = 100
const NOISE = 0.25
const MAX_M = 20
const GRID = toFlat(linspace(-6, 6, 151))
const X_RANGE: [number, number] = [-6, 6]
const Y_RANGE: [number, number] = [-3, 3]
const ELL_RANGE: [number, number] = [-0.8, 0.4]
const truth = (x: number) => Math.sin(1.4 * x) + 0.5 * Math.sin(3.1 * x) * Math.exp(-0.1 * x * x)
const spread = (m: number) => toFlat(linspace(-4.5, 4.5, m))

const DATA = (() => {
  const g = new Generator(8)
  const x = Array.from({ length: N }, () => -5 + 10 * item(g.uniform([]))).sort((a, b) => a - b)
  return { x, y: x.map((v) => truth(v) + NOISE * item(g.normal([]))) }
})()

/** Inducing points as draggable handles: a sparse GP against the exact GP on 100 points. */
export function SparseGp() {
  const t = useTokens()
  const { values: state, set } = useParams({ method: 'vfe' as Method, logEll: -0.22, m: 10 })
  // Dragged inducing inputs belong to the count they were dragged at; a new count starts evenly spread.
  const [placed, setPlaced] = useState<number[] | null>(null)
  const z = useMemo(() => (placed && placed.length === state.m ? placed : spread(state.m)), [placed, state.m])
  const ell = 10 ** state.logEll

  const exact = useMemo(() => {
    const k = makeKernel('se', { ell, sf: 1 })
    const post = posterior(k, DATA.x, DATA.y, NOISE * NOISE, GRID)
    return { post, lml: logMarginal(k, DATA.x, DATA.y, NOISE * NOISE).value }
  }, [ell])
  const r = useMemo(() => sparseFit(state.method, DATA.x, DATA.y, z, ell, NOISE * NOISE, GRID), [state.method, z, ell])

  const build = useCallback(
    (fig: Figure) => {
      const exactSd = exact.post.variance.map(Math.sqrt)
      return cartesian(
        [
          points([{ name: 'data', x: DATA.x, y: DATA.y, colour: t.muted }]),
          lines([
            { name: 'exact GP mean', x: GRID, y: exact.post.mean, colour: t.tab2, dash: 'dashed' },
            {
              name: 'exact GP ± 2 sd',
              x: GRID,
              y: exact.post.mean.map((m, i) => m + 2 * exactSd[i]),
              colour: t.muted,
            },
            {
              name: 'exact GP ± 2 sd',
              x: GRID,
              y: exact.post.mean.map((m, i) => m - 2 * exactSd[i]),
              colour: t.muted,
            },
            {
              name: 'sparse ± 2 sd',
              x: GRID,
              y: r.mean.map((m, i) => m + 2 * r.sd[i]),
              colour: t.tab0,
              dash: 'dashed',
            },
            {
              name: 'sparse ± 2 sd',
              x: GRID,
              y: r.mean.map((m, i) => m - 2 * r.sd[i]),
              colour: t.tab0,
              dash: 'dashed',
            },
            { name: 'sparse mean', x: GRID, y: r.mean, colour: t.tab0 },
          ]),
        ],
        { figure: fig, x: { label: 'x', limits: X_RANGE }, y: { label: 'f(x)', limits: Y_RANGE } },
      )
    },
    [exact, r, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Inducing points"
      caption="One hundred noisy points, the exact GP posterior (green dashed mean, grey $\pm 2$ sd) and a sparse approximation through $M$ inducing inputs (blue). The ink markers are the inducing variables $\uvec = f(\zvec)$; drag them sideways to move the inducing inputs. VFE and FITC keep the full prior variance away from the inducing inputs, so their bands widen there; SoR uses only the $M$ basis functions, so its band collapses between and beyond them. The VFE bound is always below the exact log marginal likelihood, and the gap is the trace term: crowd the inducing inputs into one region and watch it grow. The SoR marginal likelihood, which DTC shares, is not a bound: at the default setting it exceeds the exact value."
      controls={
        <>
          <Select label="approximation" value={state.method} options={METHODS} onChange={(method) => set({ method })} />
          <NumberField
            label="length-scale ℓ"
            value={ell}
            onChange={(v) =>
              set({ logEll: Math.min(ELL_RANGE[1], Math.max(ELL_RANGE[0], Math.round(Math.log10(v) * 100) / 100)) })
            }
            min={10 ** ELL_RANGE[0]}
            max={10 ** ELL_RANGE[1]}
            log
          />
          <NumberField
            label="inducing points M"
            value={state.m}
            onChange={(m) => set({ m })}
            min={2}
            max={MAX_M}
            step={1}
            integer
            ladder={[2, 5, 10, MAX_M]}
          />
          <Button variant="outline" size="sm" onClick={() => setPlaced(null)}>
            Spread evenly
          </Button>
        </>
      }
      readouts={[
        { label: 'exact ln p(y)', value: formatNumber(exact.lml) },
        {
          label: state.method === 'vfe' ? 'VFE bound' : `${state.method === 'fitc' ? 'FITC' : 'SoR'} ln p(y)`,
          value: formatNumber(state.method === 'vfe' ? r.bound : r.approx),
        },
        { label: 'trace term tr(K − Q)/2σ²', value: formatNumber(r.traceTerm) },
      ]}
    >
      <ResponsiveChart
        aspect={720 / 400}
        narrowAspect={1.3}
        build={build}
        overlay={
          // Each marker moves only sideways: its height is the sparse mean at its input, recomputed after the drag.
          <DraggablePoints
            points={z.map((zj, j): [number, number] => [zj, r.zMean[j]])}
            onChange={(next) => setPlaced(next.map((p) => Math.min(Math.max(p[0], X_RANGE[0]), X_RANGE[1])))}
            colour={t.tab1}
            labels={z.map((_, j) => `inducing input ${j + 1}`)}
          />
        }
      />
    </FigureFrame>
  )
}
