import { useCallback, useMemo } from 'react'
import palette from '@design/palette.json'
import { Button } from '@/components/ui/button'
import { cartesian, heatmap } from 'omai-render/charts'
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
import { addDiagonal, cholesky, forward, logDet, gridMaximum } from '../_shared/gp'
import { Generator, keyFromPath } from 'omai-engine/random'
import { item, linspace, toFlat } from 'omai-engine/tensor'

const ELL_RANGE: [number, number] = [-1, 2]
const N = 40
const NOISE = 0.2
const LOG_ELL = toFlat(linspace(ELL_RANGE[0], ELL_RANGE[1], 36))
const DEPTH = 40

type Target = 'x1' | 'both'
const TARGETS = [
  { value: 'x1' as const, label: 'x₁ only' },
  { value: 'both' as const, label: 'x₁ and x₂' },
]

function makeData(seed: number, target: Target) {
  const g = new Generator(keyFromPath(0, seed))
  const x = Array.from({ length: N }, () => [-2 + 4 * item(g.uniform([])), -2 + 4 * item(g.uniform([]))])
  const y = x.map(
    ([a, b]) => Math.sin(1.5 * a) + (target === 'both' ? 0.8 * Math.cos(1.5 * b) : 0) + NOISE * item(g.normal([])),
  )
  return { x, y }
}

/** ln p(y) for the ARD squared exponential kernel with σ_f = 1 and the true noise level. */
function logEvidence(x: number[][], y: number[], ell1: number, ell2: number): number {
  const K = x.map(([a1, a2]) =>
    x.map(([b1, b2]) => Math.exp(-0.5 * (((a1 - b1) / ell1) ** 2 + ((a2 - b2) / ell2) ** 2))),
  )
  const l = cholesky(addDiagonal(K, NOISE * NOISE))
  const z = forward(l, y)
  return -0.5 * z.reduce((s, v) => s + v * v, 0) - 0.5 * logDet(l) - 0.5 * N * Math.log(2 * Math.PI)
}

/** Rounds a log₁₀ length-scale to the slider step of 0.01 and keeps it in its range. */
const snap = (v: number) => Math.min(ELL_RANGE[1], Math.max(ELL_RANGE[0], Math.round(v * 100) / 100))

/** The marginal likelihood over the two ARD length-scales of a GP on two inputs. */
export function ArdSurface() {
  const t = useTokens()
  const fmtPow = (v: number) => formatNumber(10 ** v)
  const { values: state, set } = useParams({ target: 'x1' as Target, log1: 0, log2: 0, seed: 2 })
  const { target, seed, log1, log2 } = state
  const data = useMemo(() => makeData(seed, target), [seed, target])

  const surface = useMemo(() => {
    const z = LOG_ELL.map((l2) => LOG_ELL.map((l1) => logEvidence(data.x, data.y, 10 ** l1, 10 ** l2)))
    const best = gridMaximum(z)
    const range: [number, number] = [best.value - DEPTH, best.value]
    return { z: z.map((row) => row.map((v) => Math.max(v, range[0]))), best, range }
  }, [data])

  const here = useMemo(() => logEvidence(data.x, data.y, 10 ** log1, 10 ** log2), [data, log1, log2])
  const bestEll1 = LOG_ELL[surface.best.j]
  const bestEll2 = LOG_ELL[surface.best.i]

  const raster = useMemo(
    () =>
      heatmap(surface.z, {
        x: LOG_ELL,
        y: LOG_ELL,
        ramp: palette.sequential,
        range: surface.range,
        label: 'ln p(y | ℓ₁, ℓ₂)',
      }),
    [surface],
  )
  const build = useCallback(
    (fig: Figure) =>
      cartesian([raster], {
        figure: fig,
        x: { label: 'log₁₀ ℓ₁', limits: ELL_RANGE },
        y: { label: 'log₁₀ ℓ₂', limits: ELL_RANGE },
      }),
    [raster],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Switching off an irrelevant input"
      caption="Forty points with two inputs in $[-2, 2]^2$. The target is $\sin 1.5x_1$ plus noise, or, with the second choice, also depends on $x_2$. The heatmap is the log marginal likelihood of a GP with one length-scale per input, over $\log_{10} \ell_1$ (horizontal) and $\log_{10} \ell_2$ (vertical). Drag the point to set both. When the target ignores $x_2$, the surface keeps rising as $\ell_2$ grows and flattens into a plateau at the top: the best model makes the kernel constant along $x_2$. When $x_2$ matters, the maximum moves to a finite $\ell_2$."
      controls={
        <>
          <Choice label="target depends on" value={target} options={TARGETS} onChange={(v) => set({ target: v })} />
          <NumberField
            label="length-scale ℓ₁"
            value={10 ** log1}
            onChange={(v) => set({ log1: snap(Math.log10(v)) })}
            min={10 ** ELL_RANGE[0]}
            max={10 ** ELL_RANGE[1]}
            log
          />
          <NumberField
            label="length-scale ℓ₂"
            value={10 ** log2}
            onChange={(v) => set({ log2: snap(Math.log10(v)) })}
            min={10 ** ELL_RANGE[0]}
            max={10 ** ELL_RANGE[1]}
            log
          />
          <NumberField
            label="data seed"
            value={seed}
            onChange={(v) => set({ seed: v })}
            min={1}
            max={20}
            step={1}
            integer
          />
          <Button variant="outline" size="sm" onClick={() => set({ log1: bestEll1, log2: bestEll2 })}>
            Go to the maximum
          </Button>
        </>
      }
      readouts={[
        { label: 'ln p(y | ℓ₁, ℓ₂)', value: formatNumber(here) },
        { label: 'grid maximum ℓ₁, ℓ₂', value: `${fmtPow(bestEll1)}, ${fmtPow(bestEll2)}` },
        { label: 'relevance 1/ℓ₁, 1/ℓ₂', value: `${fmtPow(-log1)}, ${fmtPow(-log2)}` },
      ]}
    >
      <div className="mx-auto w-full max-w-xl">
        <ResponsiveChart
          aspect={576 / 380}
          build={build}
          overlay={
            <DraggablePoints
              points={[[log1, log2]]}
              constrain={inBox(ELL_RANGE, ELL_RANGE)}
              onChange={(pts) => {
                const p = pts[0]
                if (p) set({ log1: snap(p[0]), log2: snap(p[1]) })
              }}
              colour={t.tab0}
              labels={['(ℓ₁, ℓ₂)']}
            />
          }
        />
      </div>
    </FigureFrame>
  )
}
