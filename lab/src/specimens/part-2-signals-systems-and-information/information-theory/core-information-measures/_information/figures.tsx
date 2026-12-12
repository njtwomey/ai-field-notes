/**
 * Specimens of omai-engine's information measures: divergences between two Bernoulli distributions (KL both ways,
 * Jensen–Shannon, total variation, Hellinger and the Pearson χ² through the generic `fDivergence`), and the
 * Kraskov–Stögbauer–Grassberger estimate of mutual information from samples.
 */
import {
  fDivergence,
  jensenShannonDivergence,
  ksgMutualInformation,
  relativeEntropy,
  totalVariation,
} from 'omai-engine/information'
import { keyFromPath, normal } from 'omai-engine/random'
import { item, toFlat } from 'omai-engine/tensor'
import { slot } from '@lab/kit/plot/data'
import { cartesian, lines, points, referenceLines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { live, tex } from 'omai-render/maths'
import { Equation, FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { useCallback, useMemo } from 'react'

// ── Divergences ──────────────────────────────────────────────────────────────────────────────────────────────────────

const QS = Array.from({ length: 199 }, (_, i) => (i + 1) / 200)

export function DivergencesSpecimen() {
  const t = useTokens()
  const { values: v, set } = useParams({ p: 0.3 })
  const p = v.p
  const curves = useMemo(() => {
    const P = [p, 1 - p]
    const at = (f: (q: number[]) => number) => QS.map((q) => f([q, 1 - q]))
    return [
      { name: 'KL(p ‖ q)', y: at((q) => item(relativeEntropy(P, q))) },
      { name: 'KL(q ‖ p)', y: at((q) => item(relativeEntropy(q, P))) },
      { name: 'Jensen–Shannon', y: at((q) => item(jensenShannonDivergence(P, q))) },
      { name: 'total variation', y: at((q) => item(totalVariation(P, q))) },
      { name: 'Hellinger', y: at((q) => Math.sqrt(item(fDivergence(P, q, 'squaredHellinger')))) },
      { name: 'Pearson χ² (fDivergence)', y: at((q) => item(fDivergence(P, q, 'pearson'))) },
    ]
  }, [p])
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          referenceLines({ x: [{ value: p, label: 'q = p' }] }, { colour: t.fg, dash: 'dotted' }),
          lines(
            curves.map((c, i) => ({
              name: c.name,
              x: QS,
              y: c.y,
              colour: slot(t, i),
              width: 2,
              ...(i === 5 ? { dash: 'dashed' as const } : {}),
            })),
          ),
        ],
        { figure: fig, x: { label: 'q', limits: [0, 1] }, y: { label: 'nats / distance', limits: [0, 2] } },
      ),
    [curves, p, t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Divergences between two Bernoulli distributions"
      purpose="Every divergence is zero exactly at q = p and grows as q moves away; KL is asymmetric and unbounded, while Jensen–Shannon, total variation and Hellinger stay bounded."
      controls={<NumberField label="p" value={p} onChange={(x) => set({ p: x })} min={0.01} max={0.99} step={0.01} />}
      caption="Bernoulli(p) against Bernoulli(q) for every q; the dotted line marks q = p. KL(p ‖ q) blows up as q nears 0 or 1 where p puts mass; Jensen–Shannon is at most log 2 ≈ 0.69; total variation and Hellinger are at most 1. The Pearson χ² is computed by the generic fDivergence; Hellinger is the square root of its squaredHellinger generator."
    >
      <ResponsiveChart aspect={720 / 280} narrowAspect={1.2} build={build} />
    </FigureFrame>
  )
}

// ── Mutual information from samples ──────────────────────────────────────────────────────────────────────────────────

export function KsgSpecimen() {
  const t = useTokens()
  const { values: v, set } = useParams({ rho: 0.6, n: 500, k: 3 })
  const { rho, n, k } = v
  const { x, y } = useMemo(() => {
    const a = toFlat(normal(keyFromPath(0, 'ksg/x'), [n]))
    const e = toFlat(normal(keyFromPath(0, 'ksg/e'), [n]))
    return { x: a, y: a.map((u, i) => rho * u + Math.sqrt(1 - rho * rho) * (e[i] ?? 0)) }
  }, [rho, n])
  const estimate = useMemo(() => ksgMutualInformation(x, y, { k }), [x, y, k])
  const exact = -0.5 * Math.log(1 - rho * rho)
  const build = useCallback(
    (fig: Figure) =>
      cartesian([points([{ name: 'samples', x, y, colour: slot(t, 0), size: 4, opacity: 0.7 }])], {
        figure: fig,
        x: { label: 'x', limits: [-4, 4] },
        y: { label: 'y', limits: [-4, 4] },
        aspect: 'equal',
        legend: false,
      }),
    [x, y, t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Kraskov–Stögbauer–Grassberger estimate of I(X; Y)"
      purpose="KSG estimates mutual information from distances to the k-th nearest neighbour, with no density estimate; on correlated Gaussians it tracks the closed form −½ log(1 − ρ²)."
      controls={
        <>
          <NumberField
            label="1 · correlation ρ"
            value={rho}
            onChange={(r) => set({ rho: r })}
            min={-0.99}
            max={0.99}
            step={0.01}
          />
          <NumberField
            label="samples n"
            value={n}
            onChange={(m) => set({ n: m })}
            min={50}
            max={2000}
            step={50}
            integer
          />
          <NumberField
            label="2 · neighbours k"
            value={k}
            onChange={(m) => set({ k: m })}
            min={1}
            max={20}
            step={1}
            integer
          />
        </>
      }
      caption="n draws of a standard bivariate normal with correlation ρ. Raise |ρ| and the cloud thins to a line while the information grows without bound; small n or large k bias the estimate low."
    >
      <div className="flex flex-col gap-2">
        <Equation>
          {tex`\hat I_{\mathrm{KSG}} = ${live(estimate, { digits: 4, strong: true })} \quad\text{against}\quad -\tfrac12 \log(1 - ${live(rho, { digits: 3 })}^2) = ${live(exact, { digits: 4 })} \text{ nats}`}
        </Equation>
        <ResponsiveChart square build={build} />
      </div>
    </FigureFrame>
  )
}
