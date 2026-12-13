import { useCallback, useMemo } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'

const K = 10
const RANKS = Array.from({ length: K }, (_, k) => k + 1)

/**
 * Examination and click probabilities by rank under the position-based model, π(k) = k^{-η}, and the cascade model, in
 * which the user scans down and stops at the first click, so P(examine k) = Π_{j<k}(1 − r_j).
 */
export function ClickCurves() {
  const t = useTokens()
  const { values, set } = useParams({ eta: 1, top: 0.4, decay: 0.8 })
  const { eta, top, decay } = values

  const { r, cascadeExam, pbmExam, clicksPbm, clicksCascade } = useMemo(() => {
    const r = RANKS.map((k) => top * decay ** (k - 1))
    const pbmExam = RANKS.map((k) => k ** -eta)
    const cascadeExam: number[] = []
    let survive = 1
    for (const rk of r) {
      cascadeExam.push(survive)
      survive *= 1 - rk
    }
    const clicksPbm = r.reduce((s, rk, k) => s + rk * pbmExam[k], 0)
    const clicksCascade = r.reduce((s, rk, k) => s + rk * cascadeExam[k], 0)
    return { r, cascadeExam, pbmExam, clicksPbm, clicksCascade }
  }, [eta, top, decay])

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'examination, position-based $\\pi(k)$', x: RANKS, y: pbmExam, colour: t.tab0 },
            { name: 'examination, cascade', x: RANKS, y: cascadeExam, colour: t.tab1 },
            { name: 'relevance $r_k$', x: RANKS, y: r, colour: t.tab2, dash: 'dashed' },
          ]),
        ],
        { figure: fig, x: { label: 'rank $k$', limits: [1, K] }, y: { label: 'probability', limits: [0, 1] } },
      ),
    [pbmExam, cascadeExam, r, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Two models of where users look"
      controls={
        <>
          <NumberField
            label="position-bias exponent $\eta$"
            value={eta}
            onChange={(v) => set({ eta: v })}
            min={0}
            max={2}
            step={0.05}
          />
          <NumberField
            label="relevance at rank 1"
            value={top}
            onChange={(v) => set({ top: v })}
            min={0.05}
            max={0.9}
            step={0.05}
          />
          <NumberField
            label="relevance decay per rank"
            value={decay}
            onChange={(v) => set({ decay: v })}
            min={0.3}
            max={1}
            step={0.05}
          />
        </>
      }
      readouts={[
        { label: 'P(examine rank 5), position-based', value: formatNumber(pbmExam[4]) },
        { label: 'P(examine rank 5), cascade', value: formatNumber(cascadeExam[4]) },
        { label: 'expected clicks, position-based', value: formatNumber(clicksPbm) },
        { label: 'expected clicks, cascade', value: formatNumber(clicksCascade) },
      ]}
      caption="A ranked list of ten results whose relevance decays with rank (dashed). The position-based model assumes examination depends only on rank, $\pi(k) = k^{-\eta}$. The cascade model assumes the user reads from the top and stops at the first click, so reaching rank $k$ requires skipping everything above it. Make the top results more relevant and the cascade's examination curve drops faster, because users stop earlier; the position-based curve does not react to relevance at all."
    >
      <ResponsiveChart aspect={720 / 280} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}
