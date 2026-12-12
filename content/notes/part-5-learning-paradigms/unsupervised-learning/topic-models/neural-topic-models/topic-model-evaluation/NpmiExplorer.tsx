import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { DraggableLine, FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { MathText } from '@/components/content/MathText'

const N = 1000
const Y_RANGE: [number, number] = [-1, 1]

/** PMI and NPMI of a word pair from window counts; NPMI is −1 by convention when the pair never co-occurs. */
function scores(na: number, nb: number, nab: number) {
  if (nab <= 0) return { pmi: -Infinity, npmi: -1 }
  const pab = nab / N
  const pmi = Math.log(pab / ((na / N) * (nb / N)))
  return { pmi, npmi: pmi / -Math.log(pab) }
}

/** NPMI of a word pair as their co-occurrence count varies, for fixed individual counts. */
export function NpmiExplorer() {
  const t = useTokens()
  const { values, set } = useParams({ na: 100, nb: 50, joint: 20 })
  const { na, nb } = values
  const hi = Math.min(na, nb)
  const nab = Math.min(values.joint, hi)
  const independent = (na * nb) / N

  const curve = useMemo(() => {
    const x: number[] = []
    const y: number[] = []
    for (let k = 1; k <= hi; k++) {
      x.push(k)
      y.push(scores(na, nb, k).npmi)
    }
    return { x, y }
  }, [na, nb, hi])

  const { pmi, npmi } = scores(na, nb, nab)

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'NPMI', x: curve.x, y: curve.y, colour: t.tab0 },
            { name: 'independence', x: [0, hi], y: [0, 0], colour: t.muted, dash: 'dashed' },
          ]),
          points([{ name: 'current pair', x: [nab], y: [npmi], colour: t.fg, symbol: 'diamond', size: 16 }]),
        ],
        {
          figure: fig,
          x: { label: 'windows containing both words, n_ab', limits: [0, hi] },
          y: { label: 'NPMI', limits: Y_RANGE },
        },
      ),
    [t, curve, hi, nab, npmi],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Normalised pointwise mutual information"
      controls={
        <>
          <NumberField
            label="windows containing a"
            value={na}
            onChange={(v) => set({ na: v })}
            min={1}
            max={N}
            integer
            ladder={[10, 50, 100, 500]}
          />
          <NumberField
            label="windows containing b"
            value={nb}
            onChange={(v) => set({ nb: v })}
            min={1}
            max={N}
            integer
            ladder={[10, 50, 100, 500]}
          />
          <NumberField
            label="windows containing both (at most the smaller count)"
            value={values.joint}
            onChange={(v) => set({ joint: v })}
            min={0}
            max={N}
            step={1}
            integer
          />
        </>
      }
      caption={
        <MathText
          text={`Two top words of a topic, $a$ and $b$, occur in $n_a$ and $n_b$ of $${N}$ sliding windows of a reference corpus and together in $n_{ab}$. PMI compares $n_{ab}$ with the $n_a n_b / ${N}$ co-occurrences expected under independence. NPMI divides PMI by $-\\log p(a, b)$, which pins it to $[-1, 1]$: $0$ at independence, $1$ when the words only ever occur together. Drag the vertical line to change $n_{ab}$.`}
        />
      }
      readouts={[
        { label: 'expected under independence', value: formatNumber(independent) },
        { label: 'PMI (nats)', value: Number.isFinite(pmi) ? formatNumber(pmi) : '−∞' },
        { label: 'NPMI', value: formatNumber(npmi) },
      ]}
    >
      <ResponsiveChart
        aspect={720 / 280}
        build={build}
        overlay={
          <DraggableLine
            axis="x"
            value={nab}
            onChange={(x) => set({ joint: Math.min(Math.round(x), hi) })}
            min={0}
            max={hi}
            step={1}
            label="co-occurrences"
            colour={t.fg}
          />
        }
      />
    </FigureFrame>
  )
}
