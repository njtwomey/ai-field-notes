import { useCallback, useMemo } from 'react'
import { Generator, keyFromPath } from 'omai-engine/random'
import { div, item, softmax, tensor, toFlat } from 'omai-engine/tensor'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { DraggableLine, FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'

const NEGATIVES = 256
const CURVE_X = Array.from({ length: 201 }, (_, i) => -1 + i / 100)
const clampLogTau = (v: number) => Math.min(0, Math.max(-2, Number((Math.round(v / 0.05) * 0.05).toFixed(2))))

/** Cosine similarities of 256 negatives to the anchor: mostly unrelated, a few near the positive. */
function draw(seed: number): number[] {
  const r = new Generator(keyFromPath(0, seed))
  return Array.from({ length: NEGATIVES }, () => Math.max(-1, Math.min(1, 0.1 + 0.2 * item(r.normal([])))))
}

/** InfoNCE for one anchor: the positive at similarity sPos against 256 negatives, at temperature τ. */
export function TemperatureDemo() {
  const t = useTokens()
  const { values, set } = useParams({ logTau: -1, sPos: 0.6, seed: 1 })
  const tau = 10 ** values.logTau
  const negs = useMemo(() => draw(values.seed), [values.seed])

  const r = useMemo(() => {
    // The softmax over the positive (entry 0) and all negatives of the logits s / τ.
    const p = toFlat(softmax(div(tensor([values.sPos, ...negs]), tau)))
    const pPos = p[0]
    // Each negative's share of the total gradient weight on negatives (∂L/∂s_j ∝ p_j).
    const zNeg = p.slice(1).reduce((a, q) => a + q, 0)
    const share = p.slice(1).map((q) => q / zNeg)
    const effective = 1 / share.reduce((a, q) => a + q * q, 0)
    const hardest = Math.max(...negs)
    const relative = negs.map((s) => Math.exp((s - hardest) / tau))
    const curve = CURVE_X.map((x) => Math.min(1, Math.exp((x - hardest) / tau)))
    return { loss: -Math.log(pPos), pPos, effective, relative, curve }
  }, [negs, values.sPos, tau])

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name: 'weight $\\propto \\exp(s/\\tau)$',
              x: CURVE_X,
              y: r.curve,
              colour: t.muted,
              width: 1,
              opacity: 0.7,
            },
          ]),
          points([{ name: 'negatives', x: negs, y: r.relative, colour: t.tab0 }]),
        ],
        {
          figure: fig,
          x: { label: 'cosine similarity to the anchor', limits: [-1, 1] },
          y: { label: 'relative gradient weight', limits: [0, 1.05] },
        },
      ),
    [r, negs, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Temperature decides which negatives matter"
      caption="Each dot is one of 256 negatives, placed at its cosine similarity to the anchor. Its height is its gradient weight in the InfoNCE loss, relative to the hardest negative. At high temperature every negative is pushed away about equally. At low temperature almost all the weight falls on the few most similar negatives. Drag the vertical line to move the positive's similarity."
      controls={
        <>
          <NumberField
            label="temperature $\tau$"
            value={tau}
            onChange={(v) => set({ logTau: clampLogTau(Math.log10(v)) })}
            min={0.01}
            max={1}
            log
          />
          <NumberField
            label="positive similarity"
            value={values.sPos}
            onChange={(v) => set({ sPos: v })}
            min={-1}
            max={1}
            step={0.01}
          />
          <NumberField label="seed" value={values.seed} onChange={(v) => set({ seed: v })} min={0} integer />
        </>
      }
      readouts={[
        { label: 'loss (nats)', value: formatNumber(r.loss) },
        { label: 'softmax weight on the positive', value: formatNumber(r.pPos) },
        { label: 'effective number of negatives', value: formatNumber(r.effective) },
      ]}
    >
      <ResponsiveChart
        aspect={720 / 300}
        narrowAspect={1.4}
        build={build}
        overlay={
          <DraggableLine
            colour={t.tab1}
            axis="x"
            value={values.sPos}
            onChange={(v) => set({ sPos: v })}
            min={-1}
            max={1}
            step={0.01}
            label="positive"
          />
        }
      />
    </FigureFrame>
  )
}
