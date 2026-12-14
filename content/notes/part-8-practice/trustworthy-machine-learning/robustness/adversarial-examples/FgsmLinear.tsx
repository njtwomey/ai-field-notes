import { useCallback, useMemo } from 'react'
import { cartesian, lines, points, vectorField } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggablePoints,
  FigureFrame,
  inBox,
  NumberField,
  ResponsiveChart,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'

const R = 2.5
const snap = (v: number) => Number((Math.round(Math.min(R, Math.max(-R, v)) / 0.01) * 0.01).toFixed(2))

/** Corners of the ℓ∞ ball of radius eps around (x, y), closed so it draws as one line. */
function box(x: number, y: number, eps: number) {
  return {
    x: [x - eps, x + eps, x + eps, x - eps, x - eps],
    y: [y - eps, y - eps, y + eps, y + eps, y - eps],
  }
}

/**
 * A linear classifier s(x) = w·x in two dimensions. The FGSM step x − ε·y·sgn(w) goes to the corner of the ℓ∞ box that
 * lowers the margin most; it reaches the boundary exactly when ε ≥ |s(x)| / ‖w‖₁.
 */
export function FgsmLinear() {
  const tk = useTokens()
  const { values, set } = useParams({ eps: 0.3, angle: 30, px: 0.9, py: 0.4 })
  const { eps, angle, px, py } = values

  const { w, s, label, adv } = useMemo(() => {
    const t = (angle * Math.PI) / 180
    const w: [number, number] = [Math.cos(t), Math.sin(t)]
    const s = w[0] * px + w[1] * py
    const label = s >= 0 ? 1 : -1
    const adv: [number, number] = [px - eps * label * Math.sign(w[0]), py - eps * label * Math.sign(w[1])]
    return { w, s, label, adv }
  }, [angle, px, py, eps])
  const l1 = Math.abs(w[0]) + Math.abs(w[1])
  const sAdv = w[0] * adv[0] + w[1] * adv[1]

  const build = useCallback(
    (fig: Figure) => {
      // The boundary w·x = 0 runs along (−w₂, w₁); draw it across the whole plot.
      const b = box(px, py, eps)
      return cartesian(
        [
          lines([
            {
              name: 'decision boundary',
              x: [-w[1] * 2 * R, w[1] * 2 * R],
              y: [w[0] * 2 * R, -w[0] * 2 * R],
              colour: tk.fg,
            },
            { name: '$\\ell_\\infty$ ball', x: b.x, y: b.y, colour: tk.tab0 },
          ]),
          points([
            { name: 'input $\\mathbf{x}$', x: [px], y: [py], colour: tk.fg, size: 8 },
            { name: 'FGSM point', x: [adv[0]], y: [adv[1]], colour: tk.tab1, size: 8 },
          ]),
          vectorField([{ from: [px, py], to: adv, magnitude: 1 }], { colour: tk.fg, width: 1.5, head: 8 }),
        ],
        {
          figure: fig,
          aspect: 'equal',
          x: { label: '$x_1$', limits: [-R, R] },
          y: { label: '$x_2$', limits: [-R, R] },
        },
      )
    },
    [w, px, py, eps, adv, tk],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="FGSM on a linear classifier"
      purpose="Drag the input and change ε and the weight angle to see where the fast gradient sign step moves it and whether the label flips."
      caption="The ink line is the decision boundary of the score $s(\mathbf{x}) = \mathbf{w}^\top \mathbf{x}$, with $\mathbf{w}$ at the chosen angle. Drag the input; the blue square is the $\ell_\infty$ ball of radius $\varepsilon$ around it. FGSM moves to the corner in the direction $-y \operatorname{sgn}(\mathbf{w})$ (orange point), which lowers the margin by $\varepsilon \lVert \mathbf{w} \rVert_1$, the most any point in the square can. The prediction flips once $\varepsilon$ exceeds the $\ell_\infty$ distance $|s| / \lVert \mathbf{w} \rVert_1$, which is smaller than the Euclidean distance $|s| / \lVert \mathbf{w} \rVert_2$ unless $\mathbf{w}$ lies along an axis."
      controls={
        <>
          <NumberField
            label="$\varepsilon$"
            value={eps}
            onChange={(v) => set({ eps: v })}
            min={0}
            max={1.5}
            step={0.01}
          />
          <NumberField
            label="angle of $\mathbf{w}$ (degrees)"
            value={angle}
            onChange={(v) => set({ angle: v })}
            min={0}
            max={90}
            step={1}
          />
        </>
      }
      readouts={[
        { label: 'score s(x)', value: formatNumber(s) },
        { label: 'score after FGSM', value: formatNumber(sAdv) },
        { label: 'ℓ∞ distance |s|/‖w‖₁', value: formatNumber(Math.abs(s) / l1) },
        { label: 'ℓ₂ distance |s|/‖w‖₂', value: formatNumber(Math.abs(s)) },
        { label: 'prediction flipped', value: Math.sign(sAdv) !== label && sAdv !== 0 ? 'yes' : 'no' },
      ]}
    >
      <div className="mx-auto w-full max-w-md">
        <ResponsiveChart
          square
          build={build}
          overlay={
            <DraggablePoints
              points={[[px, py]]}
              constrain={inBox([-R, R], [-R, R])}
              onChange={(pts) => {
                const p = pts[0]
                if (p) set({ px: snap(p[0]), py: snap(p[1]) })
              }}
              colour={tk.tab2}
              labels={['input']}
            />
          }
        />
      </div>
    </FigureFrame>
  )
}
