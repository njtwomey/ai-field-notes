import { useMemo, useState } from 'react'
import { FigureFrame, Readouts, Choice } from 'omai-render/react'
import { CoefficientPathExplorer } from '../_shared/CoefficientPathExplorer'
import { elasticNetPathsData, L1_RATIOS } from '../_shared/diabetes'

const RATIO_OPTIONS = L1_RATIOS.map((r) => ({ value: String(r), label: r === 1 ? '1 (lasso)' : String(r) }))

/** Elastic-net paths on the diabetes data for several l1 ratios, from the engine's `enetPath`. */
export function ElasticNetPaths() {
  const paths = useMemo(() => elasticNetPathsData(), [])
  const [ratio, setRatio] = useState('0.5')
  const path = paths[L1_RATIOS.findIndex((r) => String(r) === ratio)]
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Elastic-net paths"
      caption="Elastic-net coefficients on the diabetes data for four mixing ratios; ratio 1 is the lasso. Drag the $\alpha$ line or use the slider. As the ratio falls, the path is smoother, more coefficients are nonzero at any $\alpha$, and the correlated pair s1 and s2 share weight. At ratio 0.1 they enter within a factor of 1.3 in $\alpha$ and keep coefficients of the same sign and similar size; the lasso lets s1 in at $\alpha \approx 3.2$ and holds s2 at zero until $\alpha \approx 0.25$."
      controls={<Choice label="$\ell_1$ ratio" value={ratio} onChange={setRatio} options={RATIO_OPTIONS} />}
    >
      <CoefficientPathExplorer key={ratio} path={path} symbol="\alpha" start={1}>
        {(i) => (
          <Readouts
            items={[{ label: 'nonzero coefficients', value: `${path.nonzero[i]} of ${path.features.length}` }]}
          />
        )}
      </CoefficientPathExplorer>
    </FigureFrame>
  )
}
