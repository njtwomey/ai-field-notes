import { ContingencyTable, type ContingencyTableProps } from 'omai-render/react'

/**
 * The props of {@link ContingencyTableView}: omai-render's `ContingencyTable` props (a `ConfusionTable` from
 * omai-engine/metrics `confusionMatrix`, class names, the positive class, the share under each count, a colour per
 * class as `classColours`, optional costs and the axis names).
 */
export type ContingencyTableViewProps = ContingencyTableProps

/**
 * A contingency table (confusion matrix) with full margins: actual classes as rows and predicted classes as columns,
 * each cell a count with an optional share, shaded lightly by count. Row totals carry the row rates (recall and miss
 * rate; TPR, FNR, TNR, FPR for two classes), column totals the column rates (precision and false discovery rate; PPV,
 * FDR, NPV, FOR), and the corner the grand total with the prevalence and the accuracy. Hovering a rate outlines the
 * cells it divides. Drawn by omai-render's `ContingencyTable`, the port of the lab's old view; the margins come from
 * omai-engine/metrics `confusionMargins`.
 */
export function ContingencyTableView(props: ContingencyTableViewProps) {
  return (
    <div className="overflow-x-auto">
      <ContingencyTable {...props} />
    </div>
  )
}
