"use client";

import { useState } from "react";
import { ArrowUpDown } from "lucide-react";
import type { BacktestMetrics } from "@/lib/types";
import { formatPredictorName } from "@/lib/utils";

interface ComparisonTableProps {
  data: BacktestMetrics[];
}

type SortKey = keyof BacktestMetrics;

export function ComparisonTable({ data }: ComparisonTableProps) {
  const [sortKey, setSortKey] = useState<SortKey>("total_net_points");
  const [sortDirection, setSortDirection] = useState<"asc" | "desc">("desc");

  const handleSort = (key: SortKey) => {
    if (sortKey === key) {
      setSortDirection(sortDirection === "asc" ? "desc" : "asc");
    } else {
      setSortKey(key);
      setSortDirection("desc");
    }
  };

  const sortedData = [...data].sort((a, b) => {
    const aVal = a[sortKey];
    const bVal = b[sortKey];
    const multiplier = sortDirection === "asc" ? 1 : -1;
    return aVal < bVal ? -1 * multiplier : aVal > bVal ? 1 * multiplier : 0;
  });

  const columns: Array<{ key: SortKey; label: string; format?: (val: any) => string }> = [
    { key: "predictor", label: "Predictor", format: formatPredictorName },
    { key: "horizon", label: "Horizon" },
    { key: "transfer_regularization", label: "Reg" },
    { key: "total_net_points", label: "Net Points" },
    { key: "total_transfers", label: "Transfers" },
    { key: "total_paid_transfers", label: "Paid" },
    { key: "avg_prediction_error", label: "Pred Error", format: (v) => v.toFixed(1) },
    { key: "hit_roi", label: "Hit ROI", format: (v) => v.toFixed(2) },
  ];

  return (
    <div className="overflow-x-auto">
      <table className="min-w-full divide-y divide-gray-200">
        <thead className="bg-gray-50">
          <tr>
            {columns.map((col) => (
              <th
                key={col.key}
                className="cursor-pointer px-6 py-3 text-left text-xs font-medium uppercase tracking-wider text-gray-500 hover:bg-gray-100"
                onClick={() => handleSort(col.key)}
              >
                <div className="flex items-center space-x-1">
                  <span>{col.label}</span>
                  <ArrowUpDown className="h-3 w-3" />
                </div>
              </th>
            ))}
          </tr>
        </thead>
        <tbody className="divide-y divide-gray-200 bg-white">
          {sortedData.map((row, idx) => (
            <tr
              key={idx}
              className={idx === 0 ? "bg-green-50" : "hover:bg-gray-50"}
            >
              {columns.map((col) => (
                <td
                  key={col.key}
                  className="whitespace-nowrap px-6 py-4 text-sm text-gray-900"
                >
                  {col.format
                    ? col.format(row[col.key])
                    : row[col.key]?.toString() || "-"}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
