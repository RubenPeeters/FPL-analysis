"use client";

import {
  LineChart,
  Line,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Legend,
  ResponsiveContainer,
} from "recharts";
import type { GameweekData } from "@/lib/types";
import { formatPredictorName, getPredictorColor } from "@/lib/utils";

interface BacktestChartProps {
  data: GameweekData[];
  selectedPredictor?: string;
  selectedHorizon?: number;
}

export function BacktestChart({
  data,
  selectedPredictor,
  selectedHorizon,
}: BacktestChartProps) {
  // Filter data based on selections
  const filteredData = data.filter((d) => {
    if (selectedPredictor && d.predictor !== selectedPredictor) return false;
    if (selectedHorizon && d.horizon !== selectedHorizon) return false;
    return true;
  });

  // Group by predictor and calculate cumulative points
  const groupedData: Record<string, GameweekData[]> = {};
  filteredData.forEach((d) => {
    const key = `${d.predictor}-h${d.horizon}-r${d.transfer_regularization}`;
    if (!groupedData[key]) groupedData[key] = [];
    groupedData[key].push(d);
  });

  // Calculate cumulative points for each series
  const chartData: Array<Record<string, number>> = [];
  const gameweeks = Array.from(
    new Set(filteredData.map((d) => d.gw))
  ).sort((a, b) => a - b);

  gameweeks.forEach((gw) => {
    const point: Record<string, number> = { gameweek: gw };
    Object.entries(groupedData).forEach(([key, series]) => {
      const upToGw = series.filter((d) => d.gw <= gw);
      const cumulative = upToGw.reduce((sum, d) => sum + d.net_points, 0);
      point[key] = cumulative;
    });
    chartData.push(point);
  });

  // Get unique series for legend
  const seriesKeys = Object.keys(groupedData);

  return (
    <ResponsiveContainer width="100%" height={400}>
      <LineChart data={chartData}>
        <CartesianGrid strokeDasharray="3 3" />
        <XAxis
          dataKey="gameweek"
          label={{ value: "Gameweek", position: "insideBottom", offset: -5 }}
        />
        <YAxis
          label={{ value: "Cumulative Points", angle: -90, position: "insideLeft" }}
        />
        <Tooltip />
        <Legend />
        {seriesKeys.map((key) => {
          const [predictor] = key.split("-");
          return (
            <Line
              key={key}
              type="monotone"
              dataKey={key}
              name={key}
              stroke={getPredictorColor(predictor)}
              strokeWidth={2}
              dot={false}
            />
          );
        })}
      </LineChart>
    </ResponsiveContainer>
  );
}
