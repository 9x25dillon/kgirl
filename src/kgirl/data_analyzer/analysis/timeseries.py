"""
Time series analysis engine.
"""

from typing import List, Dict, Any, Optional, Tuple
import pandas as pd
import numpy as np
from scipy import stats as scipy_stats


class TimeSeriesAnalyzer:
    """Analyzer for time series data - trends, seasonality, and forecasting."""

    def analyze_trends(
        self,
        df: pd.DataFrame,
        time_column: str,
        value_column: str,
        window: int = 7,
    ) -> Dict[str, Any]:
        """
        Analyze trends in time series data.

        Args:
            df: DataFrame with time series data
            time_column: Column containing time/date
            value_column: Column containing values to analyze
            window: Window size for moving averages

        Returns:
            Dictionary with trend analysis results
        """
        # Sort by time
        df_sorted = df.sort_values(time_column).copy()

        # Ensure datetime
        df_sorted[time_column] = pd.to_datetime(df_sorted[time_column])

        values = df_sorted[value_column].values
        times = df_sorted[time_column].values

        if len(values) < 3:
            return {"error": "Need at least 3 data points"}

        # Overall trend (linear regression)
        x = np.arange(len(values))
        valid_mask = ~np.isnan(values)
        x_valid = x[valid_mask]
        y_valid = np.array(values)[valid_mask]

        if len(x_valid) < 2:
            return {"error": "Not enough valid data points"}

        slope, intercept, r_value, p_value, std_err = scipy_stats.linregress(x_valid, y_valid)

        # Determine trend direction
        if p_value < 0.05:
            if slope > 0:
                trend_direction = "increasing"
            else:
                trend_direction = "decreasing"
        else:
            trend_direction = "no significant trend"

        # Moving averages
        series = pd.Series(values)
        ma = series.rolling(window=window, min_periods=1).mean()
        ema = series.ewm(span=window, adjust=False).mean()

        # Change points detection (simple method)
        change_points = self._detect_change_points(values)

        # Growth rate
        valid_values = [v for v in values if not np.isnan(v)]
        if len(valid_values) >= 2 and valid_values[0] != 0:
            total_growth = (valid_values[-1] - valid_values[0]) / abs(valid_values[0])
            avg_growth = total_growth / len(valid_values)
        else:
            total_growth = 0
            avg_growth = 0

        return {
            "time_column": time_column,
            "value_column": value_column,
            "data_points": len(values),
            "time_range": {
                "start": str(times[0]),
                "end": str(times[-1]),
            },
            "trend": {
                "direction": trend_direction,
                "slope": float(slope),
                "intercept": float(intercept),
                "r_squared": float(r_value ** 2),
                "p_value": float(p_value),
                "std_error": float(std_err),
            },
            "statistics": {
                "mean": float(np.nanmean(values)),
                "std": float(np.nanstd(values)),
                "min": float(np.nanmin(values)),
                "max": float(np.nanmax(values)),
            },
            "growth": {
                "total": float(total_growth),
                "average_per_period": float(avg_growth),
            },
            "moving_averages": {
                "window": window,
                "sma": ma.tolist(),
                "ema": ema.tolist(),
            },
            "change_points": change_points,
        }

    def _detect_change_points(
        self,
        values: np.ndarray,
        threshold: float = 2.0,
    ) -> List[Dict[str, Any]]:
        """Detect significant change points using rolling statistics."""
        if len(values) < 10:
            return []

        series = pd.Series(values)
        rolling_mean = series.rolling(window=5, min_periods=1).mean()
        rolling_std = series.rolling(window=5, min_periods=1).std()

        change_points = []

        for i in range(5, len(values) - 1):
            if rolling_std.iloc[i] == 0:
                continue

            # Check if current value deviates significantly from rolling mean
            z_score = abs(values[i] - rolling_mean.iloc[i-1]) / rolling_std.iloc[i]

            if z_score > threshold:
                change_type = "increase" if values[i] > rolling_mean.iloc[i-1] else "decrease"
                change_points.append({
                    "index": i,
                    "value": float(values[i]),
                    "previous_mean": float(rolling_mean.iloc[i-1]),
                    "z_score": float(z_score),
                    "type": change_type,
                })

        return change_points[:10]  # Return top 10

    def detect_seasonality(
        self,
        df: pd.DataFrame,
        time_column: str,
        value_column: str,
        periods: Optional[List[int]] = None,
    ) -> Dict[str, Any]:
        """
        Detect seasonality patterns in time series.

        Args:
            df: DataFrame
            time_column: Time column name
            value_column: Value column name
            periods: Periods to test (default: [7, 30, 365])

        Returns:
            Seasonality analysis results
        """
        if periods is None:
            periods = [7, 30, 365]

        df_sorted = df.sort_values(time_column).copy()
        values = df_sorted[value_column].dropna().values

        # Filter periods to those with enough data
        periods = [p for p in periods if len(values) >= p * 2]
        if not periods:
            return {"error": "Not enough data for seasonality detection"}

        results = {}

        for period in periods:
            if len(values) < period * 2:
                continue

            # Compute autocorrelation at this lag
            autocorr = self._autocorrelation(values, period)

            # Determine if significant
            threshold = 2 / np.sqrt(len(values))  # Simple significance threshold
            is_significant = abs(autocorr) > threshold

            results[f"period_{period}"] = {
                "autocorrelation": float(autocorr),
                "significant": is_significant,
                "threshold": float(threshold),
            }

        # Find strongest seasonality
        if results:
            strongest = max(results.items(), key=lambda x: abs(x[1]["autocorrelation"]))
            results["strongest"] = {
                "period": int(strongest[0].split("_")[1]),
                "autocorrelation": strongest[1]["autocorrelation"],
            }

        return results

    def _autocorrelation(self, values: np.ndarray, lag: int) -> float:
        """Compute autocorrelation at a specific lag."""
        n = len(values)
        if lag >= n:
            return 0.0

        mean = np.mean(values)
        var = np.var(values)

        if var == 0:
            return 0.0

        autocorr = np.sum((values[:n-lag] - mean) * (values[lag:] - mean)) / ((n - lag) * var)
        return float(autocorr)

    def decompose(
        self,
        df: pd.DataFrame,
        time_column: str,
        value_column: str,
        period: int = 7,
    ) -> Dict[str, Any]:
        """
        Simple time series decomposition into trend, seasonal, and residual.

        Args:
            df: DataFrame
            time_column: Time column name
            value_column: Value column name
            period: Seasonal period

        Returns:
            Decomposition results
        """
        df_sorted = df.sort_values(time_column).copy()
        values = df_sorted[value_column].values

        if len(values) < period * 2:
            return {"error": "Not enough data for decomposition"}

        # Trend: Moving average
        series = pd.Series(values)
        trend = series.rolling(window=period, center=True, min_periods=1).mean()

        # Seasonal: Average by position in cycle
        detrended = values - trend.values
        seasonal = np.zeros(len(values))

        for i in range(period):
            indices = np.arange(i, len(values), period)
            seasonal[indices] = np.nanmean(detrended[indices])

        # Residual
        residual = values - trend.values - seasonal

        return {
            "period": period,
            "components": {
                "trend": trend.tolist(),
                "seasonal": seasonal.tolist(),
                "residual": residual.tolist(),
            },
            "statistics": {
                "trend_strength": float(1 - np.nanvar(residual) / np.nanvar(detrended)) if np.nanvar(detrended) > 0 else 0,
                "seasonal_strength": float(np.nanstd(seasonal) / np.nanstd(values)) if np.nanstd(values) > 0 else 0,
            },
        }

    def forecast_simple(
        self,
        df: pd.DataFrame,
        time_column: str,
        value_column: str,
        periods: int = 10,
    ) -> Dict[str, Any]:
        """
        Simple forecasting using exponential smoothing.

        Args:
            df: DataFrame
            time_column: Time column name
            value_column: Value column name
            periods: Number of periods to forecast

        Returns:
            Forecast results
        """
        df_sorted = df.sort_values(time_column).copy()
        values = df_sorted[value_column].dropna().values

        if len(values) < 3:
            return {"error": "Not enough data for forecasting"}

        # Exponential smoothing
        alpha = 0.3  # Smoothing parameter
        level = values[0]

        for v in values[1:]:
            level = alpha * v + (1 - alpha) * level

        # Forecast
        forecasts = [level] * periods

        # Confidence intervals (simple approach)
        std = np.std(values)
        lower = [f - 1.96 * std for f in forecasts]
        upper = [f + 1.96 * std for f in forecasts]

        return {
            "method": "exponential_smoothing",
            "alpha": alpha,
            "forecasts": forecasts,
            "confidence_interval": {
                "lower": lower,
                "upper": upper,
                "level": 0.95,
            },
            "last_value": float(values[-1]),
            "forecast_vs_last": float((forecasts[0] - values[-1]) / values[-1]) if values[-1] != 0 else 0,
        }


def analyze_trends(
    df: pd.DataFrame,
    time_column: str,
    value_column: str,
) -> Dict[str, Any]:
    """
    Convenience function for trend analysis.

    Args:
        df: DataFrame
        time_column: Time column name
        value_column: Value column name

    Returns:
        Trend analysis results
    """
    analyzer = TimeSeriesAnalyzer()
    return analyzer.analyze_trends(df, time_column, value_column)
