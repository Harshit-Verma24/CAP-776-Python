import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageOps
from scipy import stats


PROJECT_START = pd.Timestamp("2026-08-17")
PROJECT_END = pd.Timestamp("2026-12-04")
PHASE_CUTOFF = pd.Timestamp("2026-09-21")
MINUTES_PER_DAY = 1440

MINUTE_COLUMNS = [
    "Sleep", "Fitness", "Study", "Coding", "Class", "Other Activities",
    "Total Tracked Time", "Free/Unaccounted"
]

REQUIRED_COLUMNS = [
    "Date", "Sleep", "Fitness", "Study", "Coding", "Class",
    "Classes Attended", "Other Activities", "Total Tracked Time",
    "Free/Unaccounted", "Day's Feeling", "Satisfaction Level",
    "Energy Level", "Notes"
]

FEELING_SCORE = {
    "Stressed": 1,
    "Low": 2,
    "Neutral": 3,
    "Good": 4,
    "Excellent": 5
}

SATISFACTION_SCORE = {
    "Very Unsatisfied": 1,
    "Unsatisfied": 2,
    "Neutral": 3,
    "Satisfied": 4,
    "Very Satisfied": 5
}

ENERGY_SCORE = {
    "Low": 1,
    "Medium": 3,
    "High": 5
}

VALID_FEELINGS = set(FEELING_SCORE)
VALID_SATISFACTION = set(SATISFACTION_SCORE)
VALID_ENERGY = set(ENERGY_SCORE)

sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams.update({
    "figure.dpi": 120,
    "savefig.dpi": 220,
    "axes.titleweight": "bold",
    "axes.labelsize": 9,
    "axes.titlesize": 11,
    "font.size": 9
})


class ActivityRecord:
    def __init__(
        self, date, sleep, fitness, study, coding, class_minutes,
        classes_attended, other_activities, total_tracked, free_time,
        feeling, satisfaction, energy, notes
    ):
        self.date = date
        self.sleep = sleep
        self.fitness = fitness
        self.study = study
        self.coding = coding
        self.class_minutes = class_minutes
        self.classes_attended = classes_attended
        self.other_activities = other_activities
        self.total_tracked = total_tracked
        self.free_time = free_time
        self.feeling = feeling
        self.satisfaction = satisfaction
        self.energy = energy
        self.notes = notes

    def validate(self):
        issues = []

        durations = [
            self.sleep, self.fitness, self.study, self.coding,
            self.class_minutes, self.other_activities,
            self.total_tracked, self.free_time
        ]

        if any(pd.isna(value) for value in durations):
            issues.append("Missing numeric time value")
            return issues

        if pd.isna(self.classes_attended):
            issues.append("Missing class attendance value")
            return issues

        if any(value < 0 for value in durations):
            issues.append("Negative time value")

        if self.classes_attended < 0:
            issues.append("Negative class attendance value")

        if self.total_tracked > MINUTES_PER_DAY:
            issues.append("Total tracked time exceeds 1440 minutes")

        calculated_total = (
            self.sleep + self.fitness + self.study + self.coding
            + self.class_minutes + self.other_activities
        )

        if not math.isclose(
            calculated_total, self.total_tracked, abs_tol=0.01
        ):
            issues.append("Total tracked time does not equal activity sum")

        if not math.isclose(
            self.total_tracked + self.free_time,
            MINUTES_PER_DAY,
            abs_tol=0.01
        ):
            issues.append("Tracked and free time do not equal 1440 minutes")

        if self.study + self.coding > 120:
            issues.append("Study and coding exceed 120 minutes")

        if any(value % 5 for value in durations):
            issues.append("Duration is not rounded to a 5-minute increment")

        if self.feeling not in VALID_FEELINGS:
            issues.append("Invalid day's feeling")

        if self.satisfaction not in VALID_SATISFACTION:
            issues.append("Invalid satisfaction level")

        if self.energy not in VALID_ENERGY:
            issues.append("Invalid energy level")

        return issues

    @property
    def experience_index(self):
        return np.mean([
            FEELING_SCORE.get(self.feeling, np.nan),
            SATISFACTION_SCORE.get(self.satisfaction, np.nan),
            ENERGY_SCORE.get(self.energy, np.nan)
        ])


class SeasonAnalyzer:
    def __init__(
        self,
        excel_path,
        sheet_name="Daily Log",
        start_date=PROJECT_START,
        end_date=PROJECT_END,
        cutoff_date=PHASE_CUTOFF
    ):
        self.excel_path = Path(excel_path)
        self.sheet_name = sheet_name
        self.start_date = pd.Timestamp(start_date)
        self.end_date = pd.Timestamp(end_date)
        self.cutoff_date = pd.Timestamp(cutoff_date)
        self.raw_df = None
        self.df = None
        self.audit = {}

    @staticmethod
    def normalise_headers(frame):
        frame = frame.copy()
        frame.columns = [str(column).strip() for column in frame.columns]

        aliases = {
            "Classes": "Class",
            "Total Tracked": "Total Tracked Time"
        }

        return frame.rename(columns=aliases)

    @staticmethod
    def parse_dates(series):
        if pd.api.types.is_numeric_dtype(series):
            return pd.to_datetime(
                series, unit="D", origin="1899-12-30", errors="coerce"
            )

        return pd.to_datetime(series, errors="coerce", dayfirst=True)

    def load_and_clean(self):
        if not self.excel_path.exists():
            raise FileNotFoundError(
                f"Workbook not found: {self.excel_path}"
            )

        raw = pd.read_excel(
            self.excel_path,
            sheet_name=self.sheet_name
        )

        raw = self.normalise_headers(raw)

        missing_columns = [
            column for column in REQUIRED_COLUMNS
            if column not in raw.columns
        ]

        if missing_columns:
            raise ValueError(
                f"Missing workbook columns: {missing_columns}"
            )

        raw["Date"] = self.parse_dates(raw["Date"])

        for column in MINUTE_COLUMNS + ["Classes Attended"]:
            raw[column] = pd.to_numeric(
                raw[column], errors="coerce"
            )

        raw["Notes"] = raw["Notes"].fillna("").astype(str)
        self.raw_df = raw.copy()

        in_window = raw[
            raw["Date"].between(
                self.start_date, self.end_date, inclusive="both"
            )
        ].copy()

        duplicate_mask = in_window["Date"].duplicated(keep="first")
        duplicate_count = int(duplicate_mask.sum())

        valid_rows = []
        invalid_rows = []

        for row_index, row in in_window.iterrows():
            issues = []

            numeric_values = row[
                MINUTE_COLUMNS + ["Classes Attended"]
            ]

            if numeric_values.isna().any():
                issues.append("Missing or non-numeric activity value")
            else:
                record = ActivityRecord(
                    date=row["Date"],
                    sleep=float(row["Sleep"]),
                    fitness=float(row["Fitness"]),
                    study=float(row["Study"]),
                    coding=float(row["Coding"]),
                    class_minutes=float(row["Class"]),
                    classes_attended=float(row["Classes Attended"]),
                    other_activities=float(row["Other Activities"]),
                    total_tracked=float(row["Total Tracked Time"]),
                    free_time=float(row["Free/Unaccounted"]),
                    feeling=str(row["Day's Feeling"]).strip(),
                    satisfaction=str(row["Satisfaction Level"]).strip(),
                    energy=str(row["Energy Level"]).strip(),
                    notes=str(row["Notes"])
                )

                issues.extend(record.validate())

            if duplicate_mask.loc[row_index]:
                issues.append("Duplicate date")

            if issues:
                invalid_rows.append({
                    "Excel Row": int(row_index) + 2,
                    "Date": row["Date"],
                    "Reason": "; ".join(issues)
                })
            else:
                valid_rows.append(row)

        cleaned = pd.DataFrame(valid_rows).copy()

        if cleaned.empty:
            raise ValueError("No valid records found in the project period")

        expected_dates = pd.date_range(
            self.start_date, self.end_date, freq="D"
        )

        present_dates = set(
            cleaned["Date"].dt.normalize()
        )

        cleaned["Day Type"] = np.where(
            cleaned["Date"].dt.weekday >= 5,
            "Weekend",
            "Weekday"
        )

        cleaned["Phase"] = np.where(
            cleaned["Date"] <= self.cutoff_date,
            "Phase 1 (17 Aug-21 Sep)",
            "Phase 2 (22 Sep-4 Dec)"
        )

        cleaned["Feeling Score"] = cleaned[
            "Day's Feeling"
        ].map(FEELING_SCORE)

        cleaned["Satisfaction Score"] = cleaned[
            "Satisfaction Level"
        ].map(SATISFACTION_SCORE)

        cleaned["Energy Score"] = cleaned[
            "Energy Level"
        ].map(ENERGY_SCORE)

        cleaned["EI"] = cleaned[
            ["Feeling Score", "Satisfaction Score", "Energy Score"]
        ].mean(axis=1)

        missing_dates = sorted(
            expected_dates.difference(
                pd.DatetimeIndex(list(present_dates))
            )
        )

        self.audit = {
            "Expected Days": len(expected_dates),
            "Valid Rows": len(cleaned),
            "Unique Calendar Dates Present": len(present_dates),
            "Missing Calendar Dates": len(missing_dates),
            "Invalid Rows": len(invalid_rows),
            "Duplicate Dates": duplicate_count,
            "Rows Outside Project Window": int(
                (
                    (raw["Date"] < self.start_date)
                    | (raw["Date"] > self.end_date)
                ).sum()
            ),
            "Missing Date List": [
                date.strftime("%Y-%m-%d")
                for date in missing_dates
            ],
            "Invalid Row Details": invalid_rows
        }

        self.df = cleaned.sort_values(
            "Date"
        ).reset_index(drop=True)

        return self.df

    def calculate_dci(self, subset, expected_days):
        if expected_days <= 0:
            return 0.0

        recorded_dates = subset[
            "Date"
        ].dt.normalize().nunique()

        return recorded_dates / expected_days * 100

    def compute_indices(self, subset, expected_days):
        if subset.empty:
            return {
                key: 0.0 for key in [
                    "TPI", "AAI", "PhAI", "SRI", "ABI",
                    "TUI", "EI", "DCI", "PAI"
                ]
            }

        result = {
            "TPI": float(subset["Coding"].mean()),
            "AAI": float(
                (subset["Study"] + subset["Class"]).mean()
            ),
            "PhAI": float(subset["Fitness"].mean()),
            "SRI": float(subset["Sleep"].mean()),
            "ABI": float(
                (MINUTES_PER_DAY - subset["Total Tracked Time"]).mean()
            ),
            "TUI": float(subset["Total Tracked Time"].mean()),
            "EI": float(subset["EI"].mean()),
            "DCI": float(
                self.calculate_dci(subset, expected_days)
            )
        }

        result["PAI"] = (
            0.15 * result["TPI"]
            + 0.20 * result["AAI"]
            + 0.15 * result["PhAI"]
            + 0.20 * result["SRI"]
            + 0.15 * result["TUI"]
            + 0.10 * result["EI"]
            + 0.05 * result["DCI"]
        )

        return result

    def phase_comparison(self):
        p1 = self.df[
            self.df["Date"] <= self.cutoff_date
        ]

        p2 = self.df[
            self.df["Date"] > self.cutoff_date
        ]

        all_rows = self.df

        records = {
            "Phase 1 (36 days)": self.compute_indices(p1, 36),
            "Phase 2 (74 days)": self.compute_indices(p2, 74),
            "Full Period (110 days)": self.compute_indices(
                all_rows, 110
            )
        }

        return pd.DataFrame(records).T

    def correlations(self, subset=None):
        frame = self.df if subset is None else subset

        pairs = [
            ("Sleep duration", "Sleep", "Daily energy", "Energy Score"),
            ("Coding duration", "Coding", "Satisfaction", "Satisfaction Score"),
            ("Study duration", "Study", "Satisfaction", "Satisfaction Score"),
            ("Study duration", "Study", "Coding duration", "Coding"),
            ("Fitness duration", "Fitness", "Daily energy", "Energy Score"),
            ("Coding duration", "Coding", "Experience Index", "EI"),
            ("Sleep duration", "Sleep", "Experience Index", "EI")
        ]

        output = []

        for label_x, x, label_y, y in pairs:
            clean = frame[[x, y]].dropna()

            if (
                len(clean) < 3
                or clean[x].nunique() < 2
                or clean[y].nunique() < 2
            ):
                r_value = np.nan
                p_value = np.nan
            else:
                result = stats.pearsonr(
                    clean[x].to_numpy(),
                    clean[y].to_numpy()
                )

                r_value = float(result.statistic)
                p_value = float(result.pvalue)

            output.append({
                "Variable X": label_x,
                "Variable Y": label_y,
                "Pearson r": r_value,
                "p-value": p_value,
                "n": len(clean)
            })

        return pd.DataFrame(output)

    def weekly_summary(self):
        frame = self.df.copy()

        frame["Week"] = frame["Date"].dt.to_period(
            "W-SUN"
        ).apply(
            lambda period: period.start_time.strftime("%d %b")
        )

        columns = [
            "Sleep", "Study", "Coding", "Class", "Fitness",
            "Other Activities", "Free/Unaccounted"
        ]

        return frame.groupby(
            "Week", as_index=False
        )[columns].mean()

    def weekday_weekend_summary(self, subset=None):
        frame = self.df if subset is None else subset

        columns = [
            "Sleep", "Fitness", "Study", "Coding", "Class",
            "Other Activities", "Total Tracked Time",
            "Free/Unaccounted"
        ]

        return frame.groupby(
            "Day Type"
        )[columns].mean().round(2)

    def note_themes(self, subset=None):
        frame = self.df if subset is None else subset

        notes = frame["Notes"].fillna("").astype(str)

        rules = {
            "College / commute": r"college|class|travel|commute",
            "Weekend rest / screen time": r"weekend|rest|phone|tv|screen",
            "Study / coding practice": r"study|coding|practice",
            "Fitness / recovery": r"fitness|workout|recovery",
            "Trip / special activity": r"trip|packing|shimla"
        }

        result = []

        for theme, pattern in rules.items():
            result.append({
                "Theme": theme,
                "Matching Notes": int(
                    notes.str.contains(
                        pattern,
                        case=False,
                        regex=True,
                        na=False
                    ).sum()
                ),
                "Rule": pattern
            })

        combined_pattern = "|".join(rules.values())

        result.append({
            "Theme": "Other / unclassified",
            "Matching Notes": int(
                (
                    ~notes.str.contains(
                        combined_pattern,
                        case=False,
                        regex=True,
                        na=False
                    )
                ).sum()
            ),
            "Rule": "No listed keyword matched"
        })

        return pd.DataFrame(result)

    def zscore_outliers(self):
        columns = [
            "Sleep", "Fitness", "Study", "Coding", "Class",
            "Other Activities", "Total Tracked Time"
        ]

        matrix = self.df[columns].astype(float)

        means = matrix.mean()
        stds = matrix.std(ddof=0).replace(0, np.nan)

        zscores = (matrix - means) / stds
        flags = zscores.abs() > 3

        locations = []

        for row_pos, col_pos in zip(
            *np.where(flags.to_numpy())
        ):
            locations.append({
                "Date": self.df.iloc[row_pos]["Date"],
                "Field": columns[col_pos],
                "Value": matrix.iloc[row_pos, col_pos],
                "Z-score": zscores.iloc[row_pos, col_pos]
            })

        return pd.DataFrame(
            locations,
            columns=["Date", "Field", "Value", "Z-score"]
        )


class Visualizer:
    def __init__(self, analyzer, output_dir):
        if analyzer.df is None:
            raise RuntimeError(
                "Load and clean the workbook before creating charts"
            )

        self.analyzer = analyzer
        self.df = analyzer.df.copy()
        self.output_dir = output_dir
        self.chart_dir = output_dir / "charts"
        self.chart_dir.mkdir(parents=True, exist_ok=True)

    def save_chart(self, fig, filename):
        path = self.chart_dir / filename
        fig.tight_layout()
        fig.savefig(
            path,
            bbox_inches="tight",
            facecolor="white"
        )
        plt.close(fig)
        return path

    def trend_chart(self):
        frame = self.df.copy().sort_values("Date")

        frame["Daily PAI"] = (
            0.15 * frame["Coding"]
            + 0.20 * (frame["Study"] + frame["Class"])
            + 0.15 * frame["Fitness"]
            + 0.20 * frame["Sleep"]
            + 0.15 * frame["Total Tracked Time"]
            + 0.10 * frame["EI"]
            + 0.05 * 100
        )

        for column in ["Daily PAI", "Coding", "Study", "Class"]:
            frame[f"{column} MA21"] = frame[
                column
            ].rolling(21, min_periods=1).mean()

        fig, axes = plt.subplots(
            2, 1, figsize=(12, 7), sharex=True
        )

        axes[0].plot(
            frame["Date"], frame["Daily PAI"],
            alpha=0.22, linewidth=0.8, label="Daily PAI"
        )

        axes[0].plot(
            frame["Date"], frame["Daily PAI MA21"],
            linewidth=2.2, label="21-day moving average"
        )

        axes[0].set_title("Daily PAI Trend")
        axes[0].set_ylabel("PAI score")
        axes[0].legend(loc="upper left", fontsize=8)

        axes[1].plot(
            frame["Date"], frame["Coding MA21"],
            linewidth=2, label="Coding (21-day average)"
        )

        axes[1].plot(
            frame["Date"],
            frame["Study MA21"] + frame["Class MA21"],
            linewidth=2,
            label="Study + class (21-day average)"
        )

        axes[1].set_title("Technical and Academic Activity Trends")
        axes[1].set_ylabel("Minutes per day")
        axes[1].legend(loc="upper left", fontsize=8)

        for ax in axes:
            ax.axvline(
                PHASE_CUTOFF,
                linestyle="--",
                linewidth=1.3,
                label="Phase boundary"
            )
            ax.axvspan(
                PHASE_CUTOFF, PROJECT_END, alpha=0.06
            )
            ax.grid(alpha=0.25)

        axes[-1].set_xlabel("Date")

        fig.suptitle(
            "110-day Personal Activity Timeline",
            fontsize=13,
            fontweight="bold"
        )

        return self.save_chart(
            fig, "01_pai_tpi_aai_trend.png"
        )

    def weekly_stacked_bar(self):
        weekly = self.analyzer.weekly_summary()

        categories = [
            "Sleep", "Study", "Coding", "Class", "Fitness",
            "Other Activities", "Free/Unaccounted"
        ]

        fig, ax = plt.subplots(figsize=(13, 6))
        bottom = np.zeros(len(weekly))

        for category in categories:
            values = weekly[category].to_numpy()

            ax.bar(
                weekly["Week"],
                values,
                bottom=bottom,
                label=category,
                width=0.78
            )

            bottom += values

        ax.set_title("Weekly Average Time Allocation")
        ax.set_ylabel("Minutes per day")
        ax.set_xlabel("Calendar week")

        ax.tick_params(
            axis="x", rotation=55, labelsize=7
        )

        ax.legend(
            ncol=4,
            loc="upper center",
            bbox_to_anchor=(0.5, -0.22),
            fontsize=8
        )

        ax.grid(axis="y", alpha=0.2)

        return self.save_chart(
            fig, "02_weekly_time_allocation.png"
        )

    def overall_pie(self):
        categories = [
            "Sleep", "Fitness", "Study", "Coding", "Class",
            "Other Activities", "Free / Unaccounted"
        ]

        columns = [
            "Sleep", "Fitness", "Study", "Coding", "Class",
            "Other Activities", "Free/Unaccounted"
        ]

        values = self.df[columns].mean().to_numpy()

        fig, ax = plt.subplots(figsize=(8, 7))

        ax.pie(
            values,
            labels=categories,
            autopct="%1.1f%%",
            startangle=90,
            pctdistance=0.78,
            wedgeprops={
                "linewidth": 1,
                "edgecolor": "white"
            },
            textprops={"fontsize": 8}
        )

        ax.set_title("Average Daily Time Distribution")

        return self.save_chart(
            fig, "03_overall_time_split.png"
        )

    def box_whisker(self):
        sleep_data = self.df[
            ["Day Type", "Sleep"]
        ].rename(columns={"Sleep": "Minutes"})

        sleep_data["Measure"] = "Sleep"

        coding_data = self.df[
            ["Day Type", "Coding"]
        ].rename(columns={"Coding": "Minutes"})

        coding_data["Measure"] = "Coding"

        fig, axes = plt.subplots(
            1, 2, figsize=(11, 5)
        )

        sns.boxplot(
            data=sleep_data,
            x="Day Type",
            y="Minutes",
            ax=axes[0]
        )

        axes[0].set_title("Sleep: Weekday and Weekend")
        axes[0].set_xlabel("")
        axes[0].set_ylabel("Minutes per day")

        sns.boxplot(
            data=coding_data,
            x="Day Type",
            y="Minutes",
            ax=axes[1]
        )

        axes[1].set_title("Coding: Weekday and Weekend")
        axes[1].set_xlabel("")
        axes[1].set_ylabel("Minutes per day")

        fig.suptitle(
            "Comparison of Sleep and Coding by Day Type",
            fontweight="bold"
        )

        return self.save_chart(
            fig, "04_weekday_weekend_boxplots.png"
        )

    def sleep_histogram(self):
        fig, ax = plt.subplots(figsize=(9, 5))

        sns.histplot(
            data=self.df,
            x="Sleep",
            hue="Day Type",
            bins=14,
            element="step",
            stat="count",
            common_norm=False,
            alpha=0.35,
            ax=ax
        )

        ax.set_title("Sleep Distribution: Weekday and Weekend")
        ax.set_xlabel("Sleep (minutes)")
        ax.set_ylabel("Number of days")

        return self.save_chart(
            fig, "05_sleep_histogram.png"
        )

    def scatter_regression(self):
        fig, axes = plt.subplots(
            1, 2, figsize=(11, 5)
        )

        sns.regplot(
            data=self.df,
            x="Sleep",
            y="Energy Score",
            scatter_kws={"alpha": 0.65, "s": 32},
            line_kws={"linewidth": 2},
            ax=axes[0]
        )

        axes[0].set_title("Sleep Duration vs Energy")
        axes[0].set_xlabel("Sleep (minutes)")
        axes[0].set_ylabel("Energy score (1, 3, 5)")

        sns.regplot(
            data=self.df,
            x="Coding",
            y="Satisfaction Score",
            scatter_kws={"alpha": 0.65, "s": 32},
            line_kws={"linewidth": 2},
            ax=axes[1]
        )

        axes[1].set_title("Coding Duration vs Satisfaction")
        axes[1].set_xlabel("Coding (minutes)")
        axes[1].set_ylabel("Satisfaction score (1-5)")

        fig.suptitle(
            "Relationships Between Daily Activities and Experience",
            fontweight="bold"
        )

        return self.save_chart(
            fig, "06_scatter_regression.png"
        )

    def correlation_heatmap(self):
        columns = [
            "Sleep", "Fitness", "Study", "Coding", "Class",
            "Other Activities", "Energy Score",
            "Satisfaction Score", "EI"
        ]

        corr = self.df[columns].corr(numeric_only=True)

        fig, ax = plt.subplots(figsize=(10, 8))

        sns.heatmap(
            corr,
            annot=True,
            fmt=".2f",
            cmap="vlag",
            center=0,
            square=True,
            linewidths=0.4,
            cbar_kws={"shrink": 0.8},
            ax=ax
        )

        ax.set_title("Correlation Matrix of Activity and Experience")

        return self.save_chart(
            fig, "07_correlation_heatmap.png"
        )

    def executive_figure(self):
        frame = self.df.copy().sort_values("Date")

        frame["Daily PAI"] = (
            0.15 * frame["Coding"]
            + 0.20 * (frame["Study"] + frame["Class"])
            + 0.15 * frame["Fitness"]
            + 0.20 * frame["Sleep"]
            + 0.15 * frame["Total Tracked Time"]
            + 0.10 * frame["EI"]
            + 0.05 * 100
        )

        frame["PAI 7d"] = frame[
            "Daily PAI"
        ].rolling(7, min_periods=1).mean()

        fig, axes = plt.subplots(
            2, 2, figsize=(13, 9)
        )

        axes[0, 0].plot(
            frame["Date"],
            frame["Daily PAI"],
            alpha=0.2,
            linewidth=0.7
        )

        axes[0, 0].plot(
            frame["Date"],
            frame["PAI 7d"],
            linewidth=2
        )

        axes[0, 0].axvline(
            PHASE_CUTOFF,
            linestyle="--",
            linewidth=1.2
        )

        axes[0, 0].axvspan(
            PHASE_CUTOFF, PROJECT_END, alpha=0.06
        )

        axes[0, 0].set_title("Panel A: Daily PAI")
        axes[0, 0].set_ylabel("PAI score")
        axes[0, 0].tick_params(
            axis="x", rotation=30, labelsize=7
        )

        phase_means = self.df.groupby("Phase")[
            [
                "Sleep", "Study", "Coding", "Class",
                "Fitness", "Other Activities"
            ]
        ].mean()

        phase_means.plot(
            kind="bar",
            ax=axes[0, 1],
            width=0.8
        )

        axes[0, 1].set_title("Panel B: Phase Comparison")
        axes[0, 1].set_ylabel("Minutes per day")
        axes[0, 1].tick_params(
            axis="x", rotation=0, labelsize=7
        )
        axes[0, 1].legend(
            fontsize=7, ncol=2
        )

        sns.boxplot(
            data=self.df,
            x="Day Type",
            y="Sleep",
            ax=axes[1, 0]
        )

        axes[1, 0].set_title("Panel C: Sleep by Day Type")
        axes[1, 0].set_xlabel("")
        axes[1, 0].set_ylabel("Sleep (minutes)")

        sns.regplot(
            data=self.df,
            x="Sleep",
            y="EI",
            ax=axes[1, 1],
            scatter_kws={"alpha": 0.6, "s": 25},
            line_kws={"linewidth": 2}
        )

        axes[1, 1].set_title("Panel D: Sleep vs Experience")
        axes[1, 1].set_xlabel("Sleep (minutes)")
        axes[1, 1].set_ylabel("Experience Index (1-5)")

        fig.suptitle(
            "My Data, My Story: Season 2 | Executive Summary",
            fontsize=14,
            fontweight="bold"
        )

        return self.save_chart(
            fig, "08_executive_2x2_figure.png"
        )

    def build_all(self):
        return {
            "trend": self.trend_chart(),
            "weekly_bar": self.weekly_stacked_bar(),
            "pie": self.overall_pie(),
            "box": self.box_whisker(),
            "histogram": self.sleep_histogram(),
            "scatter": self.scatter_regression(),
            "heatmap": self.correlation_heatmap(),
            "executive": self.executive_figure()
        }


class PILBoardComposer:
    def __init__(self, panel_size=(600, 340)):
        self.panel_size = panel_size

    def build_dashboard(self, chart_paths, output_path):
        if len(chart_paths) < 4:
            raise ValueError(
                "At least four chart images are required"
            )

        panel_w, panel_h = self.panel_size
        margin = 22
        gutter = 18
        header_h = 76

        board_w = margin * 2 + panel_w * 2 + gutter
        board_h = (
            header_h + margin + panel_h * 2
            + gutter + margin
        )

        board = Image.new(
            "RGB", (board_w, board_h), "#F3F6FA"
        )

        draw = ImageDraw.Draw(board)

        draw.rectangle(
            (0, 0, board_w, header_h),
            fill="#12243A"
        )

        draw.text(
            (margin, 18),
            "MY DATA, MY STORY: SEASON 2",
            fill="white"
        )

        draw.text(
            (margin, 46),
            "110-DAY VISUAL SUMMARY | 17 AUG - 04 DEC 2026",
            fill="#B9D8E8"
        )

        positions = [
            (margin, header_h + margin),
            (margin + panel_w + gutter, header_h + margin),
            (margin, header_h + margin + panel_h + gutter),
            (
                margin + panel_w + gutter,
                header_h + margin + panel_h + gutter
            )
        ]

        for path, position in zip(
            chart_paths[:4], positions
        ):
            with Image.open(path) as source:
                panel = source.convert("RGB")

                inset = max(
                    4, min(panel.size) // 100
                )

                panel = panel.crop((
                    inset,
                    inset,
                    panel.width - inset,
                    panel.height - inset
                ))

                resized = ImageOps.contain(
                    panel,
                    self.panel_size,
                    method=Image.Resampling.LANCZOS
                )

                canvas = Image.new(
                    "RGB", self.panel_size, "white"
                )

                canvas.paste(
                    resized,
                    (
                        (panel_w - resized.width) // 2,
                        (panel_h - resized.height) // 2
                    )
                )

                panel = ImageEnhance.Contrast(
                    canvas
                ).enhance(1.06)

                panel = ImageEnhance.Sharpness(
                    panel
                ).enhance(1.12)

                panel = ImageOps.expand(
                    panel, border=5, fill="#FFFFFF"
                )

                board.paste(panel, position)

        header = board.crop(
            (0, 0, board_w, header_h)
        )

        blurred = header.filter(
            ImageFilter.GaussianBlur(radius=0.25)
        )

        board.paste(blurred, (0, 0))
        board = ImageOps.expand(
            board, border=12, fill="#12243A"
        )

        output_path.parent.mkdir(
            parents=True, exist_ok=True
        )

        board.save(
            output_path,
            format="PNG",
            dpi=(300, 300)
        )

        return output_path


class ProjectRunner:
    def __init__(
        self,
        excel_path,
        output_dir,
        sheet_name="Daily Log"
    ):
        self.excel_path = Path(excel_path)
        self.output_dir = Path(output_dir)
        self.sheet_name = sheet_name

        self.analyzer = SeasonAnalyzer(
            self.excel_path,
            sheet_name=sheet_name
        )

    def export_tables(self):
        phase_table = self.analyzer.phase_comparison()

        corr_table = self.analyzer.correlations()
        weekday_table = self.analyzer.weekday_weekend_summary()
        notes_table = self.analyzer.note_themes()
        outliers_table = self.analyzer.zscore_outliers()

        audit_table = pd.DataFrame([
            {"Audit Item": key, "Result": value}
            for key, value in self.analyzer.audit.items()
            if not key.endswith("List")
            and key != "Invalid Row Details"
        ])

        tables = {
            "data_audit.csv": audit_table,
            "phase_index_comparison.csv": phase_table.reset_index(
                names="Period"
            ),
            "correlations.csv": corr_table,
            "weekday_weekend_summary.csv": weekday_table.reset_index(
                names="Day Type"
            ),
            "note_themes.csv": notes_table,
            "zscore_outliers.csv": outliers_table
        }

        self.output_dir.mkdir(
            parents=True, exist_ok=True
        )

        for filename, frame in tables.items():
            frame.to_csv(
                self.output_dir / filename,
                index=False
            )

        self.analyzer.df.to_csv(
            self.output_dir / "cleaned_project_window.csv",
            index=False
        )

        return {
            "phase": phase_table,
            "correlations": corr_table,
            "weekday_weekend": weekday_table,
            "notes": notes_table,
            "outliers": outliers_table,
            "audit": audit_table
        }

    def write_text_summary(self, tables):
        audit = self.analyzer.audit
        phase = tables["phase"]

        full = phase.loc["Full Period (110 days)"]

        lines = [
            "MY DATA, MY STORY: SEASON 2",
            "Major Project Analysis Summary",
            f"Workbook: {self.excel_path.name}",
            f"Project window: {PROJECT_START.date()} to {PROJECT_END.date()}",
            "",
            "DATA SUMMARY",
            f"Expected project days: {audit['Expected Days']}",
            f"Valid calendar rows: {audit['Valid Rows']}",
            f"Missing calendar dates: {audit['Missing Calendar Dates']}",
            f"Invalid rows: {audit['Invalid Rows']}",
            f"Duplicate dates: {audit['Duplicate Dates']}",
            f"Data Continuity Index: {full['DCI']:.2f}%",
            "",
            "INDEX COMPARISON"
        ]

        for label, row in phase.iterrows():
            lines.append(
                f"{label}: PAI={row['PAI']:.2f}, "
                f"TPI={row['TPI']:.2f}, "
                f"AAI={row['AAI']:.2f}, "
                f"PhAI={row['PhAI']:.2f}, "
                f"SRI={row['SRI']:.2f}, "
                f"ABI={row['ABI']:.2f}, "
                f"TUI={row['TUI']:.2f}, "
                f"EI={row['EI']:.2f}, "
                f"DCI={row['DCI']:.2f}%"
            )

        lines.extend([
            "",
            "CORRELATIONS"
        ])

        for _, row in tables["correlations"].iterrows():
            lines.append(
                f"{row['Variable X']} vs {row['Variable Y']}: "
                f"r={row['Pearson r']:.3f}, "
                f"p={row['p-value']:.4f}, "
                f"n={int(row['n'])}"
            )

        lines.extend([
            "",
            "INTERPRETATION",
            "Correlation describes the relationship between variables. "
            "It does not prove that one activity causes a change in another. "
            "The results represent the records in the selected workbook "
            "and the project date range."
        ])

        output_path = self.output_dir / "analysis_summary.txt"

        output_path.write_text(
            "\n".join(lines),
            encoding="utf-8"
        )

        return output_path

    def run(self):
        print("Loading workbook and checking the project dates...")

        self.analyzer.load_and_clean()

        tables = self.export_tables()

        print("Generating charts...")

        visualizer = Visualizer(
            self.analyzer,
            self.output_dir
        )

        charts = visualizer.build_all()

        board_path = (
            self.output_dir / "dashboard_board_pil.png"
        )

        board_inputs = [
            charts["trend"],
            charts["weekly_bar"],
            charts["box"],
            charts["scatter"]
        ]

        PILBoardComposer().build_dashboard(
            board_inputs,
            board_path
        )

        summary_path = self.write_text_summary(tables)

        print("\nDATA AUDIT")

        for key in [
            "Expected Days",
            "Valid Rows",
            "Unique Calendar Dates Present",
            "Missing Calendar Dates",
            "Invalid Rows",
            "Duplicate Dates"
        ]:
            print(
                f"{key}: {self.analyzer.audit[key]}"
            )

        print("\nPHASE COMPARISON")
        print(tables["phase"].round(2).to_string())

        print("\nOUTPUTS")
        print(f"Charts: {visualizer.chart_dir}")
        print(f"PIL dashboard: {board_path}")
        print(f"CSV tables and summary: {self.output_dir}")
        print(f"Summary text: {summary_path}")


def parse_arguments():
    parser = argparse.ArgumentParser(
        description="Run the My Data, My Story activity analysis."
    )

    parser.add_argument(
        "--file",
        default=None,
        help="Excel workbook path"
    )

    parser.add_argument(
        "--sheet",
        default="Daily Log",
        help="Worksheet name"
    )

    parser.add_argument(
        "--output-dir",
        default=None,
        help="Folder for project outputs"
    )

    return parser.parse_args()


def main():
    args = parse_arguments()

    script_dir = Path(__file__).resolve().parent

    if args.file:
        workbook_path = Path(
            args.file
        ).expanduser()

        if not workbook_path.is_absolute():
            workbook_path = (
                Path.cwd() / workbook_path
            ).resolve()

    else:
        workbook_candidates = [
            script_dir / "12602788.xlsx",
            script_dir / "Daily_Log_Extended_04_Dec_2026.xlsx"
        ]

        workbook_path = next(
            (
                candidate
                for candidate in workbook_candidates
                if candidate.is_file()
            ),
            None
        )

        if workbook_path is None:
            expected = "\n  ".join(
                str(path) for path in workbook_candidates
            )

            raise FileNotFoundError(
                "Excel workbook not found. Put the workbook beside "
                "major_project.py or run the program with --file.\n"
                f"Checked:\n  {expected}"
            )

    output_dir = (
        Path(args.output_dir).expanduser()
        if args.output_dir
        else script_dir / "major_project_outputs"
    )

    if not output_dir.is_absolute():
        output_dir = (
            Path.cwd() / output_dir
        ).resolve()

    print(f"Using workbook: {workbook_path}")
    print(f"Saving outputs to: {output_dir}")

    runner = ProjectRunner(
        excel_path=workbook_path,
        output_dir=output_dir,
        sheet_name=args.sheet
    )

    runner.run()


if __name__ == "__main__":
    main()