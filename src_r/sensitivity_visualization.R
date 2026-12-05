library(tidyverse)

results <- read_csv("src_r/sensitivity_results.csv", show_col_types = FALSE)

p <- ggplot(results, aes(x = RateChange)) +
  geom_line(aes(y = AdjDuration, color = "Adjusted Duration"), linewidth = 1.2) +
  geom_line(aes(y = AdjConvexity / 10, color = "Adjusted Convexity / 10"), linewidth = 1.2) +
  geom_hline(yintercept = 0, linetype = "dashed") +
  scale_x_continuous(labels = scales::percent) +
  labs(
    title = "Duration & Convexity Sensitivity Across Yield Shifts",
    x = "Yield Change",
    y = "Adjusted Risk Metric",
    color = "Metric"
  ) +
  theme_minimal(base_size = 13)

ggsave("src_r/r_sensitivity_chart.png", plot = p, width = 8, height = 5, dpi = 150)
cat("Saved src_r/r_sensitivity_chart.png successfully.\n")