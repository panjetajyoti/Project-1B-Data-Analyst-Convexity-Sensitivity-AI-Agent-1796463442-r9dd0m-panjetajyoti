library(tidyverse)
library(caret)
library(xgboost)

df <- read_csv("data/bond_portfolio_data.csv", show_col_types = FALSE) %>%
  select(CouponRate, YearsToMaturity, YieldToMaturity, ModifiedDuration, Convexity, CleanPrice) %>%
  drop_na()

set.seed(42)
idx <- createDataPartition(df$CleanPrice, p = 0.8, list = FALSE)
train_df <- df[idx, ]
test_df  <- df[-idx, ]

# GBM Model via caret
ctrl <- trainControl(method = "cv", number = 5)
gbm_model <- train(
  CleanPrice ~ CouponRate + YearsToMaturity + YieldToMaturity + ModifiedDuration + Convexity,
  data = train_df,
  method = "gbm",
  trControl = ctrl,
  verbose = FALSE
)

# XGBoost Model
x_train <- as.matrix(train_df %>% select(-CleanPrice))
y_train <- train_df$CleanPrice
x_test  <- as.matrix(test_df %>% select(-CleanPrice))
y_test  <- test_df$CleanPrice

xgb_model <- xgboost(data = x_train, label = y_train, max_depth = 4, eta = 0.1, nrounds = 100, verbose = 0)

gbm_rmse <- sqrt(mean((y_test - predict(gbm_model, test_df))^2))
xgb_rmse <- sqrt(mean((y_test - predict(xgb_model, x_test))^2))
cat(sprintf("GBM Test RMSE: %.4f | XGBoost Test RMSE: %.4f\n", gbm_rmse, xgb_rmse))

# Sensitivity Grid (-2% to +2%)
rate_grid <- seq(-0.02, 0.02, by = 0.002)
base_dur <- mean(df$ModifiedDuration)
base_conv <- mean(df$Convexity)

sensitivity_results <- tibble(
  RateChange = rate_grid,
  AdjDuration = base_dur - base_conv * rate_grid,
  AdjConvexity = base_conv * (1 - 2 * rate_grid)
)

write_csv(sensitivity_results, "src_r/sensitivity_results.csv")
cat("Saved src_r/sensitivity_results.csv successfully.\n")